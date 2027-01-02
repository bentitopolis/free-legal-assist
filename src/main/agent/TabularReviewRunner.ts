import {
  DocumentPageAnchor,
  LLMProviderId,
  Matter,
  MatterDocument,
  ReviewCellConfidence,
  ReviewMatrix,
  ReviewMatrixCell,
  ReviewMatrixColumn,
  ReviewMatrixProgressEvent,
  ReviewMatrixRunScope,
  UsageCallBreakdown,
} from '../../shared/types';
import {
  deriveDocumentPagesFromContent,
  evaluateQuoteFidelity,
} from '../../shared/sourceVerification';
import { LegalDatabase } from '../db/database';
import {
  chunkDocumentPages,
  estimateTokens,
  rankCorpusChunks,
} from '../tools/CorpusSearchIndex';
import { isTurnCancelledError } from './providers/CliAgentDriverManager';
import { MultiLLMClient } from './providers/MultiLLMClient';
import { LocalPrivacyModelRouter } from './router/LocalPrivacyModelRouter';
import { PiiScrubberVault } from './router/PiiScrubberVault';

const MAX_ROW_CONTEXT_TOKENS = 12_000;
const LEAD_PAGE_RESERVE_TOKENS = 1_500;
const RANKED_CHUNKS_BUDGET_TOKENS = 10_500;

interface ActiveRunState {
  runId: string;
  controller: AbortController;
  paused: boolean;
  matterId: string;
}

interface RowTask {
  doc: MatterDocument;
  columns: ReviewMatrixColumn[];
  pages: DocumentPageAnchor[];
  contextText: string;
}

interface RawExtractedColumn {
  value?: unknown;
  verbatimQuote?: unknown;
  pageNumber?: unknown;
  batesLabel?: unknown;
  pageOrBatesPinpoint?: unknown;
  confidence?: unknown;
}

function getEffectivePages(
  db: LegalDatabase,
  doc: MatterDocument
): DocumentPageAnchor[] {
  const stored = db.listDocumentPages(doc.id);
  if (stored.length > 0) return stored;
  if (doc.pages && doc.pages.length > 0) return doc.pages;
  return deriveDocumentPagesFromContent(doc.content, {
    batesRange: doc.batesRange,
    pageCount: doc.pageCount,
  }).map((p) => ({
    id: `${doc.id}-p${p.pageNumber}`,
    documentId: doc.id,
    pageNumber: p.pageNumber,
    batesLabel: p.batesLabel,
    sectionTitle: p.sectionTitle,
    paragraphStart: p.paragraphStart,
    paragraphEnd: p.paragraphEnd,
    text: p.text,
  }));
}

function normalizeConfidence(raw: unknown): ReviewCellConfidence {
  const val = String(raw || '').trim().toLowerCase();
  if (val === 'high' || val === 'medium' || val === 'low' || val === 'not_found') {
    return val;
  }
  return 'medium';
}

function normalizeExtractedValue(
  rawValue: string,
  outputType: ReviewMatrixColumn['outputType']
): string {
  const trimmed = rawValue.replace(/\s+/g, ' ').trim();
  if (!trimmed) return 'Not found';

  if (outputType === 'yes_no') {
    const lower = trimmed.toLowerCase();
    if (/^(yes|true|confirmed|present|permitted|allowed)\b/.test(lower)) {
      return /^yes\b/i.test(trimmed) ? trimmed : `Yes — ${trimmed}`;
    }
    if (/^(no|false|absent|denied|prohibited|none)\b/.test(lower)) {
      return /^no\b/i.test(trimmed) ? trimmed : `No — ${trimmed}`;
    }
    if (/^(unclear|unknown|not found|n\/a)\b/.test(lower)) {
      return trimmed;
    }
    return `Unclear — ${trimmed}`;
  }

  if (outputType === 'risk_flag') {
    const lower = trimmed.toLowerCase();
    if (/^(high\s*risk|medium\s*risk|low\s*risk|none)\b/.test(lower)) {
      return trimmed;
    }
    if (/\b(high|critical|severe|contradict|dispute|uncapped)\b/.test(lower)) {
      return `High Risk — ${trimmed}`;
    }
    if (/\b(medium|moderate|caution|warning|amber|gap)\b/.test(lower)) {
      return `Medium Risk — ${trimmed}`;
    }
    if (/\b(low|minor)\b/.test(lower)) {
      return `Low Risk — ${trimmed}`;
    }
    return trimmed;
  }

  return trimmed;
}

function formatPinpointLabel(
  batesLabel: string | undefined,
  pageNumber: number | undefined,
  fallbackRaw?: string
): string {
  const cleanBates = (batesLabel || '').trim();
  const cleanRaw = (fallbackRaw || '').trim();
  if (cleanBates && pageNumber && pageNumber > 0) {
    if (cleanBates.toLowerCase().includes('to ')) {
      return `${cleanBates} · p. ${pageNumber}`;
    }
    return `${cleanBates} · p. ${pageNumber}`;
  }
  if (cleanBates) return cleanBates;
  if (pageNumber && pageNumber > 0) return `p. ${pageNumber}`;
  return cleanRaw || 'Document Record';
}

function parseStructuredExtractionJson(
  rawText: string
): Record<string, RawExtractedColumn> {
  if (!rawText || !rawText.trim()) return {};

  let cleaned = rawText.trim();
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(cleaned);
  if (fenced && fenced[1]) {
    cleaned = fenced[1].trim();
  }

  let parsed: unknown = null;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    const start = cleaned.indexOf('{');
    const end = cleaned.lastIndexOf('}');
    if (start !== -1 && end > start) {
      try {
        parsed = JSON.parse(cleaned.slice(start, end + 1));
      } catch {
        return {};
      }
    }
  }

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return {};
  }

  const obj = parsed as Record<string, unknown>;
  if (obj.columns && typeof obj.columns === 'object' && !Array.isArray(obj.columns)) {
    return obj.columns as Record<string, RawExtractedColumn>;
  }
  return obj as Record<string, RawExtractedColumn>;
}

/**
 * Deterministic, strictly document-grounded fallback extractor used when no live
 * LLM credentials are active (offline / local simulator / automated smoke runs).
 * Never fabricates facts or sample names—every quote comes verbatim from `pages`.
 */
function extractRowLocallyFallback(
  doc: MatterDocument,
  pages: DocumentPageAnchor[],
  columns: ReviewMatrixColumn[]
): Record<string, RawExtractedColumn> {
  const result: Record<string, RawExtractedColumn> = {};

  const sentences: Array<{
    text: string;
    pageNumber: number;
    batesLabel?: string;
  }> = [];

  for (const page of pages) {
    const parts = page.text
      .split(/\n+|(?<=[.!?])\s+/)
      .map((s) => s.replace(/\s+/g, ' ').trim())
      .filter((s) => s.length >= 12);
    for (const part of parts) {
      sentences.push({
        text: part.slice(0, 260),
        pageNumber: page.pageNumber,
        batesLabel: page.batesLabel || doc.batesRange,
      });
    }
  }

  const pickBestSentence = (
    keywords: string[],
    regex?: RegExp
  ): { text: string; pageNumber: number; batesLabel?: string } | null => {
    if (regex) {
      const hit = sentences.find((s) => regex.test(s.text));
      if (hit) return hit;
    }
    if (keywords.length === 0) return sentences[0] ?? null;
    let best: { text: string; pageNumber: number; batesLabel?: string } | null = null;
    let bestScore = 0;
    for (const sent of sentences) {
      const lower = sent.text.toLowerCase();
      let score = 0;
      for (const kw of keywords) {
        if (lower.includes(kw)) score++;
      }
      if (score > bestScore) {
        bestScore = score;
        best = sent;
      }
    }
    return best;
  };

  for (const col of columns) {
    const rawKeywords = `${col.label} ${col.prompt}`
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, ' ')
      .split(/\s+/)
      .filter(
        (w) =>
          w.length >= 4 &&
          ![
            'this',
            'that',
            'with',
            'from',
            'when',
            'where',
            'what',
            'which',
            'extract',
            'identify',
            'state',
            'document',
            'summary',
            'summarize',
            'determine',
            'whether',
            'note',
            'return',
            'flag',
            'rate',
            'list',
            'exact',
            'primary',
            'key',
          ].includes(w)
      );
    const keywords = Array.from(new Set(rawKeywords)).slice(0, 12);

    let value = 'Not found';
    let hit: { text: string; pageNumber: number; batesLabel?: string } | null = null;
    let confidence: ReviewCellConfidence = 'not_found';

    if (col.outputType === 'date') {
      const dateRe =
        /\b(?:\d{4}-\d{2}-\d{2}|(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan\.|Feb\.|Mar\.|Apr\.|Aug\.|Sept\.|Sep\.|Oct\.|Nov\.|Dec\.)\s+\d{1,2},?\s+\d{4}|\d{1,2}\/\d{1,2}\/(?:19|20)\d{2})\b/i;
      hit = pickBestSentence(keywords, dateRe);
      if (hit) {
        const m = dateRe.exec(hit.text);
        if (m) {
          value = m[0];
          confidence = 'medium';
        }
      }
    } else if (col.outputType === 'currency_number') {
      const moneyRe = /\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?(?:\s*(?:million|billion|M|K))?/i;
      hit = pickBestSentence(keywords, moneyRe);
      if (hit) {
        const m = moneyRe.exec(hit.text);
        if (m) {
          value = m[0];
          confidence = 'medium';
        }
      }
    } else if (col.outputType === 'risk_flag') {
      const highRe = /\b(contradict|inaccura|no warrant|without consent|uncapped|breach|indemnif|disput|pre-existing|waiver|admission|conced)\b/i;
      const medRe = /\b(caution|notice|terminat|renew|limit|cap|exception|gap|delay)\b/i;
      hit = pickBestSentence(keywords, highRe) || pickBestSentence(keywords, medRe);
      if (hit) {
        const isHigh = highRe.test(hit.text);
        value = isHigh
          ? `High Risk — ${hit.text.slice(0, 120)}`
          : `Medium Risk — ${hit.text.slice(0, 120)}`;
        confidence = 'low';
      } else if (sentences[0]) {
        hit = sentences[0];
        value = 'Low Risk — no elevated risk terms detected in offline scan';
        confidence = 'low';
      }
    } else if (col.outputType === 'yes_no') {
      hit = pickBestSentence(keywords);
      if (hit) {
        const isNeg = /\b(no |not |never |neither |denied|without |lacked )\b/i.test(
          hit.text
        );
        value = `${isNeg ? 'No' : 'Unclear'} — ${hit.text.slice(0, 120)}`;
        confidence = 'low';
      }
    } else {
      hit = pickBestSentence(keywords);
      if (hit) {
        value = hit.text.slice(0, 180);
        confidence = 'low';
      }
    }

    result[col.id] = {
      value,
      verbatimQuote: hit && value !== 'Not found' ? hit.text : '',
      pageNumber: hit?.pageNumber ?? 1,
      batesLabel: hit?.batesLabel || doc.batesRange,
      pageOrBatesPinpoint: hit
        ? formatPinpointLabel(hit.batesLabel || doc.batesRange, hit.pageNumber)
        : doc.batesRange,
      confidence,
    };
  }

  return result;
}

export class TabularReviewRunner {
  private llmClient: MultiLLMClient;
  private privacyRouter: LocalPrivacyModelRouter;
  private activeRuns = new Map<string, ActiveRunState>();

  constructor(
    private db: LegalDatabase,
    llmClient?: MultiLLMClient,
    privacyRouter?: LocalPrivacyModelRouter
  ) {
    this.llmClient = llmClient ?? new MultiLLMClient(db);
    this.privacyRouter = privacyRouter ?? new LocalPrivacyModelRouter(db);
  }

  isRunning(matrixId: string): boolean {
    return this.activeRuns.has(matrixId);
  }

  pauseRun(matrixId: string): boolean {
    const run = this.activeRuns.get(matrixId);
    if (!run) return false;
    run.paused = true;
    return true;
  }

  cancelRun(matrixId: string): boolean {
    const run = this.activeRuns.get(matrixId);
    if (!run) return false;
    run.controller.abort();
    return true;
  }

  cancelAllRuns(): void {
    for (const run of this.activeRuns.values()) {
      run.controller.abort();
    }
    this.activeRuns.clear();
  }

  private resolveIsCliProvider(providerId: LLMProviderId): boolean {
    if (
      providerId === 'codex-cli' ||
      providerId === 'claude-cli' ||
      providerId === 'agy-acp'
    ) {
      return true;
    }
    const ov = this.db.getCliOverrides()[providerId];
    if (
      ov?.driverKind === 'codex-cli' ||
      ov?.driverKind === 'claude-agent-cli' ||
      ov?.driverKind === 'antigravity-acp'
    ) {
      return true;
    }
    return (
      providerId.startsWith('codex_') ||
      providerId.startsWith('claude_') ||
      providerId.startsWith('antigravity_') ||
      providerId.startsWith('agy_')
    );
  }

  private buildDocumentContext(
    matterId: string,
    doc: MatterDocument,
    pages: DocumentPageAnchor[],
    columns: ReviewMatrixColumn[]
  ): string {
    const fullFormatted = pages
      .map((p) => {
        const batesBit = p.batesLabel || doc.batesRange;
        return `--- [Page ${p.pageNumber}${batesBit ? ` | Bates: ${batesBit}` : ''}] ---\n${p.text}`;
      })
      .join('\n\n');

    if (estimateTokens(fullFormatted) <= MAX_ROW_CONTEXT_TOKENS) {
      return fullFormatted;
    }

    // Oversized document: keep Page 1 lead context + BM25-ranked chunks scoped to this document
    const firstPage = pages[0];
    const leadHeader = firstPage
      ? `--- [Page ${firstPage.pageNumber}${
          firstPage.batesLabel || doc.batesRange
            ? ` | Bates: ${firstPage.batesLabel || doc.batesRange}`
            : ''
        }] ---\n${firstPage.text}`
      : '';
    const leadCapChars = LEAD_PAGE_RESERVE_TOKENS * 4;
    const trimmedLead =
      leadHeader.length > leadCapChars
        ? `${leadHeader.slice(0, leadCapChars).trimEnd()}…`
        : leadHeader;

    const allMatterChunks = this.db.listDocumentChunksForMatter(matterId);
    let docChunks = allMatterChunks.filter((c) => c.documentId === doc.id);
    if (docChunks.length === 0) {
      docChunks = chunkDocumentPages({
        documentId: doc.id,
        matterId,
        pages,
      });
    }

    const query = columns.map((c) => `${c.label} ${c.prompt}`).join(' ');
    const ranked = rankCorpusChunks({
      query,
      chunks: docChunks,
      docs: [doc],
      tokenBudget: RANKED_CHUNKS_BUDGET_TOKENS,
      maxChunksPerDoc: 30,
    });

    const rankedBlocks = ranked.hits
      .sort((a, b) => a.chunk.pageNumber - b.chunk.pageNumber)
      .map((h) => {
        const batesBit = h.chunk.batesLabel || doc.batesRange;
        return `--- [Page ${h.chunk.pageNumber}${batesBit ? ` | Bates: ${batesBit}` : ''}] ---\n${h.excerpt}`;
      })
      .join('\n\n');

    if (!rankedBlocks) return trimmedLead;
    if (!trimmedLead) return rankedBlocks;
    return `${trimmedLead}\n\n[Relevant Ranked Passages]\n${rankedBlocks}`;
  }

  private buildSystemPrompt(matter: Matter): string {
    return [
      'You are LexHarness, a legal document review and structured extraction engine.',
      `Active Forum / Jurisdiction: ${matter.jurisdiction || 'General Jurisdiction'}`,
      'Your task is to extract structured columns from ONE document at a time with strict evidentiary accuracy.',
      'STRICT RULES:',
      '1. Return ONLY a valid JSON object matching this exact schema (no prose, no markdown fences if avoidable):',
      '   { "columns": { "<columnId>": { "value": string, "verbatimQuote": string, "pageNumber": number | null, "batesLabel": string | null, "pageOrBatesPinpoint": string, "confidence": "high" | "medium" | "low" | "not_found" } } }',
      '2. Include every requested columnId in "columns".',
      '3. PRESERVE ALL PRIVACY PLACEHOLDERS VERBATIM (e.g., [CLIENT_DEFENDANT_1], [DATE_REDACTED_1], [AMOUNT_REDACTED_1], [BATES_1-0014], [SSN_REDACTED_1]). Never strip brackets, rename, or guess masked values.',
      '4. Every "verbatimQuote" MUST be copied verbatim as a continuous substring from the supplied document text (max ~240 characters). Do not paraphrase inside verbatimQuote.',
      '5. If the document does not address a column, set value to "Not found", verbatimQuote to "", confidence to "not_found".',
      '6. Respect each column outputType:',
      '   - text: concise 1–3 sentence factual answer.',
      '   - yes_no: start with "Yes", "No", or "Unclear" followed by a brief reason if helpful.',
      '   - date: normalized YYYY-MM-DD (with optional HH:MM:SS) or exact redacted date token such as [DATE_REDACTED_1].',
      '   - currency_number: exact dollar/numeric figure or redacted amount token such as [AMOUNT_REDACTED_1].',
      '   - risk_flag: start with "High Risk", "Medium Risk", "Low Risk", or "None" followed by a concise reason.',
    ].join('\n');
  }

  private buildRowUserPrompt(
    doc: MatterDocument,
    columns: ReviewMatrixColumn[],
    contextText: string
  ): string {
    const schemaLines = columns.map(
      (c) =>
        `- columnId: "${c.id}" | label: "${c.label}" | outputType: "${c.outputType}" | instruction: ${c.prompt}`
    );
    return [
      `DOCUMENT TITLE: ${doc.title}`,
      `FILE: ${doc.fileName}`,
      `BATES RANGE: ${doc.batesRange || 'N/A'}`,
      `CATEGORY: ${doc.category}`,
      '',
      'COLUMNS TO EXTRACT:',
      ...schemaLines,
      '',
      'DOCUMENT TEXT WITH PAGE / BATES MARKERS:',
      contextText,
    ].join('\n');
  }

  async runExtraction(params: {
    matrixId: string;
    scope?: ReviewMatrixRunScope;
    documentId?: string;
    columnId?: string;
    concurrency?: number;
    overrideProvider?: LLMProviderId;
    overrideModel?: string;
    onProgress?: (event: ReviewMatrixProgressEvent) => void;
  }): Promise<ReviewMatrix> {
    const matrix = this.db.getReviewMatrix(params.matrixId);
    if (!matrix) {
      throw new Error(`Review Matrix not found: ${params.matrixId}`);
    }
    const matter = this.db.getMatter(matrix.matterId);
    if (!matter) {
      throw new Error(`Matter not found for Review Matrix: ${matrix.matterId}`);
    }

    if (this.activeRuns.has(matrix.id)) {
      throw new Error('An extraction run is already active for this Review Matrix.');
    }

    const scope: ReviewMatrixRunScope = params.scope || 'pending_only';
    const orderedColumns = [...matrix.columns].sort(
      (a, b) => a.orderIndex - b.orderIndex
    );
    const allDocs = this.db.listDocuments(matter.id);
    const docsById = new Map(allDocs.map((d) => [d.id, d]));
    const cellMap = new Map(matrix.cells.map((c) => [`${c.documentId}::${c.columnId}`, c]));

    const targetDocIds =
      scope === 'row' || scope === 'cell'
        ? params.documentId
          ? [params.documentId]
          : []
        : matrix.documentIds;

    const targetColsBase =
      scope === 'column' || scope === 'cell'
        ? params.columnId
          ? orderedColumns.filter((c) => c.id === params.columnId)
          : []
        : orderedColumns;

    const runId = `mxrun-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
    const controller = new AbortController();
    const runState: ActiveRunState = {
      runId,
      controller,
      paused: false,
      matterId: matter.id,
    };
    this.activeRuns.set(matrix.id, runState);

    const rowTasks: RowTask[] = [];
    const needsOcrCells: ReviewMatrixCell[] = [];
    const nowIso = new Date().toISOString();

    for (const docId of targetDocIds) {
      const doc = docsById.get(docId);
      if (!doc) continue;

      const colsForDoc =
        scope === 'pending_only'
          ? targetColsBase.filter((col) => {
              const existing = cellMap.get(`${doc.id}::${col.id}`);
              if (!existing) return true;
              if (existing.isManualOverride) return false;
              return (
                existing.status === 'pending' ||
                existing.status === 'paused' ||
                existing.status === 'error'
              );
            })
          : targetColsBase;

      if (colsForDoc.length === 0) continue;

      if (
        doc.extractionStatus === 'scanned_no_text' ||
        !doc.content ||
        !doc.content.trim()
      ) {
        for (const col of colsForDoc) {
          needsOcrCells.push({
            id: `${matrix.id}::${doc.id}::${col.id}`,
            matrixId: matrix.id,
            documentId: doc.id,
            sourceDocId: doc.id,
            columnId: col.id,
            value:
              doc.extractionStatus === 'scanned_no_text'
                ? 'Scanned PDF — Extract Text required'
                : 'No readable text in exhibit',
            verbatimQuote: '',
            pageOrBatesPinpoint: doc.batesRange || '',
            confidence: 'not_found',
            status: 'needs_ocr',
            updatedAt: nowIso,
          });
        }
        continue;
      }

      const pages = getEffectivePages(this.db, doc);
      const contextText = this.buildDocumentContext(matter.id, doc, pages, colsForDoc);
      rowTasks.push({
        doc,
        columns: colsForDoc,
        pages,
        contextText,
      });
    }

    if (needsOcrCells.length > 0) {
      this.db.upsertReviewMatrixCellsBatch(needsOcrCells, matter.id, true);
    }

    const totalRows = rowTasks.length;
    const totalCells = rowTasks.reduce((sum, t) => sum + t.columns.length, 0);

    if (totalRows === 0) {
      this.activeRuns.delete(matrix.id);
      params.onProgress?.({
        matrixId: matrix.id,
        matterId: matter.id,
        runId,
        status: 'completed',
        completedCells: 0,
        totalCells: 0,
        completedRows: 0,
        totalRows: 0,
        activeDocIds: [],
        updatedCells: needsOcrCells.length > 0 ? needsOcrCells : undefined,
      });
      return this.db.getReviewMatrix(matrix.id) ?? matrix;
    }

    const usageCalls: UsageCallBreakdown[] = [];
    let completedCells = 0;
    let completedRows = 0;
    const activeDocIds = new Set<string>();
    const startedDocIds = new Set<string>();

    const emitProgress = (
      status: ReviewMatrixProgressEvent['status'],
      updatedCells?: ReviewMatrixCell[],
      errorMessage?: string
    ) => {
      params.onProgress?.({
        matrixId: matrix.id,
        matterId: matter.id,
        runId,
        status,
        completedCells,
        totalCells,
        completedRows,
        totalRows,
        activeDocIds: Array.from(activeDocIds),
        updatedCells,
        errorMessage,
      });
    };

    try {
      // Emit initial OCR-skipped cells immediately
      if (needsOcrCells.length > 0) {
        emitProgress('running', needsOcrCells);
      }

      // Build shared fail-closed PII vault ONCE across all target documents & column prompts
      const advConfig = this.db.getAdversarialConfig();
      const privacySettings = this.db.getPrivacyRoutingSettings();
      const rawSystemPrompt = this.buildSystemPrompt(matter);
      const schemaSummary = targetColsBase
        .map((c) => `${c.label} (${c.outputType}): ${c.prompt}`)
        .join('\n');
      const combinedCorpusForVault = rowTasks
        .map(
          (t) =>
            `DOCUMENT: ${t.doc.title}\nFILE: ${t.doc.fileName}\nBates Range: ${t.doc.batesRange}\n${t.contextText}`
        )
        .join('\n\n---\n\n');

      const explicitOverrideProvider =
        params.overrideProvider || matrix.overrideProvider;
      const explicitOverrideModel = params.overrideModel || matrix.overrideModel;

      const routingResult = await this.privacyRouter.evaluateAndScrub({
        matter,
        userPrompt: schemaSummary,
        corpusExcerpts: combinedCorpusForVault,
        taskIntent: 'lookup_extract',
        responseStyle: 'concise',
        systemPrompts: {
          primarySystemPrompt: rawSystemPrompt,
          citationAuditorSystemPrompt: '',
          opposingCounselSystemPrompt: '',
        },
        documentFilenames: rowTasks.map((t) => t.doc.fileName),
        overrideProvider: explicitOverrideProvider,
        overrideModel: explicitOverrideModel,
        persistLog: true,
      });

      const vault: PiiScrubberVault = routingResult.vault;
      const scrubbedSystemPrompt =
        routingResult.scrubbedSystemPrompts?.primarySystemPrompt ??
        vault.scrub(rawSystemPrompt).scrubbedText;

      // Determine final provider & model honoring policyMode, matrix preference, and explicit overrides
      let selectedProvider: LLMProviderId;
      let selectedModel: string;
      if (
        explicitOverrideModel ||
        matrix.routingPreference === 'frontier' ||
        privacySettings.policyMode === 'force_frontier'
      ) {
        selectedProvider = explicitOverrideProvider || advConfig.primaryProvider;
        selectedModel = explicitOverrideModel || advConfig.primaryModel;
      } else {
        selectedProvider =
          routingResult.selectedProvider || advConfig.primaryProvider;
        selectedModel = routingResult.selectedModel || advConfig.primaryModel;
      }

      const defaultConcurrency = this.resolveIsCliProvider(selectedProvider) ? 2 : 3;
      const concurrency = Math.max(
        1,
        Math.min(5, Math.round(params.concurrency ?? defaultConcurrency))
      );

      // Mark queued rows as pending only if currently missing, keep UI informed
      emitProgress('running');

      const markUnstartedRowsPaused = () => {
        const pausedCells: ReviewMatrixCell[] = [];
        const ts = new Date().toISOString();
        for (const task of rowTasks) {
          if (startedDocIds.has(task.doc.id)) continue;
          for (const col of task.columns) {
            const existing = cellMap.get(`${task.doc.id}::${col.id}`);
            pausedCells.push({
              id: `${matrix.id}::${task.doc.id}::${col.id}`,
              matrixId: matrix.id,
              documentId: task.doc.id,
              sourceDocId: task.doc.id,
              columnId: col.id,
              value: existing?.value ?? '',
              verbatimQuote: existing?.verbatimQuote ?? '',
              pageNumber: existing?.pageNumber,
              batesLabel: existing?.batesLabel,
              pageOrBatesPinpoint: existing?.pageOrBatesPinpoint ?? '',
              confidence: existing?.confidence ?? 'low',
              quoteMatchType: existing?.quoteMatchType,
              status: 'paused',
              isManualOverride: existing?.isManualOverride,
              promotedFactId: existing?.promotedFactId,
              modelUsed: existing?.modelUsed,
              updatedAt: ts,
            });
          }
        }
        if (pausedCells.length > 0) {
          this.db.upsertReviewMatrixCellsBatch(pausedCells, matter.id, true);
          emitProgress(
            controller.signal.aborted ? 'cancelled' : 'paused',
            pausedCells
          );
        }
      };

      let nextTaskIndex = 0;

      const processRowTask = async (task: RowTask): Promise<void> => {
        startedDocIds.add(task.doc.id);
        activeDocIds.add(task.doc.id);

        const tsStart = new Date().toISOString();
        const runningCells: ReviewMatrixCell[] = task.columns.map((col) => {
          const existing = cellMap.get(`${task.doc.id}::${col.id}`);
          return {
            id: `${matrix.id}::${task.doc.id}::${col.id}`,
            matrixId: matrix.id,
            documentId: task.doc.id,
            sourceDocId: task.doc.id,
            columnId: col.id,
            value: existing?.value ?? '',
            verbatimQuote: existing?.verbatimQuote ?? '',
            pageNumber: existing?.pageNumber,
            batesLabel: existing?.batesLabel,
            pageOrBatesPinpoint: existing?.pageOrBatesPinpoint ?? '',
            confidence: existing?.confidence ?? 'low',
            quoteMatchType: existing?.quoteMatchType,
            status: 'running',
            isManualOverride: false,
            promotedFactId: existing?.promotedFactId,
            modelUsed: existing?.modelUsed,
            updatedAt: tsStart,
          };
        });
        this.db.upsertReviewMatrixCellsBatch(runningCells, matter.id, false);
        emitProgress('running', runningCells);

        try {
          const rawRowPrompt = this.buildRowUserPrompt(
            task.doc,
            task.columns,
            task.contextText
          );
          const scrubbedRowPrompt = vault.scrub(rawRowPrompt).scrubbedText;

          // Fail-closed outbound leak assertion per row
          vault.assertNoLeaks([scrubbedSystemPrompt, scrubbedRowPrompt]);

          const llmRes = await this.llmClient.generateText({
            provider: selectedProvider,
            model: selectedModel,
            systemPrompt: scrubbedSystemPrompt,
            userPrompt: scrubbedRowPrompt,
            temperature: 0.1,
            signal: controller.signal,
          });

          if (llmRes.usage) {
            usageCalls.push({
              role: 'tabular_review',
              provider: llmRes.providerUsed || selectedProvider,
              model: llmRes.modelUsed || selectedModel,
              inputTokens: llmRes.usage.inputTokens,
              outputTokens: llmRes.usage.outputTokens,
              cachedTokens: llmRes.usage.cachedTokens,
              costUSD: llmRes.usage.estimatedCostUSD,
              isEstimated: llmRes.usage.isEstimated,
            });
          }

          let extractedMap: Record<string, RawExtractedColumn>;
          let modelLabel: string;
          if (!llmRes.usedLiveApi) {
            extractedMap = extractRowLocallyFallback(
              task.doc,
              task.pages,
              task.columns
            );
            modelLabel = `${selectedModel} (Offline Extract)`;
          } else {
            extractedMap = parseStructuredExtractionJson(llmRes.text);
            modelLabel = llmRes.modelUsed || selectedModel;
          }

          const tsDone = new Date().toISOString();
          const finalCells: ReviewMatrixCell[] = task.columns.map((col) => {
            const rawEntry = extractedMap[col.id] || extractedMap[col.label] || {};
            const existing = cellMap.get(`${task.doc.id}::${col.id}`);

            // Rehydrate EVERY extracted field locally BEFORE quote verification
            const rawVal =
              rawEntry.value !== undefined && rawEntry.value !== null
                ? String(rawEntry.value)
                : '';
            const rehydratedValue = normalizeExtractedValue(
              vault.rehydrate(rawVal),
              col.outputType
            );
            const rawQuote =
              rawEntry.verbatimQuote !== undefined && rawEntry.verbatimQuote !== null
                ? String(rawEntry.verbatimQuote)
                : '';
            const rehydratedQuote = vault.rehydrate(rawQuote).trim();

            const rawPageNum =
              typeof rawEntry.pageNumber === 'number' &&
              Number.isFinite(rawEntry.pageNumber)
                ? Math.round(rawEntry.pageNumber)
                : typeof rawEntry.pageNumber === 'string' && /^\d+$/.test(rawEntry.pageNumber.trim())
                ? parseInt(rawEntry.pageNumber.trim(), 10)
                : undefined;
            const rehydratedBates = rawEntry.batesLabel
              ? vault.rehydrate(String(rawEntry.batesLabel)).trim()
              : undefined;
            const rehydratedRawPinpoint = rawEntry.pageOrBatesPinpoint
              ? vault.rehydrate(String(rawEntry.pageOrBatesPinpoint)).trim()
              : undefined;

            let confidence = normalizeConfidence(rawEntry.confidence);
            if (rehydratedValue === 'Not found' && !rehydratedQuote) {
              confidence = 'not_found';
            }

            let resolvedPageNumber = rawPageNum;
            let resolvedBatesLabel = rehydratedBates;
            let quoteMatchType: ReviewMatrixCell['quoteMatchType'] | undefined;

            if (rehydratedQuote && rehydratedQuote.length >= 6) {
              const docWithPages: MatterDocument = {
                ...task.doc,
                pages: task.pages,
              };
              const fidelity = evaluateQuoteFidelity(
                rehydratedQuote,
                [docWithPages],
                task.doc.id,
                rawPageNum
              );
              quoteMatchType = fidelity.matchType;
              if (fidelity.matchType !== 'NOT_FOUND') {
                resolvedPageNumber = fidelity.pageNumber ?? rawPageNum;
                resolvedBatesLabel =
                  fidelity.batesLabel || rehydratedBates || task.doc.batesRange;
              }
            }

            const pageOrBatesPinpoint = formatPinpointLabel(
              resolvedBatesLabel || task.doc.batesRange,
              resolvedPageNumber,
              rehydratedRawPinpoint
            );

            return {
              id: `${matrix.id}::${task.doc.id}::${col.id}`,
              matrixId: matrix.id,
              documentId: task.doc.id,
              sourceDocId: task.doc.id,
              columnId: col.id,
              value: rehydratedValue,
              verbatimQuote: rehydratedQuote,
              pageNumber: resolvedPageNumber,
              batesLabel: resolvedBatesLabel || task.doc.batesRange || undefined,
              pageOrBatesPinpoint,
              confidence,
              quoteMatchType,
              status: 'completed',
              errorMessage: undefined,
              isManualOverride: false,
              promotedFactId: existing?.promotedFactId,
              modelUsed: modelLabel,
              updatedAt: tsDone,
            };
          });

          this.db.upsertReviewMatrixCellsBatch(finalCells, matter.id, true);
          completedCells += finalCells.length;
          completedRows += 1;
          activeDocIds.delete(task.doc.id);
          emitProgress('running', finalCells);
        } catch (err) {
          activeDocIds.delete(task.doc.id);
          if (isTurnCancelledError(err) || controller.signal.aborted) {
            const tsCancel = new Date().toISOString();
            const pausedCells: ReviewMatrixCell[] = task.columns.map((col) => {
              const existing = cellMap.get(`${task.doc.id}::${col.id}`);
              return {
                id: `${matrix.id}::${task.doc.id}::${col.id}`,
                matrixId: matrix.id,
                documentId: task.doc.id,
                sourceDocId: task.doc.id,
                columnId: col.id,
                value: existing?.value ?? '',
                verbatimQuote: existing?.verbatimQuote ?? '',
                pageNumber: existing?.pageNumber,
                batesLabel: existing?.batesLabel,
                pageOrBatesPinpoint: existing?.pageOrBatesPinpoint ?? '',
                confidence: existing?.confidence ?? 'low',
                quoteMatchType: existing?.quoteMatchType,
                status: 'paused',
                isManualOverride: existing?.isManualOverride,
                promotedFactId: existing?.promotedFactId,
                modelUsed: existing?.modelUsed,
                updatedAt: tsCancel,
              };
            });
            this.db.upsertReviewMatrixCellsBatch(pausedCells, matter.id, true);
            emitProgress('cancelled', pausedCells);
            return;
          }

          const message =
            err instanceof Error ? err.message : 'Row extraction failed.';
          const tsErr = new Date().toISOString();
          const errorCells: ReviewMatrixCell[] = task.columns.map((col) => {
            const existing = cellMap.get(`${task.doc.id}::${col.id}`);
            return {
              id: `${matrix.id}::${task.doc.id}::${col.id}`,
              matrixId: matrix.id,
              documentId: task.doc.id,
              sourceDocId: task.doc.id,
              columnId: col.id,
              value: existing?.value ?? '',
              verbatimQuote: existing?.verbatimQuote ?? '',
              pageNumber: existing?.pageNumber,
              batesLabel: existing?.batesLabel,
              pageOrBatesPinpoint: existing?.pageOrBatesPinpoint ?? '',
              confidence: existing?.confidence ?? 'low',
              quoteMatchType: existing?.quoteMatchType,
              status: 'error',
              errorMessage: message,
              isManualOverride: existing?.isManualOverride,
              promotedFactId: existing?.promotedFactId,
              modelUsed: selectedModel,
              updatedAt: tsErr,
            };
          });
          this.db.upsertReviewMatrixCellsBatch(errorCells, matter.id, true);
          completedRows += 1;
          emitProgress('running', errorCells, message);
        }
      };

      const worker = async (): Promise<void> => {
        while (true) {
          if (controller.signal.aborted || runState.paused) {
            break;
          }
          const idx = nextTaskIndex++;
          if (idx >= rowTasks.length) {
            break;
          }
          await processRowTask(rowTasks[idx]);
        }
      };

      const workerCount = Math.min(concurrency, rowTasks.length);
      await Promise.all(Array.from({ length: workerCount }, () => worker()));

      if (controller.signal.aborted || runState.paused) {
        markUnstartedRowsPaused();
      }

      const lastRunAt = new Date().toISOString();
      this.db.updateReviewMatrix({
        matrixId: matrix.id,
        lastRunAt,
      });

      // Persist aggregated spend & tokens to turn_usage_ledger even on pause/cancel
      if (usageCalls.length > 0) {
        const totalIn = usageCalls.reduce((s, c) => s + c.inputTokens, 0);
        const totalOut = usageCalls.reduce((s, c) => s + c.outputTokens, 0);
        const totalCached = usageCalls.reduce((s, c) => s + c.cachedTokens, 0);
        const totalCost = usageCalls.reduce((s, c) => s + c.costUSD, 0);
        const anyEstimated = usageCalls.some((c) => c.isEstimated);

        this.db.insertTurnUsage({
          id: `usage-mx-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
          matterId: matter.id,
          provider: selectedProvider,
          model: selectedModel,
          taskIntent: 'lookup_extract',
          responseStyle: 'concise',
          inputTokens: totalIn,
          outputTokens: totalOut,
          cachedTokens: totalCached,
          totalTokens: totalIn + totalOut,
          costUSD: Number(totalCost.toFixed(6)),
          isEstimated: anyEstimated,
          callCount: usageCalls.length,
          calls: usageCalls,
          createdAt: lastRunAt,
        });
      }

      const finalStatus: ReviewMatrixProgressEvent['status'] =
        controller.signal.aborted
          ? 'cancelled'
          : runState.paused
          ? 'paused'
          : 'completed';
      emitProgress(finalStatus);
      return this.db.getReviewMatrix(matrix.id) ?? matrix;
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Review Matrix extraction failed.';
      emitProgress(controller.signal.aborted ? 'cancelled' : 'error', undefined, msg);
      throw err;
    } finally {
      this.activeRuns.delete(matrix.id);
    }
  }
}
