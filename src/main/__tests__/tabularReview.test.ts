import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LegalDatabase } from '../db/database';
import { TabularReviewRunner } from '../agent/TabularReviewRunner';
import { MultiLLMClient, LLMCompletionRequest } from '../agent/providers/MultiLLMClient';
import { TurnCancelledError } from '../agent/providers/CliAgentDriverManager';
import {
  exportReviewMatrixCsv,
  exportReviewMatrixDocxBuffer,
  exportReviewMatrixXlsxBuffer,
  extractZipEntries,
  parseDocxBuffer,
  parseXlsxBuffer,
  sanitizeSpreadsheetFormula,
} from '../tools/DocxParser';
import {
  BUILT_IN_REVIEW_MATRIX_TEMPLATES,
  cloneTemplateColumns,
} from '../../shared/reviewMatrixTemplates';
import { evaluateQuoteFidelity } from '../../shared/sourceVerification';
import { Matter, MatterDocument, ReviewMatrix, ReviewMatrixProgressEvent } from '../../shared/types';
import { TUTORIAL_SAMPLE_MATTER_ID } from '../db/tutorialSampleCase';

describe('Multi-Document Tabular Review Matrix (Issue #20)', () => {
  let tmpDir: string;
  let db: LegalDatabase;

  beforeEach(async () => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lexharness-matrix-test-'));
    db = new LegalDatabase(tmpDir);
    await db.initialize();
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  const seedCommercialMatter = () => {
    const now = new Date().toISOString();
    const matter: Matter = {
      id: 'matter-vance-diligence',
      name: 'Vance Acquisition Diligence',
      clientName: 'Evelyn Vance',
      matterNumber: '2026-MA-09120',
      practiceArea: 'general_transactional',
      jurisdiction: 'Delaware Court of Chancery',
      citationStyle: 'The Bluebook (21st Ed.)',
      folderPath: '/Users/counsel/Matters/Evelyn_Vance_2026',
      createdAt: now,
      updatedAt: now,
    };
    db.insertMatter(matter);

    const doc1: MatterDocument = {
      id: 'doc-msa-1',
      matterId: matter.id,
      title: 'Northstar Vendor MSA',
      fileName: 'Evelyn_Vance_Northstar_MSA.pdf',
      category: 'CONTRACT',
      batesRange: 'VANCE-0001 to VANCE-0002',
      pageCount: 2,
      summary: 'Master Services Agreement with Northstar.',
      content: [
        '[BATES: VANCE-0001 | PAGE 1]',
        'This Master Services Agreement is effective March 14, 2026 between Evelyn Vance (SSN 123-45-6789) and Northstar Logistics LLC.',
        'Aggregate liability under this Agreement is capped at $418,732.19 except for indemnification.',
        '',
        '[BATES: VANCE-0002 | PAGE 2]',
        'Either party may terminate for convenience upon sixty (60) days written notice. Automatic renewal applies unless cancelled.',
      ].join('\n'),
      createdAt: now,
      updatedAt: now,
    };

    const doc2: MatterDocument = {
      id: 'doc-lease-2',
      matterId: matter.id,
      title: 'Harborview Warehouse Lease',
      fileName: 'Harborview_Lease.pdf',
      category: 'CONTRACT',
      batesRange: 'VANCE-0010 to VANCE-0011',
      pageCount: 2,
      summary: 'Commercial warehouse lease agreement.',
      content: [
        '[BATES: VANCE-0010 | PAGE 1]',
        'Lease executed April 02, 2026 for tenant Evelyn Vance with annual base rent of $125,000.00.',
        '',
        '[BATES: VANCE-0011 | PAGE 2]',
        'No termination for convenience is permitted during the five-year initial term. Assignment requires prior written consent.',
      ].join('\n'),
      createdAt: now,
      updatedAt: now,
    };

    db.insertDocument(doc1);
    db.insertDocument(doc2);
    return { matter, doc1, doc2 };
  };

  it('persists matrices, columns, reordering, firm templates, and cascades on deleteMatter', async () => {
    const { matter, doc1, doc2 } = seedCommercialMatter();

    // Built-in starter templates are seeded and protected from deletion
    const initialTemplates = db.listReviewMatrixTemplates();
    expect(initialTemplates.length).toBeGreaterThanOrEqual(4);
    for (const tpl of BUILT_IN_REVIEW_MATRIX_TEMPLATES) {
      expect(initialTemplates.some((t) => t.id === tpl.id && t.isBuiltIn)).toBe(true);
      expect(db.deleteReviewMatrixTemplate(tpl.id)).toBe(false);
    }

    const contractTpl = initialTemplates.find((t) => t.id === 'tpl-contract-diligence')!;
    const cols = cloneTemplateColumns(contractTpl.columns).slice(0, 3);
    const now = new Date().toISOString();
    const matrix: ReviewMatrix = {
      id: 'matrix-test-persist',
      matterId: matter.id,
      name: 'MSA & Lease Review',
      templateId: contractTpl.id,
      documentIds: [doc1.id, doc2.id],
      columns: cols,
      cells: [
        {
          id: `matrix-test-persist::${doc1.id}::${cols[0].id}`,
          matrixId: 'matrix-test-persist',
          documentId: doc1.id,
          sourceDocId: doc1.id,
          columnId: cols[0].id,
          value: 'Northstar Logistics LLC',
          verbatimQuote: 'Northstar Logistics LLC',
          pageNumber: 1,
          batesLabel: 'VANCE-0001',
          pageOrBatesPinpoint: 'VANCE-0001 · p. 1',
          confidence: 'high',
          quoteMatchType: 'EXACT',
          status: 'completed',
          updatedAt: now,
        },
        {
          id: `matrix-test-persist::${doc1.id}::${cols[2].id}`,
          matrixId: 'matrix-test-persist',
          documentId: doc1.id,
          sourceDocId: doc1.id,
          columnId: cols[2].id,
          value: 'Auto-renews annually',
          verbatimQuote: 'Automatic renewal applies unless cancelled.',
          pageNumber: 2,
          batesLabel: 'VANCE-0002',
          pageOrBatesPinpoint: 'VANCE-0002 · p. 2',
          confidence: 'high',
          quoteMatchType: 'EXACT',
          status: 'completed',
          updatedAt: now,
        },
      ],
      routingPreference: 'auto_economy',
      createdAt: now,
      updatedAt: now,
    };

    db.insertReviewMatrix(matrix);

    // Reorder first two columns and drop the 3rd — verify orphaned cell is pruned
    const reordered = [
      { ...cols[1], orderIndex: 0 },
      { ...cols[0], orderIndex: 1 },
    ];
    const updated = db.updateReviewMatrix({
      matrixId: matrix.id,
      columns: reordered,
    });
    expect(updated?.columns.map((c) => c.id)).toEqual([cols[1].id, cols[0].id]);
    expect(updated?.cells.length).toBe(1);
    expect(updated?.cells[0].columnId).toBe(cols[0].id);

    // Save custom Firm Template and verify visible across a second matter + disk reload
    const savedTpl = db.saveReviewMatrixTemplate({
      name: 'Firm Vendor Diligence',
      category: 'custom',
      description: 'Custom reusable column schema.',
      columns: reordered,
    });
    expect(savedTpl.isBuiltIn).toBe(false);

    const reloadedDb = new LegalDatabase(tmpDir);
    await reloadedDb.initialize();
    const reloadedMatrix = reloadedDb.getReviewMatrix(matrix.id);
    expect(reloadedMatrix?.name).toBe('MSA & Lease Review');
    expect(reloadedMatrix?.columns.map((c) => c.id)).toEqual([cols[1].id, cols[0].id]);
    expect(reloadedMatrix?.cells[0].value).toBe('Northstar Logistics LLC');

    const reloadedTemplates = reloadedDb.listReviewMatrixTemplates();
    expect(reloadedTemplates.some((t) => t.id === savedTpl.id && !t.isBuiltIn)).toBe(true);
    expect(reloadedDb.deleteReviewMatrixTemplate(savedTpl.id)).toBe(true);

    // Deleting the matter cascades to review_matrices and review_matrix_cells
    reloadedDb.deleteMatter(matter.id);
    expect(reloadedDb.getReviewMatrix(matrix.id)).toBeNull();
    expect(reloadedDb.listReviewMatrices(matter.id)).toEqual([]);
  });

  it('scrubs PII fail-closed on outbound calls, rehydrates locally, verifies exact quotes, honors routing policy, and logs usage', async () => {
    const { matter, doc1 } = seedCommercialMatter();

    // Ensure smart_routing selects FAST_ECONOMY
    db.savePrivacyRoutingSettings({
      policyMode: 'smart_routing',
      economyModelProvider: 'agy-acp',
      economyModel: 'gemini-3.8-flash',
    });

    const now = new Date().toISOString();
    const cols = [
      {
        id: 'col-date',
        label: 'Effective Date',
        prompt: 'Extract effective date.',
        outputType: 'date' as const,
        orderIndex: 0,
      },
      {
        id: 'col-cap',
        label: 'Liability Cap',
        prompt: 'Extract liability cap dollar amount.',
        outputType: 'currency_number' as const,
        orderIndex: 1,
      },
    ];
    const matrix = db.insertReviewMatrix({
      id: 'matrix-pii-test',
      matterId: matter.id,
      name: 'PII Scrubbing Verification',
      documentIds: [doc1.id],
      columns: cols,
      cells: [],
      routingPreference: 'auto_economy',
      createdAt: now,
      updatedAt: now,
    });

    const capturedRequests: LLMCompletionRequest[] = [];
    const mockClient = new MultiLLMClient(db);
    vi.spyOn(mockClient, 'generateText').mockImplementation(async (req) => {
      capturedRequests.push(req);
      // Extract placeholder tokens present in the scrubbed outbound prompt
      const dateToken = /\[DATE_REDACTED_\d+\]/.exec(req.userPrompt)?.[0] || '';
      const amtToken = /\[AMOUNT_REDACTED_\d+\]/.exec(req.userPrompt)?.[0] || '';
      const batesToken =
        /\bBATES_\d+-0001\b/.exec(req.userPrompt)?.[0] ||
        /\[CLIENT_DEFENDANT_\d+\]-0001/.exec(req.userPrompt)?.[0] ||
        '';
      const clientToken = /\[CLIENT_DEFENDANT_\d+\]/.exec(req.userPrompt)?.[0] || '';
      const ssnToken = /\[SSN_REDACTED_\d+\]/.exec(req.userPrompt)?.[0] || '';

      expect(dateToken).toBeTruthy();
      expect(amtToken).toBeTruthy();
      expect(batesToken).toBeTruthy();
      expect(clientToken).toBeTruthy();
      expect(ssnToken).toBeTruthy();

      const payload = {
        columns: {
          'col-date': {
            value: dateToken,
            verbatimQuote: `This Master Services Agreement is effective ${dateToken} between ${clientToken} (SSN ${ssnToken}) and Northstar Logistics LLC.`,
            pageNumber: 1,
            batesLabel: batesToken,
            pageOrBatesPinpoint: `${batesToken} · p. 1`,
            confidence: 'high',
          },
          'col-cap': {
            value: amtToken,
            verbatimQuote: `Aggregate liability under this Agreement is capped at ${amtToken} except for indemnification.`,
            pageNumber: 1,
            batesLabel: batesToken,
            pageOrBatesPinpoint: `${batesToken} · p. 1`,
            confidence: 'high',
          },
        },
      };

      return {
        text: JSON.stringify(payload),
        usedLiveApi: true,
        providerUsed: req.provider,
        modelUsed: req.model,
        usage: {
          inputTokens: 420,
          outputTokens: 110,
          cachedTokens: 0,
          totalTokens: 530,
          estimatedCostUSD: 0.0012,
          isEstimated: false,
          provider: req.provider,
          model: req.model,
        },
      };
    });

    const runner = new TabularReviewRunner(db, mockClient);
    const resultMatrix = await runner.runExtraction({
      matrixId: matrix.id,
      concurrency: 2,
    });

    // Zero raw PII may appear in ANY outbound request
    expect(capturedRequests.length).toBe(1);
    const outboundAll = `${capturedRequests[0].systemPrompt}\n${capturedRequests[0].userPrompt}`;
    expect(outboundAll).not.toContain('Evelyn Vance');
    expect(outboundAll).not.toContain('123-45-6789');
    expect(outboundAll).not.toContain('March 14, 2026');
    expect(outboundAll).not.toContain('$418,732.19');
    expect(outboundAll).not.toContain('VANCE-0001');

    // Local rehydration & EXACT quote verification succeeded
    const dateCell = resultMatrix.cells.find((c) => c.columnId === 'col-date')!;
    const capCell = resultMatrix.cells.find((c) => c.columnId === 'col-cap')!;
    expect(dateCell.value).toBe('March 14, 2026');
    expect(dateCell.verbatimQuote).toContain('Evelyn Vance');
    expect(dateCell.verbatimQuote).toContain('123-45-6789');
    expect(dateCell.batesLabel).toBe('VANCE-0001');
    expect(dateCell.quoteMatchType).toBe('EXACT');
    expect(dateCell.pageNumber).toBe(1);

    expect(capCell.value).toBe('$418,732.19');
    expect(capCell.quoteMatchType).toBe('EXACT');

    // Spend ledger recorded tabular_review call
    const ledger = db.listTurnUsage({ matterId: matter.id });
    expect(ledger.length).toBe(1);
    expect(ledger[0].totalTokens).toBe(530);
    expect(ledger[0].calls?.[0].role).toBe('tabular_review');

    // force_frontier overrides auto_economy routing
    db.savePrivacyRoutingSettings({ policyMode: 'force_frontier' });
    const advCfg = db.getAdversarialConfig();
    capturedRequests.length = 0;
    await runner.runExtraction({ matrixId: matrix.id, scope: 'all' });
    expect(capturedRequests[0].model).toBe(advCfg.primaryModel);
  });

  it('supports pause/resume, cancel, scoped cell/column re-run, and scanned PDF needs_ocr skipping', async () => {
    const { matter, doc1, doc2 } = seedCommercialMatter();
    const now = new Date().toISOString();
    const scannedDoc: MatterDocument = {
      id: 'doc-scanned-3',
      matterId: matter.id,
      title: 'Scanned Addendum',
      fileName: 'Scanned_Addendum.pdf',
      category: 'EXHIBIT',
      batesRange: 'VANCE-0020',
      pageCount: 1,
      summary: 'Image-only PDF.',
      content: '',
      extractionStatus: 'scanned_no_text',
      createdAt: now,
      updatedAt: now,
    };
    db.insertDocument(scannedDoc);

    const cols = [
      {
        id: 'col-a',
        label: 'Summary',
        prompt: 'Summarize term.',
        outputType: 'text' as const,
        orderIndex: 0,
      },
      {
        id: 'col-b',
        label: 'Risk',
        prompt: 'Assess risk.',
        outputType: 'risk_flag' as const,
        orderIndex: 1,
      },
    ];
    const matrix = db.insertReviewMatrix({
      id: 'matrix-control-test',
      matterId: matter.id,
      name: 'Control Flow Matrix',
      documentIds: [doc1.id, doc2.id, scannedDoc.id],
      columns: cols,
      cells: [],
      routingPreference: 'frontier',
      createdAt: now,
      updatedAt: now,
    });

    const invokedDocs: string[] = [];
    const mockClient = new MultiLLMClient(db);
    let runner!: TabularReviewRunner;
    vi.spyOn(mockClient, 'generateText').mockImplementation(async (req) => {
      const isDoc1 = req.userPrompt.includes('Northstar Vendor MSA');
      invokedDocs.push(isDoc1 ? doc1.id : doc2.id);
      if (invokedDocs.length === 1) {
        runner.pauseRun(matrix.id);
      }
      return {
        text: JSON.stringify({
          columns: {
            'col-a': {
              value: isDoc1 ? 'Sixty-day convenience termination' : 'Five-year initial term',
              verbatimQuote: '',
              pageNumber: 1,
              confidence: 'high',
            },
            'col-b': {
              value: isDoc1 ? 'Medium Risk — auto-renewal' : 'Low Risk — standard term',
              verbatimQuote: '',
              pageNumber: 2,
              confidence: 'medium',
            },
          },
        }),
        usedLiveApi: true,
        providerUsed: req.provider,
        modelUsed: req.model,
      };
    });

    runner = new TabularReviewRunner(db, mockClient);
    const events: ReviewMatrixProgressEvent[] = [];

    // Run with concurrency 1 so pause stops doc2 cleanly
    const pausedMatrix = await runner.runExtraction({
      matrixId: matrix.id,
      concurrency: 1,
      onProgress: (e) => events.push(e),
    });

    expect(events[events.length - 1].status).toBe('paused');
    // Scanned PDF skipped without LLM call
    expect(invokedDocs).toEqual([doc1.id]);
    const scannedCell = pausedMatrix.cells.find(
      (c) => c.documentId === scannedDoc.id && c.columnId === 'col-a'
    )!;
    expect(scannedCell.status).toBe('needs_ocr');
    expect(
      pausedMatrix.cells.find((c) => c.documentId === doc2.id && c.columnId === 'col-a')
        ?.status
    ).toBe('paused');

    // Resume (pending_only) processes doc2 only, preserving doc1
    invokedDocs.length = 0;
    const resumedMatrix = await runner.runExtraction({
      matrixId: matrix.id,
      scope: 'pending_only',
      concurrency: 1,
    });
    expect(invokedDocs).toEqual([doc2.id]);
    expect(
      resumedMatrix.cells.find((c) => c.documentId === doc2.id && c.columnId === 'col-a')
        ?.status
    ).toBe('completed');

    // Attorney manual override preserved on pending_only, targeted cleanly on cell scope
    db.updateReviewMatrixCellManual({
      matrixId: matrix.id,
      documentId: doc1.id,
      columnId: 'col-a',
      value: 'Attorney Edited Note',
    });
    invokedDocs.length = 0;
    await runner.runExtraction({
      matrixId: matrix.id,
      scope: 'cell',
      documentId: doc1.id,
      columnId: 'col-b',
    });
    expect(invokedDocs).toEqual([doc1.id]);
    expect(
      db
        .getReviewMatrix(matrix.id)
        ?.cells.find((c) => c.documentId === doc1.id && c.columnId === 'col-a')
        ?.value
    ).toBe('Attorney Edited Note');

    // Verify cancelRun aborts in-flight promise cleanly
    vi.spyOn(mockClient, 'generateText').mockImplementation(
      async (req) =>
        new Promise((_resolve, reject) => {
          req.signal?.addEventListener('abort', () => reject(new TurnCancelledError()));
          setTimeout(() => runner.cancelRun(matrix.id), 10);
        })
    );
    const cancelEvents: ReviewMatrixProgressEvent[] = [];
    await runner.runExtraction({
      matrixId: matrix.id,
      scope: 'row',
      documentId: doc1.id,
      onProgress: (e) => cancelEvents.push(e),
    });
    expect(cancelEvents.some((e) => e.status === 'cancelled')).toBe(true);
  });

  it('promotes dated rows to chronology_facts with risk status and deduplicates repeats', () => {
    const { matter, doc1, doc2 } = seedCommercialMatter();
    const now = new Date().toISOString();
    const matrix = db.insertReviewMatrix({
      id: 'matrix-promo-test',
      matterId: matter.id,
      name: 'Timeline Promotion Test',
      documentIds: [doc1.id, doc2.id],
      columns: [
        { id: 'c-date', label: 'Effective Date', prompt: 'Date', outputType: 'date', orderIndex: 0 },
        { id: 'c-risk', label: 'Risk Flag', prompt: 'Risk', outputType: 'risk_flag', orderIndex: 1 },
      ],
      cells: [
        {
          id: `matrix-promo-test::${doc1.id}::c-date`,
          matrixId: 'matrix-promo-test',
          documentId: doc1.id,
          sourceDocId: doc1.id,
          columnId: 'c-date',
          value: 'March 14, 2026',
          verbatimQuote: 'March 14, 2026',
          pageNumber: 1,
          batesLabel: 'VANCE-0001',
          pageOrBatesPinpoint: 'VANCE-0001 · p. 1',
          confidence: 'high',
          quoteMatchType: 'EXACT',
          status: 'completed',
          updatedAt: now,
        },
        {
          id: `matrix-promo-test::${doc1.id}::c-risk`,
          matrixId: 'matrix-promo-test',
          documentId: doc1.id,
          sourceDocId: doc1.id,
          columnId: 'c-risk',
          value: 'High Risk — uncapped indemnity carve-out',
          verbatimQuote: 'except for indemnification.',
          pageNumber: 1,
          batesLabel: 'VANCE-0001',
          pageOrBatesPinpoint: 'VANCE-0001 · p. 1',
          confidence: 'high',
          quoteMatchType: 'EXACT',
          status: 'completed',
          updatedAt: now,
        },
      ],
      routingPreference: 'auto_economy',
      createdAt: now,
      updatedAt: now,
    });

    const first = db.promoteReviewRowsToChronology({ matrixId: matrix.id });
    expect(first.promotedCount).toBe(1);
    expect(first.skippedUndated).toBe(1);
    expect(first.createdFacts[0].factDate).toBe('2026-03-14');
    expect(first.createdFacts[0].status).toBe('DISPUTED');
    expect(first.createdFacts[0].sourceCitation).toContain('VANCE-0001');

    // Second promotion deduplicates cleanly
    const second = db.promoteReviewRowsToChronology({ matrixId: matrix.id });
    expect(second.promotedCount).toBe(0);
    expect(second.skippedDuplicates).toBe(1);
    expect(db.listChronologyFacts(matter.id).length).toBe(1);
  });

  it('exports valid CSV, XLSX, and landscape DOCX files with formula-injection neutralization and parser round-trip', () => {
    const { matter, doc1 } = seedCommercialMatter();
    const now = new Date().toISOString();
    const matrix: ReviewMatrix = {
      id: 'matrix-export-test',
      matterId: matter.id,
      name: 'Diligence & Impeachment Export',
      description: 'Cross-exhibit summary',
      documentIds: [doc1.id],
      columns: [
        { id: 'c-cap', label: 'Liability Cap', prompt: 'Cap', outputType: 'currency_number', orderIndex: 0 },
        { id: 'c-notes', label: 'Clause Notes', prompt: 'Notes', outputType: 'text', orderIndex: 1 },
        { id: 'c-risk', label: 'Risk Flag', prompt: 'Risk', outputType: 'risk_flag', orderIndex: 2 },
      ],
      cells: [
        {
          id: `matrix-export-test::${doc1.id}::c-cap`,
          matrixId: 'matrix-export-test',
          documentId: doc1.id,
          sourceDocId: doc1.id,
          columnId: 'c-cap',
          value: '$418,732.19',
          verbatimQuote: 'capped at $418,732.19 except for indemnification.',
          pageNumber: 1,
          batesLabel: 'VANCE-0001',
          pageOrBatesPinpoint: 'VANCE-0001 · p. 1',
          confidence: 'high',
          quoteMatchType: 'EXACT',
          status: 'completed',
          updatedAt: now,
        },
        {
          id: `matrix-export-test::${doc1.id}::c-notes`,
          matrixId: 'matrix-export-test',
          documentId: doc1.id,
          sourceDocId: doc1.id,
          columnId: 'c-notes',
          value: '=CMD|\' /C calc\'!A0, "quoted" § 9.2 ¶ 4',
          verbatimQuote: 'Notice | required within 60 days',
          pageNumber: 2,
          batesLabel: 'VANCE-0002',
          pageOrBatesPinpoint: 'VANCE-0002 · p. 2',
          confidence: 'high',
          quoteMatchType: 'EXACT',
          status: 'completed',
          updatedAt: now,
        },
        {
          id: `matrix-export-test::${doc1.id}::c-risk`,
          matrixId: 'matrix-export-test',
          documentId: doc1.id,
          sourceDocId: doc1.id,
          columnId: 'c-risk',
          value: 'High Risk — indemnity carve-out',
          verbatimQuote: 'except for indemnification.',
          pageNumber: 1,
          batesLabel: 'VANCE-0001',
          pageOrBatesPinpoint: 'VANCE-0001 · p. 1',
          confidence: 'high',
          quoteMatchType: 'EXACT',
          status: 'completed',
          updatedAt: now,
        },
      ],
      routingPreference: 'auto_economy',
      createdAt: now,
      updatedAt: now,
    };

    expect(sanitizeSpreadsheetFormula('=1+1')).toBe("'=1+1");
    expect(sanitizeSpreadsheetFormula('-$125.00')).toBe('-$125.00');
    expect(sanitizeSpreadsheetFormula('-cmd')).toBe("'-cmd");

    // 1. CSV
    const csvBuf = exportReviewMatrixCsv(matrix, [doc1], matter);
    const csvText = csvBuf.toString('utf8');
    expect(csvText.startsWith('\uFEFF')).toBe(true);
    expect(csvText).toContain("'=CMD|");
    expect(csvText).toContain('""quoted"" § 9.2 ¶ 4');

    // 2. XLSX round-trip via parseXlsxBuffer
    const xlsxBuf = exportReviewMatrixXlsxBuffer(matrix, [doc1], matter);
    const xlsxEntries = extractZipEntries(xlsxBuf);
    expect(xlsxEntries.has('xl/workbook.xml')).toBe(true);
    expect(xlsxEntries.has('xl/worksheets/sheet1.xml')).toBe(true);
    expect(xlsxEntries.has('xl/worksheets/sheet2.xml')).toBe(true);
    expect(xlsxEntries.get('xl/worksheets/sheet1.xml')?.toString('utf8')).toContain(
      '<v>418732.19</v>'
    );
    expect(xlsxEntries.get('xl/sharedStrings.xml')?.toString('utf8')).toContain(
      '&apos;=CMD|'
    );
    const parsedXlsx = parseXlsxBuffer(xlsxBuf, 'Review_Matrix.xlsx');
    expect(parsedXlsx.content).toContain('Review Matrix');
    expect(parsedXlsx.content).toContain('Source Evidence');
    expect(parsedXlsx.content).toContain('Northstar Vendor MSA');
    expect(parsedXlsx.content).toContain('418732.19');
    expect(parsedXlsx.content).toContain('VANCE-0001 · p. 1');

    // 3. Landscape DOCX round-trip via parseDocxBuffer
    const docxBuf = exportReviewMatrixDocxBuffer(matrix, [doc1], matter);
    const docxEntries = extractZipEntries(docxBuf);
    const docXml = docxEntries.get('word/document.xml')?.toString('utf8') || '';
    expect(docXml).toContain('w:orient="landscape"');
    const parsedDocx = parseDocxBuffer(docxBuf, 'Review_Matrix.docx');
    expect(parsedDocx.content).toContain('Diligence & Impeachment Export');
    expect(parsedDocx.content).toContain('Liability Cap');
    expect(parsedDocx.content).toContain('=CMD\\|');
    expect(parsedDocx.content).toContain('"Notice | required within 60 days"');
  });

  it('isolates the sample Review Matrix strictly to the tutorial sample matter with EXACT quotes', () => {
    const { matter } = seedCommercialMatter();
    expect(db.listReviewMatrices(matter.id)).toEqual([]);

    const sampleMatter = db.loadTutorialSampleCase();
    expect(sampleMatter.id).toBe(TUTORIAL_SAMPLE_MATTER_ID);
    const sampleMatrices = db.listReviewMatrices(TUTORIAL_SAMPLE_MATTER_ID);
    expect(sampleMatrices.length).toBe(1);
    const sampleMatrix = sampleMatrices[0];
    const sampleDocs = db.listDocuments(TUTORIAL_SAMPLE_MATTER_ID);

    // Every populated verbatim quote in the sample matrix verifies as EXACT against the sample exhibits
    for (const cell of sampleMatrix.cells) {
      if (!cell.verbatimQuote) continue;
      const doc = sampleDocs.find((d) => d.id === cell.sourceDocId);
      expect(doc).toBeDefined();
      const fidelity = evaluateQuoteFidelity(
        cell.verbatimQuote,
        [doc!],
        doc!.id,
        cell.pageNumber
      );
      expect(fidelity.matchType).toBe('EXACT');
      expect(fidelity.pageNumber).toBe(cell.pageNumber);
    }

    // Still isolated from user matters
    expect(db.listReviewMatrices(matter.id)).toEqual([]);
  });
});
