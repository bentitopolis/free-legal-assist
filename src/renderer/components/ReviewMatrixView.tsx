import React, { useEffect, useMemo, useState } from 'react';
import {
  AppBootstrapState,
  LLMProviderId,
  Matter,
  MatterDocument,
  ProviderConfig,
  ReviewCellConfidence,
  ReviewColumnOutputType,
  ReviewMatrix,
  ReviewMatrixCell,
  ReviewMatrixColumn,
  ReviewMatrixExportFormat,
  ReviewMatrixProgressEvent,
  ReviewMatrixRoutingPreference,
  ReviewMatrixRunScope,
  ReviewMatrixTemplate,
  ReviewMatrixTemplateCategory,
  ScannedPdfExtractionResult,
} from '../../shared/types';
import { ipcBridge } from '../lib/bridge';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  BookmarkPlus,
  CalendarPlus,
  CheckCircle2,
  ChevronDown,
  Columns,
  Download,
  Edit3,
  FileSearch,
  FileSpreadsheet,
  FileText,
  Filter,
  Loader2,
  Pause,
  Play,
  Plus,
  RefreshCw,
  ScanText,
  Search,
  Square,
  Table2,
  Trash2,
  X,
} from 'lucide-react';

interface ReviewMatrixViewProps {
  matter: Matter;
  documents: MatterDocument[];
  providers: ProviderConfig[];
  matrices: ReviewMatrix[];
  templates: ReviewMatrixTemplate[];
  progressEvent?: ReviewMatrixProgressEvent | null;
  onStateChange: (nextState: AppBootstrapState) => void;
  onOpenCellSource: (cell: ReviewMatrixCell) => void;
  onOpenTimelineTab?: () => void;
  onExtractScannedPdf?: (docId: string) => Promise<ScannedPdfExtractionResult | null>;
}

const OUTPUT_TYPE_LABELS: Record<ReviewColumnOutputType, string> = {
  text: 'Text',
  yes_no: 'Yes / No',
  date: 'Date',
  currency_number: 'Currency / No.',
  risk_flag: 'Risk Flag',
};

const CATEGORY_LABELS: Record<ReviewMatrixTemplateCategory, string> = {
  contract_diligence: 'Contract Diligence',
  deposition_impeachment: 'Impeachment',
  medical_damages: 'Medical & Damages',
  privilege_log: 'Privilege Log',
  custom: 'Firm Template',
};

const getFidelityBadge = (matchType?: ReviewMatrixCell['quoteMatchType']) => {
  switch (matchType) {
    case 'EXACT':
      return {
        dot: 'bg-emerald-400',
        label: 'Exact',
        pill: 'bg-emerald-500/15 border-emerald-500/35 text-emerald-300',
      };
    case 'NEAR_EXACT':
      return {
        dot: 'bg-sky-400',
        label: 'Near-Exact',
        pill: 'bg-sky-500/15 border-sky-500/35 text-sky-300',
      };
    case 'PARAPHRASE':
      return {
        dot: 'bg-amber-400',
        label: 'Paraphrase',
        pill: 'bg-amber-500/15 border-amber-500/35 text-amber-300',
      };
    case 'NOT_FOUND':
      return {
        dot: 'bg-rose-400',
        label: 'Verify Quote',
        pill: 'bg-rose-500/15 border-rose-500/35 text-rose-300',
      };
    default:
      return {
        dot: 'bg-zinc-500',
        label: 'Source',
        pill: 'bg-zinc-500/15 border-white/[0.12] text-zinc-300',
      };
  }
};

const getConfidenceBadge = (confidence: ReviewCellConfidence) => {
  switch (confidence) {
    case 'high':
      return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30';
    case 'medium':
      return 'bg-sky-500/15 text-sky-300 border-sky-500/30';
    case 'low':
      return 'bg-amber-500/15 text-amber-300 border-amber-500/30';
    default:
      return 'bg-zinc-500/15 text-zinc-400 border-white/[0.1]';
  }
};

const isRiskFlagElevated = (val: string): 'high' | 'medium' | 'low' | 'none' => {
  const lower = (val || '').toLowerCase();
  if (/^high\b|\bhigh risk\b/.test(lower)) return 'high';
  if (/^medium\b|\bmedium risk\b/.test(lower)) return 'medium';
  if (/^low\b|\blow risk\b/.test(lower)) return 'low';
  return 'none';
};

export const ReviewMatrixView: React.FC<ReviewMatrixViewProps> = ({
  matter,
  documents,
  providers,
  matrices,
  templates,
  progressEvent = null,
  onStateChange,
  onOpenCellSource,
  onOpenTimelineTab,
  onExtractScannedPdf,
}) => {
  const [selectedMatrixId, setSelectedMatrixId] = useState<string>(
    () => matrices[0]?.id || ''
  );
  const [notice, setNotice] = useState<{
    kind: 'success' | 'error' | 'info';
    text: string;
    showTimelineLink?: boolean;
  } | null>(null);

  const [isExportMenuOpen, setIsExportMenuOpen] = useState(false);
  const [isRunMenuOpen, setIsRunMenuOpen] = useState(false);
  const [isExhibitPickerOpen, setIsExhibitPickerOpen] = useState(false);
  const [exhibitSearch, setExhibitSearch] = useState('');
  const [gridSearch, setGridSearch] = useState('');
  const [rowFilter, setRowFilter] = useState<'all' | 'risk' | 'verify'>('all');
  const [extractingDocId, setExtractingDocId] = useState<string | null>(null);
  const [isRunningRequest, setIsRunningRequest] = useState(false);

  // Create Matrix modal
  const [showNewMatrixModal, setShowNewMatrixModal] = useState(false);
  const [newMatrixName, setNewMatrixName] = useState('');
  const [newMatrixTemplateId, setNewMatrixTemplateId] = useState<string>(
    () => templates[0]?.id || ''
  );
  const [newMatrixDocIds, setNewMatrixDocIds] = useState<string[]>([]);
  const [newMatrixRouting, setNewMatrixRouting] =
    useState<ReviewMatrixRoutingPreference>('auto_economy');

  // Column editor modal
  const [columnEditor, setColumnEditor] = useState<{
    mode: 'add' | 'edit';
    columnId?: string;
    label: string;
    prompt: string;
    outputType: ReviewColumnOutputType;
  } | null>(null);

  // Template modal
  const [showTemplateModal, setShowTemplateModal] = useState(false);
  const [templateName, setTemplateName] = useState('');
  const [templateDesc, setTemplateDesc] = useState('');

  // Cell evidence inspector drawer/modal
  const [inspectedCellKey, setInspectedCellKey] = useState<{
    documentId: string;
    columnId: string;
  } | null>(null);
  const [manualValue, setManualValue] = useState('');
  const [manualQuote, setManualQuote] = useState('');
  const [manualPinpoint, setManualPinpoint] = useState('');
  const [isSavingCell, setIsSavingCell] = useState(false);

  // Keep selectedMatrixId valid when switching matters or deleting matrices
  useEffect(() => {
    if (matrices.length === 0) {
      setSelectedMatrixId('');
      setInspectedCellKey(null);
      return;
    }
    if (!matrices.some((m) => m.id === selectedMatrixId)) {
      setSelectedMatrixId(matrices[0].id);
      setInspectedCellKey(null);
    }
  }, [matrices, selectedMatrixId, matter.id]);

  const activeMatrix =
    matrices.find((m) => m.id === selectedMatrixId) ?? matrices[0] ?? null;

  const isMatrixRunning =
    isRunningRequest ||
    (progressEvent !== null &&
      activeMatrix !== null &&
      progressEvent.matrixId === activeMatrix.id &&
      progressEvent.status === 'running');

  const isMatrixPaused =
    activeMatrix !== null &&
    ((progressEvent?.matrixId === activeMatrix.id &&
      progressEvent.status === 'paused') ||
      activeMatrix.cells.some((c) => c.status === 'paused'));

  const docsById = useMemo(
    () => new Map(documents.map((d) => [d.id, d])),
    [documents]
  );

  const orderedColumns = useMemo(
    () =>
      activeMatrix
        ? [...activeMatrix.columns].sort((a, b) => a.orderIndex - b.orderIndex)
        : [],
    [activeMatrix]
  );

  const cellMap = useMemo(() => {
    const map = new Map<string, ReviewMatrixCell>();
    if (activeMatrix) {
      for (const c of activeMatrix.cells) {
        map.set(`${c.documentId}::${c.columnId}`, c);
      }
    }
    return map;
  }, [activeMatrix]);

  const showTransientNotice = (
    kind: 'success' | 'error' | 'info',
    text: string,
    showTimelineLink = false
  ) => {
    setNotice({ kind, text, showTimelineLink });
    if (kind !== 'error') {
      window.setTimeout(() => {
        setNotice((prev) => (prev?.text === text ? null : prev));
      }, 6000);
    }
  };

  const openNewMatrixDialog = (presetTemplateId?: string) => {
    const tplId = presetTemplateId ?? templates[0]?.id ?? '';
    const tpl = templates.find((t) => t.id === tplId);
    const nonDraftIds = documents
      .filter((d) => d.category !== 'WORK_PRODUCT')
      .map((d) => d.id);
    setNewMatrixTemplateId(tplId);
    setNewMatrixName(tpl ? `${tpl.name} Review` : 'Document Review Matrix');
    setNewMatrixDocIds(
      nonDraftIds.length > 0 ? nonDraftIds : documents.map((d) => d.id)
    );
    setNewMatrixRouting('auto_economy');
    setShowNewMatrixModal(true);
  };

  const handleCreateMatrix = async () => {
    try {
      const res = await ipcBridge.createReviewMatrix({
        matterId: matter.id,
        name: newMatrixName.trim() || 'Document Review Matrix',
        templateId: newMatrixTemplateId || undefined,
        documentIds: newMatrixDocIds,
        routingPreference: newMatrixRouting,
      });
      onStateChange(res.state);
      setSelectedMatrixId(res.matrix.id);
      setShowNewMatrixModal(false);
      showTransientNotice('success', `Created "${res.matrix.name}".`);
    } catch (err) {
      showTransientNotice(
        'error',
        err instanceof Error ? err.message : 'Could not create Review Matrix.'
      );
    }
  };

  const handleDeleteMatrix = async () => {
    if (!activeMatrix) return;
    if (!window.confirm(`Delete "${activeMatrix.name}" and all extracted cells?`)) {
      return;
    }
    try {
      const nextState = await ipcBridge.deleteReviewMatrix(activeMatrix.id);
      onStateChange(nextState);
      showTransientNotice('info', `Deleted "${activeMatrix.name}".`);
    } catch (err) {
      showTransientNotice(
        'error',
        err instanceof Error ? err.message : 'Failed to delete Review Matrix.'
      );
    }
  };

  const handleRunExtraction = async (options?: {
    scope?: ReviewMatrixRunScope;
    documentId?: string;
    columnId?: string;
  }) => {
    if (!activeMatrix || isRunningRequest) return;
    setIsRunMenuOpen(false);
    setIsRunningRequest(true);
    try {
      const res = await ipcBridge.runReviewMatrix({
        matrixId: activeMatrix.id,
        scope: options?.scope ?? 'pending_only',
        documentId: options?.documentId,
        columnId: options?.columnId,
      });
      onStateChange(res.state);
      const completed = res.matrix.cells.filter((c) => c.status === 'completed').length;
      const total = res.matrix.documentIds.length * res.matrix.columns.length;
      showTransientNotice(
        'success',
        `Extraction updated (${completed} / ${total} cells populated).`
      );
    } catch (err) {
      showTransientNotice(
        'error',
        err instanceof Error ? err.message : 'Extraction run failed.'
      );
    } finally {
      setIsRunningRequest(false);
    }
  };

  const handlePauseRun = async () => {
    if (!activeMatrix) return;
    await ipcBridge.pauseReviewMatrix(activeMatrix.id);
    showTransientNotice('info', 'Pausing after the active exhibit completes…');
  };

  const handleCancelRun = async () => {
    if (!activeMatrix) return;
    await ipcBridge.cancelReviewMatrix(activeMatrix.id);
    showTransientNotice('info', 'Extraction stopped. Completed cells are saved.');
  };

  const handleSaveColumn = async () => {
    if (!activeMatrix || !columnEditor || !columnEditor.label.trim()) return;
    let nextCols: ReviewMatrixColumn[];
    if (columnEditor.mode === 'add') {
      nextCols = [
        ...orderedColumns,
        {
          id: `col-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 5)}`,
          label: columnEditor.label.trim(),
          prompt: columnEditor.prompt.trim() || `Extract ${columnEditor.label.trim()}.`,
          outputType: columnEditor.outputType,
          orderIndex: orderedColumns.length,
        },
      ];
    } else {
      nextCols = orderedColumns.map((col, idx) =>
        col.id === columnEditor.columnId
          ? {
              ...col,
              label: columnEditor.label.trim(),
              prompt: columnEditor.prompt.trim(),
              outputType: columnEditor.outputType,
              orderIndex: idx,
            }
          : { ...col, orderIndex: idx }
      );
    }
    const nextState = await ipcBridge.updateReviewMatrix({
      matrixId: activeMatrix.id,
      columns: nextCols,
    });
    onStateChange(nextState);
    setColumnEditor(null);
  };

  const handleMoveColumn = async (colId: string, delta: -1 | 1) => {
    if (!activeMatrix) return;
    const idx = orderedColumns.findIndex((c) => c.id === colId);
    const targetIdx = idx + delta;
    if (idx === -1 || targetIdx < 0 || targetIdx >= orderedColumns.length) return;
    const reordered = [...orderedColumns];
    const [item] = reordered.splice(idx, 1);
    reordered.splice(targetIdx, 0, item);
    const nextState = await ipcBridge.updateReviewMatrix({
      matrixId: activeMatrix.id,
      columns: reordered.map((c, i) => ({ ...c, orderIndex: i })),
    });
    onStateChange(nextState);
  };

  const handleDeleteColumn = async (col: ReviewMatrixColumn) => {
    if (!activeMatrix) return;
    if (orderedColumns.length <= 1) {
      showTransientNotice('info', 'Keep at least one column in the matrix.');
      return;
    }
    if (!window.confirm(`Remove column "${col.label}" and its extracted cells?`)) {
      return;
    }
    const nextCols = orderedColumns
      .filter((c) => c.id !== col.id)
      .map((c, i) => ({ ...c, orderIndex: i }));
    const nextState = await ipcBridge.updateReviewMatrix({
      matrixId: activeMatrix.id,
      columns: nextCols,
    });
    onStateChange(nextState);
  };

  const handleToggleDocumentInMatrix = async (docId: string) => {
    if (!activeMatrix) return;
    const exists = activeMatrix.documentIds.includes(docId);
    const nextDocIds = exists
      ? activeMatrix.documentIds.filter((id) => id !== docId)
      : [...activeMatrix.documentIds, docId];
    const nextState = await ipcBridge.updateReviewMatrix({
      matrixId: activeMatrix.id,
      documentIds: nextDocIds,
    });
    onStateChange(nextState);
  };

  const handleSetAllDocumentsScope = async (mode: 'all' | 'non_drafts') => {
    if (!activeMatrix) return;
    const nextDocIds =
      mode === 'all'
        ? documents.map((d) => d.id)
        : documents.filter((d) => d.category !== 'WORK_PRODUCT').map((d) => d.id);
    const nextState = await ipcBridge.updateReviewMatrix({
      matrixId: activeMatrix.id,
      documentIds: nextDocIds,
    });
    onStateChange(nextState);
  };

  const handleSaveTemplate = async () => {
    if (!activeMatrix || !templateName.trim()) return;
    try {
      const res = await ipcBridge.saveReviewMatrixTemplate({
        name: templateName.trim(),
        category: 'custom',
        description: templateDesc.trim() || activeMatrix.description,
        columns: orderedColumns,
      });
      onStateChange(res.state);
      setTemplateName('');
      setTemplateDesc('');
      showTransientNotice('success', `Saved firm template "${res.template.name}".`);
    } catch (err) {
      showTransientNotice(
        'error',
        err instanceof Error ? err.message : 'Failed to save template.'
      );
    }
  };

  const handleDeleteTemplate = async (templateId: string) => {
    const nextState = await ipcBridge.deleteReviewMatrixTemplate(templateId);
    onStateChange(nextState);
    showTransientNotice('info', 'Removed firm template.');
  };

  const handlePromoteRows = async (documentIds?: string[]) => {
    if (!activeMatrix) return;
    try {
      const res = await ipcBridge.promoteReviewRowsToTimeline({
        matrixId: activeMatrix.id,
        documentIds,
      });
      onStateChange(res.state);
      const { promotedCount, skippedDuplicates, skippedUndated } = res.result;
      if (promotedCount > 0) {
        showTransientNotice(
          'success',
          `Promoted ${promotedCount} row(s) to Timeline${
            skippedDuplicates > 0 ? ` (${skippedDuplicates} already added)` : ''
          }.`,
          true
        );
      } else if (skippedDuplicates > 0) {
        showTransientNotice(
          'info',
          `Selected row(s) are already in the Timeline.`,
          true
        );
      } else if (skippedUndated > 0) {
        showTransientNotice(
          'info',
          'No dated extracted rows found to promote. Run extraction or add a Date column value first.'
        );
      }
    } catch (err) {
      showTransientNotice(
        'error',
        err instanceof Error ? err.message : 'Failed to promote rows to Timeline.'
      );
    }
  };

  const handleExport = async (format: ReviewMatrixExportFormat) => {
    if (!activeMatrix) return;
    setIsExportMenuOpen(false);
    try {
      const res = await ipcBridge.exportReviewMatrix({
        matrixId: activeMatrix.id,
        format,
      });
      if (res.saved && res.filePath) {
        const shortName = res.filePath.split(/[\\/]/).pop() || res.filePath;
        showTransientNotice('success', `Exported ${format.toUpperCase()} to ${shortName}.`);
      }
    } catch (err) {
      showTransientNotice(
        'error',
        err instanceof Error ? err.message : `Failed to export .${format} file.`
      );
    }
  };

  const handleOpenCellInspector = (docId: string, colId: string) => {
    const cell = cellMap.get(`${docId}::${colId}`);
    const doc = docsById.get(docId);
    setInspectedCellKey({ documentId: docId, columnId: colId });
    setManualValue(cell?.value ?? '');
    setManualQuote(cell?.verbatimQuote ?? '');
    setManualPinpoint(cell?.pageOrBatesPinpoint ?? doc?.batesRange ?? '');
  };

  const handleSaveManualCell = async () => {
    if (!activeMatrix || !inspectedCellKey) return;
    setIsSavingCell(true);
    try {
      const nextState = await ipcBridge.updateReviewMatrixCell({
        matrixId: activeMatrix.id,
        documentId: inspectedCellKey.documentId,
        columnId: inspectedCellKey.columnId,
        value: manualValue.trim(),
        verbatimQuote: manualQuote.trim(),
        pageOrBatesPinpoint: manualPinpoint.trim(),
      });
      onStateChange(nextState);
      showTransientNotice('success', 'Saved attorney cell override.');
    } catch (err) {
      showTransientNotice(
        'error',
        err instanceof Error ? err.message : 'Failed to save cell override.'
      );
    } finally {
      setIsSavingCell(false);
    }
  };

  const handleRoutingChange = async (
    routingPreference: ReviewMatrixRoutingPreference,
    overrideProvider?: LLMProviderId | null,
    overrideModel?: string | null
  ) => {
    if (!activeMatrix) return;
    const nextState = await ipcBridge.updateReviewMatrix({
      matrixId: activeMatrix.id,
      routingPreference,
      overrideProvider,
      overrideModel,
    });
    onStateChange(nextState);
  };

  const handleExtractRowText = async (docId: string) => {
    if (!onExtractScannedPdf || extractingDocId) return;
    setExtractingDocId(docId);
    try {
      const res = await onExtractScannedPdf(docId);
      if (res?.success) {
        showTransientNotice(
          'success',
          `Extracted text from ${res.pagesExtracted} page(s). Ready to re-run this exhibit.`
        );
      } else {
        showTransientNotice(
          'error',
          res?.errorMessage || 'Could not extract text from scanned PDF.'
        );
      }
    } finally {
      setExtractingDocId(null);
    }
  };

  const visibleRowDocIds = useMemo(() => {
    if (!activeMatrix) return [];
    const q = gridSearch.trim().toLowerCase();
    return activeMatrix.documentIds.filter((docId) => {
      const doc = docsById.get(docId);
      if (!doc) return false;
      const rowCells = orderedColumns
        .map((col) => cellMap.get(`${docId}::${col.id}`))
        .filter((c): c is ReviewMatrixCell => Boolean(c));

      if (rowFilter === 'risk') {
        const hasRisk = rowCells.some((c) => {
          const col = orderedColumns.find((k) => k.id === c.columnId);
          return (
            col?.outputType === 'risk_flag' &&
            (isRiskFlagElevated(c.value) === 'high' ||
              isRiskFlagElevated(c.value) === 'medium')
          );
        });
        if (!hasRisk) return false;
      } else if (rowFilter === 'verify') {
        const needsVerify = rowCells.some(
          (c) =>
            c.status === 'error' ||
            c.status === 'needs_ocr' ||
            c.confidence === 'low' ||
            c.quoteMatchType === 'NOT_FOUND' ||
            c.quoteMatchType === 'PARAPHRASE'
        );
        if (!needsVerify) return false;
      }

      if (!q) return true;
      if (
        doc.title.toLowerCase().includes(q) ||
        doc.fileName.toLowerCase().includes(q) ||
        (doc.batesRange || '').toLowerCase().includes(q)
      ) {
        return true;
      }
      return rowCells.some(
        (c) =>
          c.value.toLowerCase().includes(q) ||
          c.verbatimQuote.toLowerCase().includes(q) ||
          c.pageOrBatesPinpoint.toLowerCase().includes(q)
      );
    });
  }, [activeMatrix, docsById, orderedColumns, cellMap, gridSearch, rowFilter]);

  const activeProgress =
    activeMatrix && progressEvent?.matrixId === activeMatrix.id
      ? progressEvent
      : null;

  const totalExpectedCells = activeMatrix
    ? activeMatrix.documentIds.length * orderedColumns.length
    : 0;
  const completedCellCount = activeMatrix
    ? activeMatrix.cells.filter((c) => c.status === 'completed').length
    : 0;

  const inspectedDoc = inspectedCellKey
    ? docsById.get(inspectedCellKey.documentId) ?? null
    : null;
  const inspectedCol = inspectedCellKey
    ? orderedColumns.find((c) => c.id === inspectedCellKey.columnId) ?? null
    : null;
  const inspectedCell = inspectedCellKey
    ? cellMap.get(`${inspectedCellKey.documentId}::${inspectedCellKey.columnId}`) ??
      null
    : null;

  const availableModels = useMemo(() => {
    const out: Array<{ providerId: LLMProviderId; modelId: string; label: string }> = [];
    for (const p of providers) {
      if (!p.enabled) continue;
      for (const m of p.availableModels) {
        out.push({
          providerId: p.id,
          modelId: m.id,
          label: `${p.name} · ${m.label}`,
        });
      }
    }
    return out;
  }, [providers]);

  const renderCellBody = (cell: ReviewMatrixCell | undefined, col: ReviewMatrixColumn) => {
    if (!cell || cell.status === 'pending') {
      return <span className="text-[11px] text-zinc-600 italic">Not extracted</span>;
    }
    if (cell.status === 'running') {
      return (
        <span className="inline-flex items-center gap-1.5 text-[11px] text-amber-300">
          <Loader2 className="w-3 h-3 animate-spin shrink-0" />
          <span>Extracting…</span>
        </span>
      );
    }
    if (cell.status === 'paused') {
      return (
        <span className="text-[11px] text-zinc-400 italic">
          {cell.value || 'Paused'}
        </span>
      );
    }
    if (cell.status === 'needs_ocr') {
      return (
        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-500/10 border border-amber-500/25 text-[10.5px] text-amber-300">
          <ScanText className="w-3 h-3 shrink-0" />
          <span>Scanned / No Text</span>
        </span>
      );
    }
    if (cell.status === 'error') {
      return (
        <span
          className="inline-flex items-start gap-1 text-[11px] text-rose-300 line-clamp-2"
          title={cell.errorMessage}
        >
          <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
          <span>{cell.errorMessage || 'Extraction error'}</span>
        </span>
      );
    }

    const val = cell.value || 'Not found';
    if (val === 'Not found') {
      return <span className="text-[11.5px] text-zinc-500 italic">Not found</span>;
    }

    if (col.outputType === 'risk_flag') {
      const level = isRiskFlagElevated(val);
      const badgeClass =
        level === 'high'
          ? 'bg-rose-500/15 border-rose-500/35 text-rose-300'
          : level === 'medium'
          ? 'bg-amber-500/15 border-amber-500/35 text-amber-300'
          : level === 'low'
          ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
          : 'bg-white/[0.05] border-white/[0.1] text-zinc-300';
      const [head, ...rest] = val.split(/\s*[—–-]\s*/);
      return (
        <div className="space-y-1">
          <span
            className={`inline-flex items-center px-1.5 py-0.5 rounded border text-[10px] font-semibold ${badgeClass}`}
          >
            {head}
          </span>
          {rest.length > 0 && (
            <p className="text-[11.5px] text-zinc-300 leading-snug line-clamp-2">
              {rest.join(' — ')}
            </p>
          )}
        </div>
      );
    }

    if (col.outputType === 'yes_no') {
      const lower = val.toLowerCase();
      const pillClass = lower.startsWith('yes')
        ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
        : lower.startsWith('no')
        ? 'bg-zinc-500/15 border-white/[0.12] text-zinc-300'
        : 'bg-amber-500/15 border-amber-500/30 text-amber-300';
      const [head, ...rest] = val.split(/\s*[—–-]\s*/);
      return (
        <div className="space-y-1">
          <span
            className={`inline-flex items-center px-1.5 py-0.5 rounded border text-[10px] font-semibold ${pillClass}`}
          >
            {head}
          </span>
          {rest.length > 0 && (
            <p className="text-[11.5px] text-zinc-300 leading-snug line-clamp-2">
              {rest.join(' — ')}
            </p>
          )}
        </div>
      );
    }

    if (col.outputType === 'date') {
      return (
        <span className="inline-flex px-1.5 py-0.5 rounded bg-white/[0.05] border border-white/[0.08] font-mono text-[11px] text-zinc-200">
          {val}
        </span>
      );
    }

    if (col.outputType === 'currency_number') {
      return (
        <span className="font-mono tabular-nums text-[12px] font-medium text-emerald-200 line-clamp-2">
          {val}
        </span>
      );
    }

    return (
      <p className="text-[11.5px] text-zinc-200 leading-relaxed line-clamp-3">
        {val}
      </p>
    );
  };

  return (
    <div
      id="tour-review-matrix-grid"
      className="flex-1 flex flex-col min-w-0 min-h-0 bg-[#0b0b0e] text-zinc-200"
    >
      {/* Empty state when no matrix exists for the active matter */}
      {!activeMatrix ? (
        <div className="flex-1 overflow-y-auto px-6 py-10">
          <div className="max-w-3xl mx-auto space-y-6">
            <div className="text-center space-y-2">
              <div className="w-11 h-11 rounded-2xl bg-amber-500/10 border border-amber-500/25 text-amber-300 flex items-center justify-center mx-auto">
                <Table2 className="w-5 h-5" />
              </div>
              <h2 className="text-lg font-semibold text-zinc-100">
                Multi-Document Review Matrix
              </h2>
              <p className="text-xs text-zinc-400 max-w-xl mx-auto leading-relaxed">
                Compare contracts, depositions, medical bills, or discovery productions side by side. Every extracted cell links directly to the exact Bates stamp and verbatim quote inside your Exhibits viewer.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {templates.map((tpl) => (
                <button
                  key={tpl.id}
                  type="button"
                  onClick={() => openNewMatrixDialog(tpl.id)}
                  className="text-left p-4 rounded-2xl bg-[#121216] hover:bg-[#17171c] border border-white/[0.08] hover:border-amber-500/35 transition cursor-pointer space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-zinc-100">
                      {tpl.name}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-white/[0.05] text-[10px] text-zinc-400 border border-white/[0.08] shrink-0">
                      {tpl.isBuiltIn ? CATEGORY_LABELS[tpl.category] : 'Firm Template'}
                    </span>
                  </div>
                  <p className="text-[11.5px] text-zinc-400 leading-relaxed line-clamp-2">
                    {tpl.description}
                  </p>
                  <div className="text-[10.5px] text-amber-300/90 font-medium">
                    {tpl.columns.length} columns →
                  </div>
                </button>
              ))}
            </div>

            <div className="flex justify-center pt-1">
              <button
                type="button"
                onClick={() => openNewMatrixDialog('')}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-white/[0.06] hover:bg-white/[0.1] border border-white/[0.1] text-xs text-zinc-200 font-medium cursor-pointer transition"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>Start Blank Review Matrix</span>
              </button>
            </div>
          </div>
        </div>
      ) : (
        <>
          {/* Top Action Toolbar */}
          <div className="px-4 py-2.5 border-b border-white/[0.07] bg-[#0e0e12] flex flex-wrap items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              <select
                value={activeMatrix.id}
                onChange={(e) => {
                  setSelectedMatrixId(e.target.value);
                  setInspectedCellKey(null);
                }}
                aria-label="Select Review Matrix"
                className="px-2.5 py-1.5 rounded-lg bg-[#16161b] border border-white/[0.1] text-xs font-medium text-zinc-100 max-w-[260px] truncate cursor-pointer focus:outline-none focus:border-amber-500/40"
              >
                {matrices.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>

              <button
                type="button"
                onClick={() => openNewMatrixDialog()}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.09] border border-white/[0.08] text-[11.5px] text-zinc-300 cursor-pointer transition"
                title="Create a new Review Matrix"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>New</span>
              </button>

              <button
                type="button"
                onClick={handleDeleteMatrix}
                className="p-1.5 rounded-lg text-zinc-500 hover:text-rose-300 hover:bg-rose-500/10 transition cursor-pointer"
                title="Delete active Review Matrix"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {/* Cost / Quality Routing Selector */}
              <select
                value={
                  activeMatrix.overrideModel && activeMatrix.overrideProvider
                    ? `model::${activeMatrix.overrideProvider}::${activeMatrix.overrideModel}`
                    : activeMatrix.routingPreference
                }
                onChange={(e) => {
                  const v = e.target.value;
                  if (v === 'auto_economy' || v === 'frontier') {
                    void handleRoutingChange(v, null, null);
                  } else if (v.startsWith('model::')) {
                    const [, pId, mId] = v.split('::');
                    void handleRoutingChange('frontier', pId, mId);
                  }
                }}
                aria-label="Extraction Model Routing"
                className="px-2 py-1.5 rounded-lg bg-[#16161b] border border-white/[0.08] text-[11px] text-zinc-300 cursor-pointer max-w-[180px]"
                title="Choose Fast Economy routing (low-cost batch extraction) or a specific Frontier model"
              >
                <option value="auto_economy">Fast Economy (Auto)</option>
                <option value="frontier">Frontier Reasoning</option>
                {availableModels.map((m) => (
                  <option
                    key={`${m.providerId}-${m.modelId}`}
                    value={`model::${m.providerId}::${m.modelId}`}
                  >
                    {m.label}
                  </option>
                ))}
              </select>

              {/* Run / Pause / Resume / Stop */}
              {isMatrixRunning ? (
                <div className="inline-flex items-center gap-1">
                  <button
                    type="button"
                    onClick={handlePauseRun}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/35 text-[11.5px] font-medium text-amber-200 cursor-pointer"
                  >
                    <Pause className="w-3.5 h-3.5" />
                    <span>Pause</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleCancelRun}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-[11.5px] font-medium text-rose-200 cursor-pointer"
                  >
                    <Square className="w-3 h-3 fill-current" />
                    <span>Stop</span>
                  </button>
                </div>
              ) : (
                <div className="relative inline-flex items-center">
                  <button
                    type="button"
                    onClick={() => void handleRunExtraction({ scope: 'pending_only' })}
                    disabled={activeMatrix.documentIds.length === 0 || orderedColumns.length === 0}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-l-lg bg-zinc-100 hover:bg-white disabled:opacity-50 text-zinc-950 text-[11.5px] font-semibold cursor-pointer transition"
                  >
                    <Play className="w-3 h-3 fill-current" />
                    <span>{isMatrixPaused ? 'Resume' : 'Run Extraction'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setIsRunMenuOpen((v) => !v)}
                    disabled={activeMatrix.documentIds.length === 0 || orderedColumns.length === 0}
                    className="px-1.5 py-1.5 rounded-r-lg bg-zinc-200 hover:bg-white disabled:opacity-50 text-zinc-950 border-l border-zinc-400/40 cursor-pointer"
                    aria-label="More extraction run options"
                  >
                    <ChevronDown className="w-3.5 h-3.5" />
                  </button>
                  {isRunMenuOpen && (
                    <div className="absolute right-0 top-9 z-40 w-44 rounded-xl bg-[#16161c] border border-white/[0.12] shadow-xl py-1">
                      <button
                        type="button"
                        onClick={() => void handleRunExtraction({ scope: 'pending_only' })}
                        className="w-full text-left px-3 py-1.5 text-xs text-zinc-200 hover:bg-white/[0.06] cursor-pointer"
                      >
                        Run Missing / Paused
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleRunExtraction({ scope: 'all' })}
                        className="w-full text-left px-3 py-1.5 text-xs text-amber-200 hover:bg-white/[0.06] cursor-pointer"
                      >
                        Re-run All Cells
                      </button>
                    </div>
                  )}
                </div>
              )}

              <button
                type="button"
                onClick={() =>
                  setColumnEditor({
                    mode: 'add',
                    label: '',
                    prompt: '',
                    outputType: 'text',
                  })
                }
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.09] border border-white/[0.08] text-[11.5px] text-zinc-200 cursor-pointer transition"
              >
                <Columns className="w-3.5 h-3.5" />
                <span>Add Column</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setTemplateName(`${activeMatrix.name} Template`);
                  setTemplateDesc(activeMatrix.description || '');
                  setShowTemplateModal(true);
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.09] border border-white/[0.08] text-[11.5px] text-zinc-300 cursor-pointer transition"
                title="Save column set as a reusable Firm Template"
              >
                <BookmarkPlus className="w-3.5 h-3.5" />
                <span className="hidden xl:inline">Templates</span>
              </button>

              <button
                type="button"
                onClick={() => void handlePromoteRows()}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.09] border border-white/[0.08] text-[11.5px] text-zinc-200 cursor-pointer transition"
                title="Sync dated extracted rows into the Matter Chronology Timeline"
              >
                <CalendarPlus className="w-3.5 h-3.5 text-amber-300" />
                <span>Promote to Timeline</span>
              </button>

              <div className="relative">
                <button
                  type="button"
                  onClick={() => setIsExportMenuOpen((v) => !v)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.09] border border-white/[0.08] text-[11.5px] text-zinc-200 cursor-pointer transition"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export</span>
                  <ChevronDown className="w-3 h-3 opacity-70" />
                </button>
                {isExportMenuOpen && (
                  <div className="absolute right-0 top-9 z-40 w-48 rounded-xl bg-[#16161c] border border-white/[0.12] shadow-xl py-1">
                    <button
                      type="button"
                      onClick={() => void handleExport('xlsx')}
                      className="w-full flex items-center gap-2 px-3 py-1.5 text-xs text-zinc-200 hover:bg-white/[0.06] cursor-pointer"
                    >
                      <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-400" />
                      <span>Excel Workbook (.xlsx)</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleExport('csv')}
                      className="w-full flex items-center gap-2 px-3 py-1.5 text-xs text-zinc-200 hover:bg-white/[0.06] cursor-pointer"
                    >
                      <Table2 className="w-3.5 h-3.5 text-sky-400" />
                      <span>CSV Spreadsheet (.csv)</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleExport('docx')}
                      className="w-full flex items-center gap-2 px-3 py-1.5 text-xs text-zinc-200 hover:bg-white/[0.06] cursor-pointer"
                    >
                      <FileText className="w-3.5 h-3.5 text-amber-400" />
                      <span>Word Summary (.docx)</span>
                    </button>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Exhibit Scope, Search, Filter & Progress Strip */}
          <div className="px-4 py-2 border-b border-white/[0.06] bg-[#0c0c10] flex flex-wrap items-center justify-between gap-2 shrink-0 text-[11px]">
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <button
                  type="button"
                  onClick={() => setIsExhibitPickerOpen((v) => !v)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-zinc-300 cursor-pointer"
                >
                  <Filter className="w-3 h-3 text-zinc-400" />
                  <span>
                    Exhibits ({activeMatrix.documentIds.length} of {documents.length})
                  </span>
                </button>
                {isExhibitPickerOpen && (
                  <div className="absolute left-0 top-8 z-40 w-80 rounded-xl bg-[#16161c] border border-white/[0.12] shadow-2xl p-3 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-medium text-zinc-200">
                        Select Matter Exhibits as Rows
                      </span>
                      <button
                        type="button"
                        onClick={() => setIsExhibitPickerOpen(false)}
                        className="text-zinc-500 hover:text-zinc-200 cursor-pointer"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    <input
                      type="text"
                      value={exhibitSearch}
                      onChange={(e) => setExhibitSearch(e.target.value)}
                      placeholder="Filter exhibits..."
                      className="w-full px-2.5 py-1 rounded-lg bg-[#0b0b0e] border border-white/[0.08] text-xs text-zinc-200"
                    />
                    <div className="flex items-center gap-2 text-[10.5px]">
                      <button
                        type="button"
                        onClick={() => void handleSetAllDocumentsScope('non_drafts')}
                        className="text-amber-300 hover:text-amber-200 cursor-pointer"
                      >
                        Select Exhibits Only
                      </button>
                      <span className="text-zinc-600">•</span>
                      <button
                        type="button"
                        onClick={() => void handleSetAllDocumentsScope('all')}
                        className="text-zinc-300 hover:text-white cursor-pointer"
                      >
                        Select All
                      </button>
                    </div>
                    <div className="max-h-56 overflow-y-auto space-y-1">
                      {documents
                        .filter((d) => {
                          const q = exhibitSearch.trim().toLowerCase();
                          if (!q) return true;
                          return (
                            d.title.toLowerCase().includes(q) ||
                            d.fileName.toLowerCase().includes(q) ||
                            (d.batesRange || '').toLowerCase().includes(q)
                          );
                        })
                        .map((doc) => {
                          const checked = activeMatrix.documentIds.includes(doc.id);
                          return (
                            <label
                              key={doc.id}
                              className="flex items-start gap-2 p-1.5 rounded-lg hover:bg-white/[0.05] cursor-pointer"
                            >
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() => void handleToggleDocumentInMatrix(doc.id)}
                                className="mt-0.5 accent-amber-400"
                              />
                              <div className="min-w-0">
                                <div className="text-[11.5px] text-zinc-200 truncate">
                                  {doc.title}
                                </div>
                                <div className="text-[10px] font-mono text-zinc-500">
                                  {doc.batesRange} · {doc.category}
                                </div>
                              </div>
                            </label>
                          );
                        })}
                    </div>
                  </div>
                )}
              </div>

              <div className="relative">
                <Search className="w-3 h-3 text-zinc-500 absolute left-2 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={gridSearch}
                  onChange={(e) => setGridSearch(e.target.value)}
                  placeholder="Search extracted values..."
                  className="pl-6 pr-2 py-1 rounded-lg bg-[#141418] border border-white/[0.08] text-[11px] text-zinc-200 w-44 focus:outline-none focus:border-amber-500/35"
                />
              </div>

              <div className="inline-flex items-center rounded-lg bg-white/[0.03] border border-white/[0.07] p-0.5">
                {(['all', 'risk', 'verify'] as const).map((f) => (
                  <button
                    key={f}
                    type="button"
                    onClick={() => setRowFilter(f)}
                    className={`px-2 py-0.5 rounded-md text-[10.5px] transition cursor-pointer ${
                      rowFilter === f
                        ? 'bg-white/[0.1] text-zinc-100 font-medium'
                        : 'text-zinc-500 hover:text-zinc-300'
                    }`}
                  >
                    {f === 'all' ? 'All Rows' : f === 'risk' ? 'Risk Flags' : 'Needs Review'}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex items-center gap-2 text-zinc-400">
              {isMatrixRunning && activeProgress ? (
                <div className="flex items-center gap-2">
                  <Loader2 className="w-3 h-3 animate-spin text-amber-400" />
                  <span className="text-amber-200 font-medium">
                    {activeProgress.completedCells}/{activeProgress.totalCells} cells ·{' '}
                    {activeProgress.completedRows}/{activeProgress.totalRows} exhibits
                  </span>
                </div>
              ) : (
                <span className="font-mono text-[10.5px] text-zinc-500">
                  {completedCellCount}/{totalExpectedCells} populated
                </span>
              )}
            </div>
          </div>

          {/* Inline Progress Bar */}
          {isMatrixRunning && activeProgress && activeProgress.totalCells > 0 && (
            <div className="h-1 bg-white/[0.04] shrink-0">
              <div
                className="h-full bg-amber-400 transition-all duration-300"
                style={{
                  width: `${Math.min(
                    100,
                    Math.round((activeProgress.completedCells / activeProgress.totalCells) * 100)
                  )}%`,
                }}
              />
            </div>
          )}

          {/* Transient Notice Banner */}
          {notice && (
            <div
              className={`px-4 py-1.5 border-b text-xs flex items-center justify-between gap-2 shrink-0 ${
                notice.kind === 'error'
                  ? 'bg-rose-500/10 border-rose-500/25 text-rose-200'
                  : notice.kind === 'success'
                  ? 'bg-emerald-500/10 border-emerald-500/25 text-emerald-200'
                  : 'bg-sky-500/10 border-sky-500/25 text-sky-200'
              }`}
            >
              <div className="flex items-center gap-2">
                {notice.kind === 'error' ? (
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                ) : (
                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                )}
                <span>{notice.text}</span>
                {notice.showTimelineLink && onOpenTimelineTab && (
                  <button
                    type="button"
                    onClick={onOpenTimelineTab}
                    className="underline font-medium hover:text-white cursor-pointer"
                  >
                    View Timeline →
                  </button>
                )}
              </div>
              <button
                type="button"
                onClick={() => setNotice(null)}
                className="opacity-70 hover:opacity-100 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Main Scrollable Matrix Grid */}
          <div className="flex-1 overflow-auto">
            {visibleRowDocIds.length === 0 ? (
              <div className="p-10 text-center text-xs text-zinc-500 space-y-2">
                <p>No exhibits match the current filter.</p>
                {activeMatrix.documentIds.length === 0 && (
                  <button
                    type="button"
                    onClick={() => setIsExhibitPickerOpen(true)}
                    className="px-3 py-1.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.1] text-zinc-200 cursor-pointer"
                  >
                    Select Exhibits
                  </button>
                )}
              </div>
            ) : (
              <table className="w-full border-collapse text-left min-w-[780px]">
                <thead className="sticky top-0 z-20 bg-[#111116]">
                  <tr className="border-b border-white/[0.08]">
                    <th className="sticky left-0 z-30 bg-[#111116] px-3 py-2.5 w-64 min-w-[240px] max-w-[280px] border-r border-white/[0.07] text-[10.5px] font-semibold uppercase tracking-wider text-zinc-400">
                      Exhibit
                    </th>
                    {orderedColumns.map((col, colIdx) => (
                      <th
                        key={col.id}
                        className="px-3 py-2 min-w-[220px] max-w-[300px] border-r border-white/[0.06] align-top group/col"
                      >
                        <div className="flex items-start justify-between gap-1.5">
                          <div className="min-w-0">
                            <div className="text-[11.5px] font-semibold text-zinc-100 truncate">
                              {col.label}
                            </div>
                            <span className="inline-flex mt-0.5 px-1.5 py-0 rounded bg-white/[0.05] border border-white/[0.07] text-[9.5px] font-mono text-zinc-400">
                              {OUTPUT_TYPE_LABELS[col.outputType]}
                            </span>
                          </div>
                          <div className="flex items-center gap-0.5 opacity-60 group-hover/col:opacity-100 transition shrink-0">
                            <button
                              type="button"
                              disabled={colIdx === 0}
                              onClick={() => void handleMoveColumn(col.id, -1)}
                              className="p-0.5 rounded hover:bg-white/[0.08] disabled:opacity-25 cursor-pointer"
                              title="Move column left"
                            >
                              <ArrowLeft className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              disabled={colIdx === orderedColumns.length - 1}
                              onClick={() => void handleMoveColumn(col.id, 1)}
                              className="p-0.5 rounded hover:bg-white/[0.08] disabled:opacity-25 cursor-pointer"
                              title="Move column right"
                            >
                              <ArrowRight className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                setColumnEditor({
                                  mode: 'edit',
                                  columnId: col.id,
                                  label: col.label,
                                  prompt: col.prompt,
                                  outputType: col.outputType,
                                })
                              }
                              className="p-0.5 rounded hover:bg-white/[0.08] cursor-pointer"
                              title="Edit column prompt & type"
                            >
                              <Edit3 className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              disabled={isMatrixRunning}
                              onClick={() =>
                                void handleRunExtraction({
                                  scope: 'column',
                                  columnId: col.id,
                                })
                              }
                              className="p-0.5 rounded hover:bg-white/[0.08] text-amber-300 disabled:opacity-30 cursor-pointer"
                              title="Re-run this column across all exhibits"
                            >
                              <RefreshCw className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => void handleDeleteColumn(col)}
                              className="p-0.5 rounded hover:bg-rose-500/15 text-zinc-400 hover:text-rose-300 cursor-pointer"
                              title="Remove column"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06]">
                  {visibleRowDocIds.map((docId) => {
                    const doc = docsById.get(docId);
                    if (!doc) return null;
                    const rowCells = orderedColumns.map((col) =>
                      cellMap.get(`${docId}::${col.id}`)
                    );
                    const isRowRunning =
                      activeProgress?.activeDocIds?.includes(docId) ||
                      rowCells.some((c) => c?.status === 'running');
                    const isRowPromoted = rowCells.some((c) => Boolean(c?.promotedFactId));
                    const isScanned = doc.extractionStatus === 'scanned_no_text';

                    return (
                      <tr
                        key={docId}
                        className="hover:bg-white/[0.015] align-top group/row"
                      >
                        <td className="sticky left-0 z-10 bg-[#0d0d11] group-hover/row:bg-[#121217] px-3 py-2.5 border-r border-white/[0.07] align-top">
                          <div className="space-y-1.5">
                            <div className="flex items-start justify-between gap-1.5">
                              <div className="text-[12px] font-medium text-zinc-100 leading-snug line-clamp-2">
                                {doc.title}
                              </div>
                              {isRowRunning && (
                                <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-400 shrink-0 mt-0.5" />
                              )}
                            </div>
                            <div className="flex flex-wrap items-center gap-1">
                              <span className="px-1.5 py-0.2 rounded bg-white/[0.05] font-mono text-[9.5px] text-zinc-400">
                                {doc.batesRange || 'No Bates'}
                              </span>
                              {isRowPromoted && (
                                <span className="px-1.5 py-0.2 rounded bg-emerald-500/15 border border-emerald-500/30 text-[9.5px] text-emerald-300 font-medium">
                                  In Timeline
                                </span>
                              )}
                            </div>
                            <div className="flex flex-wrap items-center gap-1 pt-0.5">
                              {isScanned && onExtractScannedPdf ? (
                                <button
                                  type="button"
                                  disabled={extractingDocId === doc.id}
                                  onClick={() => void handleExtractRowText(doc.id)}
                                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/30 text-[10px] text-amber-200 cursor-pointer"
                                >
                                  <ScanText className="w-2.5 h-2.5" />
                                  <span>
                                    {extractingDocId === doc.id
                                      ? 'Extracting…'
                                      : 'Extract Text'}
                                  </span>
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  disabled={isMatrixRunning}
                                  onClick={() =>
                                    void handleRunExtraction({
                                      scope: 'row',
                                      documentId: doc.id,
                                    })
                                  }
                                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-white/[0.04] hover:bg-white/[0.09] text-[10px] text-zinc-400 hover:text-zinc-200 disabled:opacity-40 cursor-pointer"
                                  title="Re-run extraction for this exhibit"
                                >
                                  <RefreshCw className="w-2.5 h-2.5" />
                                  <span>Re-run</span>
                                </button>
                              )}
                              <button
                                type="button"
                                onClick={() => void handlePromoteRows([doc.id])}
                                className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-white/[0.04] hover:bg-white/[0.09] text-[10px] text-zinc-400 hover:text-amber-200 cursor-pointer"
                                title="Promote this exhibit row to the Matter Timeline"
                              >
                                <CalendarPlus className="w-2.5 h-2.5" />
                                <span>Timeline</span>
                              </button>
                            </div>
                          </div>
                        </td>

                        {orderedColumns.map((col) => {
                          const cell = cellMap.get(`${docId}::${col.id}`);
                          const fidelity = getFidelityBadge(cell?.quoteMatchType);
                          const isSelected =
                            inspectedCellKey?.documentId === docId &&
                            inspectedCellKey?.columnId === col.id;
                          return (
                            <td
                              key={`${docId}::${col.id}`}
                              onClick={() => handleOpenCellInspector(docId, col.id)}
                              className={`px-3 py-2.5 border-r border-white/[0.06] align-top cursor-pointer transition ${
                                isSelected
                                  ? 'bg-amber-500/[0.06] ring-1 ring-inset ring-amber-500/40'
                                  : 'hover:bg-white/[0.025]'
                              }`}
                            >
                              <div className="space-y-2">
                                {renderCellBody(cell, col)}

                                {cell &&
                                  cell.status === 'completed' &&
                                  cell.pageOrBatesPinpoint &&
                                  cell.value !== 'Not found' && (
                                    <div className="flex flex-wrap items-center gap-1">
                                      <button
                                        type="button"
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          onOpenCellSource(cell);
                                        }}
                                        title={
                                          cell.verbatimQuote
                                            ? `Highlight verbatim quote (${fidelity.label}): "${cell.verbatimQuote.slice(0, 120)}"`
                                            : `Open ${cell.pageOrBatesPinpoint}`
                                        }
                                        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-500/10 hover:bg-amber-500/20 border border-amber-500/30 hover:border-amber-400/50 text-amber-200 font-mono text-[10px] cursor-pointer transition"
                                      >
                                        <span
                                          className={`w-1.5 h-1.5 rounded-full shrink-0 ${fidelity.dot}`}
                                        />
                                        <FileSearch className="w-2.5 h-2.5 text-amber-400 shrink-0" />
                                        <span className="truncate max-w-[165px]">
                                          {cell.pageOrBatesPinpoint}
                                        </span>
                                      </button>
                                      {cell.isManualOverride && (
                                        <span className="px-1 py-0.2 rounded bg-sky-500/15 text-sky-300 text-[9px] font-medium">
                                          Edited
                                        </span>
                                      )}
                                    </div>
                                  )}
                              </div>
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        </>
      )}

      {/* Cell Evidence Inspector Modal */}
      {inspectedCellKey && inspectedDoc && inspectedCol && (
        <div className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-xl rounded-2xl bg-[#131318] border border-white/[0.12] shadow-2xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-white/[0.08] flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-[11px] font-mono text-zinc-400 truncate">
                  {inspectedDoc.title}
                </div>
                <div className="text-sm font-semibold text-zinc-100 truncate">
                  {inspectedCol.label}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setInspectedCellKey(null)}
                className="p-1 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.06] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-5 space-y-4 max-h-[72vh] overflow-y-auto">
              <div className="flex flex-wrap items-center gap-2 text-[10.5px]">
                <span className="px-2 py-0.5 rounded bg-white/[0.05] border border-white/[0.08] text-zinc-300 font-mono">
                  {OUTPUT_TYPE_LABELS[inspectedCol.outputType]}
                </span>
                {inspectedCell && (
                  <>
                    <span
                      className={`px-2 py-0.5 rounded border font-medium capitalize ${getConfidenceBadge(
                        inspectedCell.confidence
                      )}`}
                    >
                      {inspectedCell.confidence.replace('_', ' ')} confidence
                    </span>
                    {inspectedCell.quoteMatchType && (
                      <span
                        className={`px-2 py-0.5 rounded border font-medium ${
                          getFidelityBadge(inspectedCell.quoteMatchType).pill
                        }`}
                      >
                        Quote: {getFidelityBadge(inspectedCell.quoteMatchType).label}
                      </span>
                    )}
                    {inspectedCell.modelUsed && (
                      <span className="text-zinc-500 font-mono">
                        {inspectedCell.modelUsed}
                      </span>
                    )}
                  </>
                )}
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-medium text-zinc-400">
                  Extracted Value (editable override)
                </label>
                <textarea
                  rows={3}
                  value={manualValue}
                  onChange={(e) => setManualValue(e.target.value)}
                  className="w-full p-2.5 rounded-xl bg-[#0b0b0e] border border-white/[0.1] text-xs text-zinc-100 focus:outline-none focus:border-amber-500/40"
                />
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-medium text-zinc-400">
                  Verbatim Supporting Quote
                </label>
                <textarea
                  rows={3}
                  value={manualQuote}
                  onChange={(e) => setManualQuote(e.target.value)}
                  className="w-full p-2.5 rounded-xl bg-[#0b0b0e] border border-white/[0.1] text-xs text-amber-100/90 font-serif leading-relaxed focus:outline-none focus:border-amber-500/40"
                />
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-medium text-zinc-400">
                  Bates / Page Pinpoint
                </label>
                <input
                  type="text"
                  value={manualPinpoint}
                  onChange={(e) => setManualPinpoint(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#0b0b0e] border border-white/[0.1] text-xs font-mono text-zinc-200 focus:outline-none focus:border-amber-500/40"
                />
              </div>

              <div className="text-[10.5px] text-zinc-500 leading-relaxed bg-white/[0.02] border border-white/[0.06] rounded-lg p-2.5">
                <span className="font-medium text-zinc-400">Extraction guidance:</span>{' '}
                {inspectedCol.prompt}
              </div>
            </div>

            <div className="px-5 py-3 border-t border-white/[0.08] bg-[#0e0e12] flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                {inspectedCell && (
                  <button
                    type="button"
                    onClick={() => {
                      onOpenCellSource({
                        ...inspectedCell,
                        verbatimQuote: manualQuote || inspectedCell.verbatimQuote,
                        pageOrBatesPinpoint:
                          manualPinpoint || inspectedCell.pageOrBatesPinpoint,
                      });
                    }}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/35 text-xs font-medium text-amber-200 cursor-pointer"
                  >
                    <FileSearch className="w-3.5 h-3.5" />
                    <span>Open in Exhibit Viewer</span>
                  </button>
                )}
                <button
                  type="button"
                  disabled={isMatrixRunning}
                  onClick={async () => {
                    const { documentId, columnId } = inspectedCellKey;
                    setInspectedCellKey(null);
                    await handleRunExtraction({
                      scope: 'cell',
                      documentId,
                      columnId,
                    });
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.09] border border-white/[0.08] text-xs text-zinc-300 cursor-pointer disabled:opacity-40"
                >
                  <RefreshCw className="w-3 h-3" />
                  <span>Re-run Cell</span>
                </button>
              </div>
              <button
                type="button"
                disabled={isSavingCell}
                onClick={() => void handleSaveManualCell()}
                className="px-3.5 py-1.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs cursor-pointer disabled:opacity-50"
              >
                {isSavingCell ? 'Saving…' : 'Save Override'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* New Matrix Modal */}
      {showNewMatrixModal && (
        <div className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-lg rounded-2xl bg-[#131318] border border-white/[0.12] shadow-2xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-white/[0.08] flex items-center justify-between">
              <h3 className="text-sm font-semibold text-zinc-100">
                Create Review Matrix
              </h3>
              <button
                type="button"
                onClick={() => setShowNewMatrixModal(false)}
                className="text-zinc-400 hover:text-zinc-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-5 space-y-4 max-h-[70vh] overflow-y-auto">
              <div className="space-y-1">
                <label className="text-[11px] font-medium text-zinc-400">
                  Matrix Title
                </label>
                <input
                  type="text"
                  value={newMatrixName}
                  onChange={(e) => setNewMatrixName(e.target.value)}
                  placeholder="e.g., Lease & Vendor Agreement Review"
                  className="w-full px-3 py-2 rounded-lg bg-[#0b0b0e] border border-white/[0.1] text-xs text-zinc-100"
                />
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-medium text-zinc-400">
                  Starter / Firm Template
                </label>
                <select
                  value={newMatrixTemplateId}
                  onChange={(e) => {
                    const id = e.target.value;
                    setNewMatrixTemplateId(id);
                    const tpl = templates.find((t) => t.id === id);
                    if (tpl) setNewMatrixName(`${tpl.name} Review`);
                  }}
                  className="w-full px-3 py-2 rounded-lg bg-[#0b0b0e] border border-white/[0.1] text-xs text-zinc-100"
                >
                  <option value="">Blank Matrix (1 custom column)</option>
                  {templates.map((tpl) => (
                    <option key={tpl.id} value={tpl.id}>
                      {tpl.name} ({tpl.isBuiltIn ? 'Built-in' : 'Firm Template'} ·{' '}
                      {tpl.columns.length} cols)
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-medium text-zinc-400">
                  Extraction Model Tier
                </label>
                <select
                  value={newMatrixRouting}
                  onChange={(e) =>
                    setNewMatrixRouting(
                      e.target.value as ReviewMatrixRoutingPreference
                    )
                  }
                  className="w-full px-3 py-2 rounded-lg bg-[#0b0b0e] border border-white/[0.1] text-xs text-zinc-100"
                >
                  <option value="auto_economy">
                    Fast Economy (Lower cost for structured extraction)
                  </option>
                  <option value="frontier">
                    Frontier Reasoning (Highest analytical depth)
                  </option>
                </select>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="text-[11px] font-medium text-zinc-400">
                    Target Exhibits ({newMatrixDocIds.length} selected)
                  </label>
                  <div className="flex items-center gap-2 text-[10.5px]">
                    <button
                      type="button"
                      onClick={() =>
                        setNewMatrixDocIds(
                          documents
                            .filter((d) => d.category !== 'WORK_PRODUCT')
                            .map((d) => d.id)
                        )
                      }
                      className="text-amber-300 cursor-pointer"
                    >
                      Exhibits
                    </button>
                    <button
                      type="button"
                      onClick={() => setNewMatrixDocIds(documents.map((d) => d.id))}
                      className="text-zinc-300 cursor-pointer"
                    >
                      All
                    </button>
                  </div>
                </div>
                <div className="max-h-40 overflow-y-auto rounded-xl border border-white/[0.08] bg-[#0b0b0e] divide-y divide-white/[0.05]">
                  {documents.map((doc) => {
                    const checked = newMatrixDocIds.includes(doc.id);
                    return (
                      <label
                        key={doc.id}
                        className="flex items-start gap-2 p-2 hover:bg-white/[0.03] cursor-pointer"
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() =>
                            setNewMatrixDocIds((prev) =>
                              prev.includes(doc.id)
                                ? prev.filter((id) => id !== doc.id)
                                : [...prev, doc.id]
                            )
                          }
                          className="mt-0.5 accent-amber-400"
                        />
                        <div className="min-w-0">
                          <div className="text-xs text-zinc-200 truncate">
                            {doc.title}
                          </div>
                          <div className="text-[10px] font-mono text-zinc-500">
                            {doc.batesRange} · {doc.category}
                          </div>
                        </div>
                      </label>
                    );
                  })}
                </div>
              </div>
            </div>
            <div className="px-5 py-3 border-t border-white/[0.08] bg-[#0e0e12] flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowNewMatrixModal(false)}
                className="px-3 py-1.5 text-xs text-zinc-400 hover:text-zinc-100 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void handleCreateMatrix()}
                className="px-3.5 py-1.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs cursor-pointer"
              >
                Create Matrix
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Add / Edit Column Modal */}
      {columnEditor && (
        <div className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-md rounded-2xl bg-[#131318] border border-white/[0.12] shadow-2xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-white/[0.08] flex items-center justify-between">
              <h3 className="text-sm font-semibold text-zinc-100">
                {columnEditor.mode === 'add' ? 'Add Extraction Column' : 'Edit Column'}
              </h3>
              <button
                type="button"
                onClick={() => setColumnEditor(null)}
                className="text-zinc-400 hover:text-zinc-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-5 space-y-3">
              <div className="space-y-1">
                <label className="text-[11px] font-medium text-zinc-400">
                  Column Label
                </label>
                <input
                  type="text"
                  value={columnEditor.label}
                  onChange={(e) =>
                    setColumnEditor({ ...columnEditor, label: e.target.value })
                  }
                  placeholder="e.g., Change of Control Clause"
                  className="w-full px-3 py-2 rounded-lg bg-[#0b0b0e] border border-white/[0.1] text-xs text-zinc-100"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] font-medium text-zinc-400">
                  Output Format
                </label>
                <select
                  value={columnEditor.outputType}
                  onChange={(e) =>
                    setColumnEditor({
                      ...columnEditor,
                      outputType: e.target.value as ReviewColumnOutputType,
                    })
                  }
                  className="w-full px-3 py-2 rounded-lg bg-[#0b0b0e] border border-white/[0.1] text-xs text-zinc-100"
                >
                  {(Object.keys(OUTPUT_TYPE_LABELS) as ReviewColumnOutputType[]).map(
                    (type) => (
                      <option key={type} value={type}>
                        {OUTPUT_TYPE_LABELS[type]}
                      </option>
                    )
                  )}
                </select>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] font-medium text-zinc-400">
                  Extraction Prompt
                </label>
                <textarea
                  rows={4}
                  value={columnEditor.prompt}
                  onChange={(e) =>
                    setColumnEditor({ ...columnEditor, prompt: e.target.value })
                  }
                  placeholder="Describe exactly what to extract from each exhibit..."
                  className="w-full p-2.5 rounded-lg bg-[#0b0b0e] border border-white/[0.1] text-xs text-zinc-100"
                />
              </div>
            </div>
            <div className="px-5 py-3 border-t border-white/[0.08] bg-[#0e0e12] flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setColumnEditor(null)}
                className="px-3 py-1.5 text-xs text-zinc-400 hover:text-zinc-100 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={!columnEditor.label.trim()}
                onClick={() => void handleSaveColumn()}
                className="px-3.5 py-1.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs cursor-pointer disabled:opacity-50"
              >
                {columnEditor.mode === 'add' ? 'Add Column' : 'Save Column'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Firm Templates Modal */}
      {showTemplateModal && activeMatrix && (
        <div className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-lg rounded-2xl bg-[#131318] border border-white/[0.12] shadow-2xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-white/[0.08] flex items-center justify-between">
              <h3 className="text-sm font-semibold text-zinc-100">
                Save & Manage Firm Templates
              </h3>
              <button
                type="button"
                onClick={() => setShowTemplateModal(false)}
                className="text-zinc-400 hover:text-zinc-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-5 space-y-4 max-h-[70vh] overflow-y-auto">
              <div className="p-3.5 rounded-xl bg-[#0e0e13] border border-white/[0.08] space-y-2.5">
                <div className="text-xs font-medium text-zinc-200">
                  Save Current {orderedColumns.length} Columns as Reusable Template
                </div>
                <input
                  type="text"
                  value={templateName}
                  onChange={(e) => setTemplateName(e.target.value)}
                  placeholder="Template name..."
                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#0b0b0e] border border-white/[0.1] text-xs text-zinc-100"
                />
                <input
                  type="text"
                  value={templateDesc}
                  onChange={(e) => setTemplateDesc(e.target.value)}
                  placeholder="Short description..."
                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#0b0b0e] border border-white/[0.1] text-xs text-zinc-200"
                />
                <div className="flex justify-end">
                  <button
                    type="button"
                    disabled={!templateName.trim()}
                    onClick={() => void handleSaveTemplate()}
                    className="px-3 py-1.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs cursor-pointer disabled:opacity-50"
                  >
                    Save Firm Template
                  </button>
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                  Available Templates
                </div>
                <div className="space-y-1.5">
                  {templates.map((tpl) => (
                    <div
                      key={tpl.id}
                      className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-[#0b0b0e] border border-white/[0.07]"
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-medium text-zinc-200 truncate">
                          {tpl.name}
                        </div>
                        <div className="text-[10.5px] text-zinc-500 truncate">
                          {tpl.isBuiltIn ? 'Built-in Starter' : 'Firm Template'} ·{' '}
                          {tpl.columns.length} columns
                        </div>
                      </div>
                      {!tpl.isBuiltIn && (
                        <button
                          type="button"
                          onClick={() => void handleDeleteTemplate(tpl.id)}
                          className="p-1 rounded text-zinc-500 hover:text-rose-300 cursor-pointer"
                          title="Delete custom firm template"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
