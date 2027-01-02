import { ReviewMatrixColumn, ReviewMatrixTemplate } from './types';

const BUILT_IN_TIMESTAMP = '2026-12-01T00:00:00.000Z';

export const BUILT_IN_REVIEW_MATRIX_TEMPLATES: ReviewMatrixTemplate[] = [
  {
    id: 'tpl-contract-diligence',
    name: 'Contract Diligence',
    category: 'contract_diligence',
    description:
      'Compare commercial agreements, leases, NDAs, or vendor contracts across term, renewal, liability caps, termination, assignment, and deal risk.',
    isBuiltIn: true,
    createdAt: BUILT_IN_TIMESTAMP,
    updatedAt: BUILT_IN_TIMESTAMP,
    columns: [
      {
        id: 'tpl-cd-counterparty',
        label: 'Counterparty',
        prompt:
          'Identify the legal name of the primary counterparty or contracting parties (excluding boilerplate recitals if unclear).',
        outputType: 'text',
        orderIndex: 0,
      },
      {
        id: 'tpl-cd-effective-date',
        label: 'Effective Date',
        prompt:
          'Extract the agreement effective date or execution date. Return YYYY-MM-DD when explicit, or the exact date token shown.',
        outputType: 'date',
        orderIndex: 1,
      },
      {
        id: 'tpl-cd-term-renewal',
        label: 'Term & Auto-Renewal',
        prompt:
          'Summarize the initial term length, renewal mechanics (automatic vs. mutual), and required non-renewal notice window.',
        outputType: 'text',
        orderIndex: 2,
      },
      {
        id: 'tpl-cd-governing-law',
        label: 'Governing Law & Venue',
        prompt:
          'Identify the governing state/federal law, exclusive venue/forum selection clause, and whether arbitration is required.',
        outputType: 'text',
        orderIndex: 3,
      },
      {
        id: 'tpl-cd-liability-cap',
        label: 'Indemnification & Liability Cap',
        prompt:
          'Extract the general limitation-of-liability dollar cap (or multiple of fees) and note any key carve-outs such as indemnification or gross negligence.',
        outputType: 'currency_number',
        orderIndex: 4,
      },
      {
        id: 'tpl-cd-termination',
        label: 'Termination for Convenience',
        prompt:
          'State whether either party may terminate for convenience without cause, including any notice period or early-termination fee.',
        outputType: 'yes_no',
        orderIndex: 5,
      },
      {
        id: 'tpl-cd-assignment',
        label: 'Assignment / Change of Control',
        prompt:
          'Summarize assignment restrictions, whether prior written consent is required, and any change-of-control trigger or carve-out.',
        outputType: 'text',
        orderIndex: 6,
      },
      {
        id: 'tpl-cd-risk-flag',
        label: 'Deal Risk Flag',
        prompt:
          'Flag material commercial or legal exposure (e.g., uncapped indemnity, perpetual auto-renewal, unilateral termination, or aggressive venue clause).',
        outputType: 'risk_flag',
        orderIndex: 7,
      },
    ],
  },
  {
    id: 'tpl-deposition-impeachment',
    name: 'Deposition / Affidavit Impeachment',
    category: 'deposition_impeachment',
    description:
      'Cross-check witness affidavits, transcripts, and body-camera logs to surface key sworn assertions, contradictions, admissions, and impeachment risks.',
    isBuiltIn: true,
    createdAt: BUILT_IN_TIMESTAMP,
    updatedAt: BUILT_IN_TIMESTAMP,
    columns: [
      {
        id: 'tpl-di-witness',
        label: 'Witness / Declarant',
        prompt:
          'Identify the primary witness, officer, affiant, or speaker whose statement or testimony appears in this document.',
        outputType: 'text',
        orderIndex: 0,
      },
      {
        id: 'tpl-di-event-date',
        label: 'Event Date / Time',
        prompt:
          'Extract the primary incident date and/or key timestamp documented in this exhibit.',
        outputType: 'date',
        orderIndex: 1,
      },
      {
        id: 'tpl-di-assertion',
        label: 'Key Sworn Assertion',
        prompt:
          'Summarize the most consequential factual claim, observation, or justification stated by the witness or declarant.',
        outputType: 'text',
        orderIndex: 2,
      },
      {
        id: 'tpl-di-contradiction',
        label: 'Contradicting Record Fact',
        prompt:
          'Identify any internal inconsistency, inaccurate sequence, or factual discrepancy noted or referenced in this document.',
        outputType: 'text',
        orderIndex: 3,
      },
      {
        id: 'tpl-di-admission',
        label: 'Admission / Concession',
        prompt:
          'Determine whether the speaker concedes an inaccuracy, lack of consent, lack of reasonable suspicion, or adverse factual point.',
        outputType: 'yes_no',
        orderIndex: 4,
      },
      {
        id: 'tpl-di-risk-flag',
        label: 'Impeachment Risk Flag',
        prompt:
          'Rate the impeachment or credibility significance of this document (High Risk, Medium Risk, Low Risk, or None) with a concise explanation.',
        outputType: 'risk_flag',
        orderIndex: 5,
      },
    ],
  },
  {
    id: 'tpl-medical-damages',
    name: 'Medical & Damages Chronology',
    category: 'medical_damages',
    description:
      'Extract treatment dates, providers, diagnoses, procedures, billed amounts, and causation/pre-existing condition flags across medical and billing records.',
    isBuiltIn: true,
    createdAt: BUILT_IN_TIMESTAMP,
    updatedAt: BUILT_IN_TIMESTAMP,
    columns: [
      {
        id: 'tpl-md-date',
        label: 'Treatment / Incident Date',
        prompt:
          'Extract the date of service, hospital admission, examination, or incident recorded in this document.',
        outputType: 'date',
        orderIndex: 0,
      },
      {
        id: 'tpl-md-provider',
        label: 'Provider / Facility',
        prompt:
          'Identify the treating physician, specialist, hospital, clinic, or billing entity.',
        outputType: 'text',
        orderIndex: 1,
      },
      {
        id: 'tpl-md-diagnosis',
        label: 'Diagnosis / Injury',
        prompt:
          'List the primary diagnoses, reported injuries, clinical impressions, or ICD/diagnostic findings.',
        outputType: 'text',
        orderIndex: 2,
      },
      {
        id: 'tpl-md-treatment',
        label: 'Treatment & Procedures',
        prompt:
          'Summarize diagnostic imaging, procedures, surgeries, physical therapy, medications, or work restrictions ordered.',
        outputType: 'text',
        orderIndex: 3,
      },
      {
        id: 'tpl-md-billed',
        label: 'Billed Amount',
        prompt:
          'Extract the total billed charges, lien amount, or invoice total stated in this document.',
        outputType: 'currency_number',
        orderIndex: 4,
      },
      {
        id: 'tpl-md-causation-flag',
        label: 'Causation / Pre-Existing Flag',
        prompt:
          'Flag any mention of pre-existing conditions, prior injuries, gaps in treatment, non-compliance, or disputed causation.',
        outputType: 'risk_flag',
        orderIndex: 5,
      },
    ],
  },
  {
    id: 'tpl-privilege-log',
    name: 'Discovery Privilege Log',
    category: 'privilege_log',
    description:
      'Generate defensible privilege log entries with document date, author, recipients, subject basis, privilege claimed, and waiver/redaction risk.',
    isBuiltIn: true,
    createdAt: BUILT_IN_TIMESTAMP,
    updatedAt: BUILT_IN_TIMESTAMP,
    columns: [
      {
        id: 'tpl-pl-date',
        label: 'Document Date',
        prompt:
          'Extract the creation date, email sent date, or memorandum date.',
        outputType: 'date',
        orderIndex: 0,
      },
      {
        id: 'tpl-pl-author',
        label: 'Author / Sender',
        prompt:
          'Identify the author, sender, or drafter of the communication or memorandum (and role/counsel status if stated).',
        outputType: 'text',
        orderIndex: 1,
      },
      {
        id: 'tpl-pl-recipients',
        label: 'Recipients / CC',
        prompt:
          'List all primary recipients, CC/BCC parties, or distribution groups visible in the document.',
        outputType: 'text',
        orderIndex: 2,
      },
      {
        id: 'tpl-pl-subject',
        label: 'Subject Matter & Basis',
        prompt:
          'Provide a concise, non-privileged description of the document subject and factual basis for withholding or redacting.',
        outputType: 'text',
        orderIndex: 3,
      },
      {
        id: 'tpl-pl-privilege',
        label: 'Privilege Claimed',
        prompt:
          'Identify the applicable protection (e.g., Attorney-Client Privilege, Work Product Doctrine, Common Interest, or None).',
        outputType: 'text',
        orderIndex: 4,
      },
      {
        id: 'tpl-pl-waiver-risk',
        label: 'Waiver / Redaction Risk',
        prompt:
          'Flag third-party disclosure, non-legal business advice, missing counsel, or partial-redaction risks that could waive privilege.',
        outputType: 'risk_flag',
        orderIndex: 5,
      },
    ],
  },
];

export function cloneTemplateColumns(
  columns: ReviewMatrixColumn[]
): ReviewMatrixColumn[] {
  const nonce = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  return [...columns]
    .sort((a, b) => a.orderIndex - b.orderIndex)
    .map((col, idx) => ({
      id: `col-${nonce}-${idx}`,
      label: col.label.trim(),
      prompt: col.prompt.trim(),
      outputType: col.outputType,
      orderIndex: idx,
    }));
}
