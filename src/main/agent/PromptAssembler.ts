import {
  AssembledPromptPreview,
  Matter,
  PracticeAreaId,
  ResponseStylePreset,
  SystemPromptSettings,
  TaskIntentClass,
} from '../../shared/types';

export class PromptAssembler {
  static assembleForMatter(
    settings: SystemPromptSettings,
    matter: Matter,
    overridePracticeAreaId?: PracticeAreaId,
    options?: {
      responseStyle?: ResponseStylePreset;
      taskIntent?: TaskIntentClass;
    }
  ): AssembledPromptPreview {
    const activeProfile =
      settings.profiles?.find((p) => p.id === settings.activeProfileId) ??
      settings.profiles?.[0];
    const profileName =
      activeProfile?.name ?? 'Vermont Criminal Defense Lawyer';

    const activePracticeId =
      overridePracticeAreaId ?? matter.practiceArea ?? settings.activePracticeAreaId;
    const preset =
      settings.practiceAreaPresets.find((p) => p.id === activePracticeId) ??
      settings.practiceAreaPresets[0];

    const responseStyle: ResponseStylePreset = options?.responseStyle || 'standard';
    const taskIntent = options?.taskIntent;

    const styleDirective =
      responseStyle === 'concise'
        ? `- **Concise Mode**: Lead directly with the bottom-line answer. Use tight, scannable bullets or short paragraphs, retain exact Bates/page/authority pinpoints, and omit boilerplate preamble or full-pleading filler.`
        : responseStyle === 'comprehensive'
        ? `- **Comprehensive Filing Mode**: Produce thorough, filing-grade legal work product with full caption/headings where appropriate, exhaustive Bates/page citations, deep authority synthesis, and preemptive rebuttal of opposing arguments.`
        : `- **Standard Mode**: Deliver balanced, well-structured legal analysis calibrated to the scope of the request with exact record pinpoints and controlling authorities.`;

    const taskShapeLine =
      (taskIntent === 'lookup_extract' || taskIntent === 'summarize_advisory') &&
      responseStyle !== 'comprehensive'
        ? `- **Task Shape Guidance**: This is a focused ${
            taskIntent === 'lookup_extract'
              ? 'record lookup / extraction'
              : 'summary / advisory'
          } request. Answer directly and scannably with exact record pinpoints rather than formatting as a formal court motion.`
        : '';

    const primarySystemPrompt = [
      `# PRACTITIONER PROFILE: ${profileName.toUpperCase()}`,
      `# LAYER 1: CORE LEGAL MANDATE & ETHICAL GUARDRAILS`,
      settings.coreLegalMandate.trim(),
      '',
      `# LAYER 2: TASK & PRACTICE AREA DIRECTIVE — ${preset.name.toUpperCase()}`,
      preset.systemPrompt.trim(),
      '',
      `# LAYER 3: MATTER / DOCKET JURISDICTION, FORUM & CITATION RULES`,
      `- **Active Matter / Case**: ${matter.name} (${matter.matterNumber})`,
      `- **Client / Represented Party**: ${matter.clientName}`,
      `- **Governing Jurisdiction & Forum**: ${matter.jurisdiction}`,
      `- **Mandatory Citation Manual**: ${matter.citationStyle}`,
      `- **Local Matter Corpus Scope**: All factual claims, record pinpoints, and citations must be grounded in the discovery/matter files indexed in \`${matter.folderPath}\` or verified through legal authority lookup.`,
      `- **Standardized Clickable Record Pinpoints**: Cite every exhibit, deposition, transcript, or record fact with standardized pinpoint chips pairing the Bates/Exhibit ID and exact page, paragraph, or timestamp — e.g., \`[EX-0003, p. 14]\`, \`[STATE-BWC-0009, 23:21:10]\`, \`[DEF-DEP-0018, p. 18]\`, or \`[STATE-0003, ¶ 5]\`. Place verbatim record quotes in quotation marks immediately before the pinpoint chip so counsel can verify quote-to-source fidelity in one click.`,
      '',
      `# RESPONSE STYLE & LENGTH DIRECTIVE`,
      styleDirective,
      ...(taskShapeLine ? [taskShapeLine] : []),
    ]
      .filter(Boolean)
      .join('\n');

    const citationAuditorSystemPrompt = [
      `# LAYER 4A: ADVERSARIAL CITATION & RECORD AUDITOR SYSTEM PROMPT (${profileName.toUpperCase()})`,
      settings.criticCitationAuditorPrompt.trim(),
      '',
      `### ACTIVE MATTER CONTEXT FOR AUDIT`,
      `- Matter / Docket: ${matter.name} (${matter.matterNumber})`,
      `- Governing Jurisdiction: ${matter.jurisdiction}`,
      `- Required Citation Format: ${matter.citationStyle}`,
      `- Record Pinpoint Verification: Verify that every factual pinpoint chip (e.g., \`[EX-0003, p. 14]\`, \`[STATE-BWC-0009, 23:21:10]\`) matches the exact page, Bates anchor, timestamp, and verbatim quotation in the indexed exhibit pages.`,
    ].join('\n');

    const opposingCounselSystemPrompt = [
      `# LAYER 4B: ADVERSARIAL OPPOSING COUNSEL / REVIEWING CRITIC SYSTEM PROMPT (${profileName.toUpperCase()})`,
      settings.criticOpposingCounselPrompt.trim(),
      '',
      `### ACTIVE MATTER CONTEXT FOR CRITIQUE`,
      `- Matter / Docket: ${matter.name} (${matter.matterNumber})`,
      `- Client Position Being Stress-Tested: ${matter.clientName}`,
      `- Governing Jurisdiction: ${matter.jurisdiction}`,
      `- Active Task Directive: ${preset.name}`,
    ].join('\n');

    return {
      profileName,
      matterName: matter.name,
      jurisdiction: matter.jurisdiction,
      citationStyle: matter.citationStyle,
      practiceAreaName: preset.name,
      primarySystemPrompt,
      citationAuditorSystemPrompt,
      opposingCounselSystemPrompt,
    };
  }
}
