import { RouteTier, TaskIntentClass } from '../../../shared/types';

export interface ComplexityClassificationResult {
  inferredIntent: string;
  onnxComplexityScore: number;
  onnxLogits: Record<RouteTier, number>;
  decisionReason: string;
  recommendedTier: RouteTier;
}

/**
 * Pure deterministic legal complexity & routing engine.
 * ONNX is reserved exclusively for local PII detection (`OnnxPiiClassifier`).
 * Routes substantive drafting/pleadings to `FRONTIER_REASONING` and routine
 * citation/procedural checks to `FAST_ECONOMY`.
 */
export class OnnxRouterEngine {
  public async classify(params: {
    userPrompt: string;
    corpusExcerpt?: string;
    hasPriorWorkProduct?: boolean;
    taskIntent?: TaskIntentClass;
  }): Promise<ComplexityClassificationResult> {
    const {
      userPrompt,
      corpusExcerpt = '',
      hasPriorWorkProduct = false,
      taskIntent,
    } = params;
    return this.deterministicLegalClassifier(
      userPrompt,
      corpusExcerpt,
      hasPriorWorkProduct,
      taskIntent
    );
  }

  private deterministicLegalClassifier(
    userPrompt: string,
    corpusExcerpt: string,
    hasPriorWorkProduct = false,
    taskIntent?: TaskIntentClass
  ): ComplexityClassificationResult {
    const combined = `${userPrompt} ${corpusExcerpt}`.toLowerCase();
    const promptLower = userPrompt.toLowerCase();
    const promptLen = userPrompt.length;
    const totalLen = combined.length;

    // 1. Economy / Procedural Archetypes: Single statute lookup, citation verification,
    // formatting, simple fact lookup, deadline rule computation.
    // Explicit user prompt intent takes precedence over background corpus keywords.
    const isCitationFormat =
      promptLower.includes('format citation') ||
      promptLower.includes('bluebook') ||
      promptLower.includes('check citation') ||
      promptLower.includes('public domain format') ||
      promptLower.includes('verify citation');

    const isIterativeDraftRefinement =
      !isCitationFormat &&
      (/\b(section\s+[ivx0-9]+|count\s+[ivx0-9]+|paragraph\s+\d+|prayer for relief|caption|argument\s+[ivx0-9]+)\b/i.test(
        promptLower
      ) ||
        hasPriorWorkProduct) &&
      /\b(tighten|shorten|expand|condense|trim|reword|strengthen|polish|incorporate|remove|delete|replace|fix|update|rewrite|edit|add)\b/i.test(
        promptLower
      );

    // Align with MultiLLMClient.classifyTaskIntent() when caller supplies taskIntent
    if (
      !isCitationFormat &&
      (taskIntent === 'lookup_extract' || taskIntent === 'summarize_advisory')
    ) {
      const isLookup = taskIntent === 'lookup_extract';
      return {
        inferredIntent: taskIntent,
        onnxComplexityScore: isLookup ? 0.24 : 0.3,
        onnxLogits: {
          LOCAL_PRIVATE: 0,
          FAST_ECONOMY: isLookup ? 0.78 : 0.74,
          FRONTIER_REASONING: isLookup ? 0.22 : 0.26,
        },
        decisionReason: isLookup
          ? 'Targeted record lookup / extraction suited for fast single-pass model'
          : 'Focused summary or advisory inquiry suited for fast economy model',
        recommendedTier: 'FAST_ECONOMY',
      };
    }

    const isSubstantiveDraftOrPleading =
      taskIntent === 'formal_draft' ||
      isIterativeDraftRefinement ||
      /\b(draft|write|prepare|compose|redline|revise|rewrite|argue|challenge|audit|analyze|complaint|motion|brief|memorandum|memo|petition|pleading|demand letter|summary judgment|counterclaim|answer|objection|suppress|dismiss|exit order|art\.\s*11|article\s*11|unconstitutional)\b/i.test(
        promptLower
      );

    const isLookupExtractPrompt =
      !isSubstantiveDraftOrPleading &&
      /^(find|list|extract|locate|pull|identify|enumerate|quote|pinpoint|search for|look up|show all|give me all|count all|what dates|which exhibits|where does)\b/i.test(
        promptLower.trim()
      );

    const isSummarizePrompt =
      !isSubstantiveDraftOrPleading &&
      !isLookupExtractPrompt &&
      /\b(summarize|summary|tl;?dr|bullets?|overview|explain)\b/i.test(promptLower);

    const isSimpleStatuteOrRule =
      !isSubstantiveDraftOrPleading &&
      (promptLower.includes('13 v.s.a. § 7554') ||
        promptLower.includes('bail factors') ||
        promptLower.includes('rule 12 deadline') ||
        promptLower.includes('filing deadline') ||
        promptLower.includes('standard of review') ||
        isLookupExtractPrompt ||
        isSummarizePrompt ||
        promptLen < 120);

    if (isCitationFormat || isSimpleStatuteOrRule) {
      const intent = isCitationFormat
        ? 'format_citation'
        : isLookupExtractPrompt
        ? 'lookup_extract'
        : isSummarizePrompt
        ? 'summarize_advisory'
        : 'vt_procedural_lookup';
      const score = isCitationFormat ? 0.18 : 0.32;
      const economyLogit = isCitationFormat ? 0.82 : 0.74;
      const frontierLogit = Number((1 - economyLogit).toFixed(3));

      const reason = isCitationFormat
        ? 'Bluebook and court citation verification rule check'
        : isLookupExtractPrompt
        ? 'Targeted record lookup / extraction suited for fast single-pass model'
        : isSummarizePrompt
        ? 'Focused summary or advisory inquiry suited for fast economy model'
        : 'Procedural rule and single-statutory requirement analysis suited for fast economy model';

      return {
        inferredIntent: intent,
        onnxComplexityScore: score,
        onnxLogits: {
          LOCAL_PRIVATE: 0,
          FAST_ECONOMY: economyLogit,
          FRONTIER_REASONING: frontierLogit,
        },
        decisionReason: reason,
        recommendedTier: 'FAST_ECONOMY',
      };
    }

    if (isIterativeDraftRefinement) {
      return {
        inferredIntent: 'draft_revision',
        onnxComplexityScore: 0.84,
        onnxLogits: {
          LOCAL_PRIVATE: 0,
          FAST_ECONOMY: 0.16,
          FRONTIER_REASONING: 0.84,
        },
        decisionReason:
          'Iterative substantive drafting revision — preserved on frontier reasoning tier',
        recommendedTier: 'FRONTIER_REASONING',
      };
    }

    // 2. High Complexity Archetypes: Constitutional suppression, Article 11, Fourth Amendment,
    // cross-document factual contradictions, multi-transcript impeachment matrices.
    const isArt11Suppression =
      promptLower.includes('art. 11') ||
      promptLower.includes('article 11') ||
      promptLower.includes('exit order') ||
      promptLower.includes('motion to suppress') ||
      promptLower.includes('warrantless search') ||
      promptLower.includes('unlawful seizure') ||
      promptLower.includes('curtilage') ||
      promptLower.includes('terry') ||
      ((promptLower.includes('draft') ||
        promptLower.includes('motion') ||
        promptLower.includes('suppress') ||
        promptLower.includes('brief') ||
        promptLower.includes('argue') ||
        promptLower.includes('challenge')) &&
        (combined.includes('exit order') ||
          combined.includes('art. 11') ||
          combined.includes('sprague') ||
          combined.includes('bauder')));

    const isCrossDocumentImpeachment =
      (combined.includes('affidavit') && combined.includes('body-worn camera')) ||
      (combined.includes('affidavit') && combined.includes('bwc')) ||
      combined.includes('impeachment matrix') ||
      combined.includes('sworn statement discrepancy') ||
      (promptLower.includes('contradiction') && totalLen > 500);

    const isSubstantiveBriefOrAppellate =
      combined.includes('interlocutory appeal') ||
      combined.includes('appellate preservation') ||
      combined.includes('state constitutional challenge') ||
      combined.includes('statutory ambiguity');

    if (isArt11Suppression || isCrossDocumentImpeachment || isSubstantiveBriefOrAppellate) {
      const intent = isArt11Suppression
        ? 'vt_suppression_art11'
        : isCrossDocumentImpeachment
        ? 'vt_discovery_impeachment'
        : 'substantive_constitutional_motion';

      const score = Math.min(0.96, Math.max(0.82, 0.85 + (totalLen > 2000 ? 0.08 : 0.02)));
      const frontierLogit = Number(score.toFixed(3));
      const economyLogit = Number((1 - frontierLogit).toFixed(3));

      const reason = isArt11Suppression
        ? 'High substantive constitutional complexity (Vt. Const. art. 11 exit order) with multi-transcript factual contradictions'
        : isCrossDocumentImpeachment
        ? 'Multi-transcript evidentiary contradiction analysis requiring deep cross-referencing'
        : 'Substantive legal pleading requiring deep precedent synthesis and adversary defense';

      return {
        inferredIntent: intent,
        onnxComplexityScore: score,
        onnxLogits: {
          LOCAL_PRIVATE: 0,
          FAST_ECONOMY: economyLogit,
          FRONTIER_REASONING: frontierLogit,
        },
        decisionReason: reason,
        recommendedTier: 'FRONTIER_REASONING',
      };
    }

    // 3. General Legal Analysis (Moderate complexity default)
    return {
      inferredIntent: 'general_litigation_analysis',
      onnxComplexityScore: 0.54,
      onnxLogits: {
        LOCAL_PRIVATE: 0,
        FAST_ECONOMY: 0.38,
        FRONTIER_REASONING: 0.62,
      },
      decisionReason: 'Standard legal inquiry evaluated by complexity rules',
      recommendedTier: 'FRONTIER_REASONING',
    };
  }

  public isReady(): boolean {
    return true;
  }
}
