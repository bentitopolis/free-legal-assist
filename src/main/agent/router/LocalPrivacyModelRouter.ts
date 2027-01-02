import {
  AssembledPromptPreview,
  LLMConversationMessage,
  LLMProviderId,
  Matter,
  MatterConfidentialEntity,
  ResponseStylePreset,
  RouteTier,
  RoutingDecisionLog,
  TaskIntentClass,
} from '../../../shared/types';
import { LegalDatabase } from '../../db/database';
import { AncillaryModelManager } from '../providers/AncillaryModelManager';
import { getModelPricing } from '../providers/ModelPricing';
import { OnnxPiiClassifier } from './OnnxPiiClassifier';
import { OnnxRouterEngine } from './OnnxRouterEngine';
import { MatterRosterEntity, PiiScrubberVault } from './PiiScrubberVault';
import { RoutingDebugLogger } from './RoutingDebugLogger';

export interface RoutingEvaluationResult {
  scrubbedPrompt: string;
  scrubbedCorpus: string;
  scrubbedHistory: LLMConversationMessage[];
  scrubbedSystemPrompts?: {
    primarySystemPrompt: string;
    citationAuditorSystemPrompt: string;
    opposingCounselSystemPrompt: string;
  };
  vault: PiiScrubberVault;
  decisionLog: RoutingDecisionLog;
  selectedTier: RouteTier;
  selectedModel: string;
  selectedProvider?: LLMProviderId;
}

export class LocalPrivacyModelRouter {
  private routerEngine: OnnxRouterEngine;
  private piiClassifier: OnnxPiiClassifier;
  private debugLogger: RoutingDebugLogger;

  constructor(private db: LegalDatabase, piiClassifier?: OnnxPiiClassifier) {
    this.routerEngine = new OnnxRouterEngine();
    this.piiClassifier = piiClassifier ?? new OnnxPiiClassifier();
    this.debugLogger = new RoutingDebugLogger(db);
  }

  public getPiiClassifier(): OnnxPiiClassifier {
    return this.piiClassifier;
  }

  /**
   * Evaluates an agent turn, runs the pinned fail-closed ONNX PII engine + vault
   * across prompt, discovery excerpts, filenames, custom Bates prefixes, and all
   * system prompts, resolves the target routing tier, and optionally persists the
   * encrypted matter vault and routing audit log.
   */
  public async evaluateAndScrub(params: {
    matter: Matter;
    userPrompt: string;
    corpusExcerpts?: string;
    conversationHistory?: LLMConversationMessage[];
    taskIntent?: TaskIntentClass;
    responseStyle?: ResponseStylePreset;
    hasPriorWorkProduct?: boolean;
    systemPrompts?: Pick<
      AssembledPromptPreview,
      'primarySystemPrompt' | 'citationAuditorSystemPrompt' | 'opposingCounselSystemPrompt'
    >;
    documentFilenames?: string[];
    extraConfidentialEntities?: MatterConfidentialEntity[];
    turnNumber?: number;
    overrideProvider?: LLMProviderId;
    overrideModel?: string;
    persistLog?: boolean;
  }): Promise<RoutingEvaluationResult> {
    const {
      matter,
      userPrompt,
      corpusExcerpts = '',
      conversationHistory = [],
      taskIntent,
      responseStyle,
      hasPriorWorkProduct = false,
      systemPrompts,
      documentFilenames = [],
      extraConfidentialEntities = [],
      turnNumber = 1,
      overrideProvider,
      overrideModel,
      persistLog = true,
    } = params;

    const settings = this.db.getPrivacyRoutingSettings();
    const vault = new PiiScrubberVault(this.db.getSecretEncryptor());

    // 0. Restore persistent per-matter encrypted pseudonym vault for consistent tags across turns
    const existingVaultCipher = this.db.getMatterPiiVaultCipher(matter.id);
    if (existingVaultCipher) {
      try {
        vault.importVaultDecrypted(existingVaultCipher);
      } catch {
        // Rebuild cleanly if legacy cipher is unreadable
      }
    }

    // 1. Pre-register active Matter roster, caption opposing party, workspace path, custom/ad-hoc terms & filenames
    const extraAllowNames: string[] = [];
    const extraRosterEntries: MatterRosterEntity[] = [];
    for (const entity of extraConfidentialEntities) {
      if (entity.mode === 'allow') {
        if (entity.name?.trim()) {
          extraAllowNames.push(entity.name);
        }
        continue;
      }
      extraRosterEntries.push({
        name: entity.name,
        category: entity.category,
        tokenPrefix: PiiScrubberVault.tokenPrefixForCategory(entity.category),
      });
    }
    vault.registerMatterRoster(matter, extraRosterEntries);
    if (extraAllowNames.length > 0) {
      vault.registerAllowlist(extraAllowNames);
    }
    vault.registerDocumentFilenames(documentFilenames);

    // 2. Fail-closed pinned ONNX PII pass across prompt, corpus, prior conversation history, and ALL system prompts
    const rawHistoryJoined = conversationHistory
      .map((m) => m.content || '')
      .filter(Boolean)
      .join('\n');
    const scanText = [
      userPrompt,
      corpusExcerpts,
      rawHistoryJoined,
      systemPrompts?.primarySystemPrompt || '',
      systemPrompts?.citationAuditorSystemPrompt || '',
      systemPrompts?.opposingCounselSystemPrompt || '',
    ].join('\n');
    const allowlist = vault.getAllowlistSet();
    const contextualEntities = await this.piiClassifier.extractContextualEntities(
      scanText,
      { allowlist }
    );
    if (contextualEntities.length > 0) {
      vault.registerMatterRoster(matter, contextualEntities);
    }

    // 3. Anti-mosaic bidirectional scrubbing pass across prompt, discovery excerpts, prior history, and ALL system prompts
    // Scrub corpus first so any custom Bates prefixes discovered via `Bates Range: PREFIX-NNNN`
    // are registered before scrubbing userPrompt, history, and systemPrompts.
    const scrubbedCorpusResult = vault.scrub(corpusExcerpts);
    const scrubbedHistory: LLMConversationMessage[] = conversationHistory.map((m) => ({
      role: m.role,
      content: vault.scrub(m.content || '').scrubbedText,
    }));
    const scrubbedPromptResult = vault.scrub(userPrompt);
    const scrubbedSystemPrompts = systemPrompts
      ? {
          primarySystemPrompt: vault.scrub(systemPrompts.primarySystemPrompt).scrubbedText,
          citationAuditorSystemPrompt: vault.scrub(systemPrompts.citationAuditorSystemPrompt)
            .scrubbedText,
          opposingCounselSystemPrompt: vault.scrub(systemPrompts.opposingCounselSystemPrompt)
            .scrubbedText,
        }
      : undefined;

    const scrubbedHistoryJoined = scrubbedHistory.map((m) => m.content).join('\n\n');

    // 4. Fail-closed outbound leak assertion across all scrubbed surfaces
    vault.assertNoLeaks([
      scrubbedPromptResult.scrubbedText,
      scrubbedCorpusResult.scrubbedText,
      ...scrubbedHistory.map((m) => m.content),
      ...(scrubbedSystemPrompts
        ? [
            scrubbedSystemPrompts.primarySystemPrompt,
            scrubbedSystemPrompts.citationAuditorSystemPrompt,
            scrubbedSystemPrompts.opposingCounselSystemPrompt,
          ]
        : []),
    ]);

    const combinedPiiAudit = vault.buildCombinedAudit(
      scrubbedPromptResult.scrubbedText,
      scrubbedCorpusResult.scrubbedText,
      scrubbedSystemPrompts?.primarySystemPrompt,
      scrubbedHistoryJoined
    );

    // 5. Token metrics estimation (~4 characters per token)
    const rawPromptLength = userPrompt.length;
    const corpusExcerptTokens = Math.ceil(corpusExcerpts.length / 4);
    const historyTokens = Math.ceil(rawHistoryJoined.length / 4);
    const totalInputTokens =
      Math.ceil((userPrompt.length + corpusExcerpts.length) / 4) + historyTokens;

    // 6. Deterministic complexity classification (ONNX is PII-only)
    const classification = await this.routerEngine.classify({
      userPrompt,
      corpusExcerpt: corpusExcerpts,
      hasPriorWorkProduct,
      taskIntent,
    });

    // 7. Policy resolution
    let selectedTier: RouteTier = classification.recommendedTier;
    if (settings.policyMode === 'force_frontier') {
      selectedTier = 'FRONTIER_REASONING';
    }

    // 8. Resolve target model & provider
    const advConfig = this.db.getAdversarialConfig();
    const frontierModel = overrideModel || advConfig.primaryModel;
    const frontierProvider: LLMProviderId = overrideProvider || advConfig.primaryProvider;
    let selectedModel = frontierModel;
    let selectedProvider: LLMProviderId | undefined = frontierProvider;

    if (selectedTier === 'FAST_ECONOMY') {
      const ancillaryManager = AncillaryModelManager.getInstance(this.db);
      const economyResolution = ancillaryManager.resolveWorkingEconomyModel(selectedProvider);
      selectedModel = economyResolution.modelId;
      selectedProvider = economyResolution.providerId;
    }

    // 9. Pricing-table pre-turn cost estimation (reconciled with actual usage after turn finishes)
    const frontierRatePer1k =
      getModelPricing(frontierModel, frontierProvider).inputPerMillionUSD / 1000 || 0.015;
    const selectedRatePer1k =
      selectedTier === 'FAST_ECONOMY'
        ? getModelPricing(selectedModel, selectedProvider).inputPerMillionUSD / 1000 || 0.002
        : frontierRatePer1k;
    const frontierBaselineCostUSD = Number(
      ((totalInputTokens / 1000) * frontierRatePer1k).toFixed(4)
    );
    const selectedModelCostUSD = Number(
      ((totalInputTokens / 1000) * selectedRatePer1k).toFixed(4)
    );
    const estimatedSavingsUSD = Number(
      Math.max(0, frontierBaselineCostUSD - selectedModelCostUSD).toFixed(4)
    );

    // 10. Structured Decision Log
    const decisionLog: RoutingDecisionLog = {
      id: `route-evt-${Date.now()}-${Math.random().toString(36).substring(2, 8)}`,
      timestamp: new Date().toISOString(),
      matterId: matter.id,
      turnNumber,
      metrics: {
        rawPromptLength,
        corpusExcerptTokens,
        totalInputTokens,
      },
      classification: {
        inferredIntent: classification.inferredIntent,
        onnxComplexityScore: classification.onnxComplexityScore,
        onnxLogits: classification.onnxLogits,
        decisionReason: classification.decisionReason,
      },
      selectedTier,
      selectedModel,
      costEstimate: {
        selectedModelCostUSD,
        frontierBaselineCostUSD,
        estimatedSavingsUSD,
      },
      taskIntent,
      responseStyle,
      piiAudit: combinedPiiAudit,
    };

    // 11. Persist encrypted per-matter vault & routing log on real dispatch (not during preview/prepare)
    if (persistLog) {
      this.db.saveMatterPiiVaultCipher(matter.id, vault.exportVaultEncrypted());
      await this.debugLogger.logDecision(decisionLog);
    }

    return {
      scrubbedPrompt: scrubbedPromptResult.scrubbedText,
      scrubbedCorpus: scrubbedCorpusResult.scrubbedText,
      scrubbedHistory,
      scrubbedSystemPrompts,
      vault,
      decisionLog,
      selectedTier,
      selectedModel,
      selectedProvider,
    };
  }

  public rehydrate(text: string, vault: PiiScrubberVault): string {
    return vault.rehydrate(text);
  }

  public getDebugLogger(): RoutingDebugLogger {
    return this.debugLogger;
  }
}
