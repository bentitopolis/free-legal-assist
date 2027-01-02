import {
  LLMProviderId,
  TokenUsageMetrics,
  UsageCallBreakdown,
} from '../../../shared/types';
import { estimateTokens } from '../../tools/CorpusSearchIndex';

export interface ModelPricingRates {
  inputPerMillionUSD: number;
  outputPerMillionUSD: number;
  cachedInputPerMillionUSD: number;
  cacheWritePerMillionUSD?: number;
}

export function getModelPricing(
  modelId: string,
  provider?: LLMProviderId
): ModelPricingRates {
  if (provider === 'legal-simulator' || /lexharness-local/i.test(modelId || '')) {
    return {
      inputPerMillionUSD: 0,
      outputPerMillionUSD: 0,
      cachedInputPerMillionUSD: 0,
      cacheWritePerMillionUSD: 0,
    };
  }

  const m = (modelId || '').toLowerCase();

  // Anthropic Claude families
  if (m.includes('opus')) {
    return {
      inputPerMillionUSD: 15,
      outputPerMillionUSD: 75,
      cachedInputPerMillionUSD: 1.5,
      cacheWritePerMillionUSD: 18.75,
    };
  }
  if (m.includes('sonnet') || m.includes('fable')) {
    return {
      inputPerMillionUSD: 3,
      outputPerMillionUSD: 15,
      cachedInputPerMillionUSD: 0.3,
      cacheWritePerMillionUSD: 3.75,
    };
  }
  if (m.includes('haiku')) {
    return {
      inputPerMillionUSD: 0.8,
      outputPerMillionUSD: 4,
      cachedInputPerMillionUSD: 0.08,
      cacheWritePerMillionUSD: 1,
    };
  }

  // OpenAI / Codex families
  if (m.includes('o4-mini') || m.includes('gpt-4o-mini') || m.includes('mini')) {
    return {
      inputPerMillionUSD: 0.6,
      outputPerMillionUSD: 2.4,
      cachedInputPerMillionUSD: 0.15,
    };
  }
  if (
    m.includes('sol') ||
    m.includes('gpt-6.2') ||
    m.includes('gpt-5-pro') ||
    m.includes('o1-pro') ||
    m.includes('o3-pro')
  ) {
    return {
      inputPerMillionUSD: 5,
      outputPerMillionUSD: 15,
      cachedInputPerMillionUSD: 1.25,
    };
  }
  if (m.includes('gpt-6') || m.includes('gpt-5') || m.includes('gpt-4o') || /\bo3\b/.test(m)) {
    return {
      inputPerMillionUSD: 2.5,
      outputPerMillionUSD: 10,
      cachedInputPerMillionUSD: 0.625,
    };
  }

  // Gemini / Antigravity families
  if (m.includes('flash')) {
    return {
      inputPerMillionUSD: 0.15,
      outputPerMillionUSD: 0.6,
      cachedInputPerMillionUSD: 0.0375,
    };
  }
  if (
    m.includes('gemini-4') ||
    m.includes('gemini-3') ||
    m.includes('gemini-2') ||
    m.includes('gemini') ||
    provider === 'gemini' ||
    provider === 'agy-acp'
  ) {
    return {
      inputPerMillionUSD: 1.25,
      outputPerMillionUSD: 10,
      cachedInputPerMillionUSD: 0.31,
    };
  }

  // Fallback by provider
  if (provider === 'anthropic' || provider === 'claude-cli') {
    return {
      inputPerMillionUSD: 3,
      outputPerMillionUSD: 15,
      cachedInputPerMillionUSD: 0.3,
      cacheWritePerMillionUSD: 3.75,
    };
  }
  return {
    inputPerMillionUSD: 2.5,
    outputPerMillionUSD: 10,
    cachedInputPerMillionUSD: 0.625,
  };
}

function roundUSD(val: number): number {
  if (!Number.isFinite(val) || val < 0) return 0;
  return Number(val.toFixed(6));
}

/**
 * Normalizes provider-specific token usage into canonical LexHarness metrics.
 * - Anthropic: `input_tokens` excludes `cache_read_input_tokens` and `cache_creation_input_tokens`.
 * - OpenAI & Gemini: `prompt_tokens` / `promptTokenCount` INCLUDE cached tokens.
 */
export function normalizeProviderUsage(params: {
  provider: LLMProviderId;
  model: string;
  convention: 'anthropic' | 'openai' | 'gemini';
  rawInputTokens?: number;
  rawOutputTokens?: number;
  cacheReadTokens?: number;
  cacheCreationTokens?: number;
  reportedCostUSD?: number;
}): TokenUsageMetrics {
  const rates = getModelPricing(params.model, params.provider);
  const rawInput = Math.max(0, Math.round(params.rawInputTokens || 0));
  const rawOutput = Math.max(0, Math.round(params.rawOutputTokens || 0));
  const cacheRead = Math.max(0, Math.round(params.cacheReadTokens || 0));
  const cacheWrite = Math.max(0, Math.round(params.cacheCreationTokens || 0));

  let inputTokens = 0;
  let cachedTokens = 0;
  let computedCost = 0;

  if (params.convention === 'anthropic') {
    inputTokens = rawInput + cacheRead + cacheWrite;
    cachedTokens = cacheRead;
    const writeRate = rates.cacheWritePerMillionUSD ?? rates.inputPerMillionUSD * 1.25;
    computedCost =
      (rawInput / 1_000_000) * rates.inputPerMillionUSD +
      (cacheRead / 1_000_000) * rates.cachedInputPerMillionUSD +
      (cacheWrite / 1_000_000) * writeRate +
      (rawOutput / 1_000_000) * rates.outputPerMillionUSD;
  } else {
    inputTokens = rawInput;
    cachedTokens = Math.min(rawInput, cacheRead);
    const uncachedInput = Math.max(0, rawInput - cachedTokens);
    computedCost =
      (uncachedInput / 1_000_000) * rates.inputPerMillionUSD +
      (cachedTokens / 1_000_000) * rates.cachedInputPerMillionUSD +
      (rawOutput / 1_000_000) * rates.outputPerMillionUSD;
  }

  const totalTokens = inputTokens + rawOutput;
  const hasReportedCost =
    typeof params.reportedCostUSD === 'number' &&
    Number.isFinite(params.reportedCostUSD) &&
    params.reportedCostUSD >= 0;

  return {
    inputTokens,
    outputTokens: rawOutput,
    cachedTokens,
    totalTokens,
    estimatedCostUSD: roundUSD(hasReportedCost ? params.reportedCostUSD! : computedCost),
    isEstimated: false,
    provider: params.provider,
    model: params.model,
    callCount: 1,
  };
}

export function buildEstimatedUsage(params: {
  provider: LLMProviderId;
  model: string;
  inputText: string;
  outputText: string;
}): TokenUsageMetrics {
  const inputTokens = params.inputText ? estimateTokens(params.inputText) : 0;
  const outputTokens = params.outputText ? estimateTokens(params.outputText) : 0;
  const rates = getModelPricing(params.model, params.provider);
  const cost =
    (inputTokens / 1_000_000) * rates.inputPerMillionUSD +
    (outputTokens / 1_000_000) * rates.outputPerMillionUSD;

  return {
    inputTokens,
    outputTokens,
    cachedTokens: 0,
    totalTokens: inputTokens + outputTokens,
    estimatedCostUSD: roundUSD(cost),
    isEstimated: true,
    provider: params.provider,
    model: params.model,
    callCount: 1,
  };
}

export function aggregateUsageCalls(
  calls: UsageCallBreakdown[],
  primaryProvider: LLMProviderId,
  primaryModel: string
): TokenUsageMetrics {
  if (calls.length === 0) {
    return {
      inputTokens: 0,
      outputTokens: 0,
      cachedTokens: 0,
      totalTokens: 0,
      estimatedCostUSD: 0,
      isEstimated: false,
      provider: primaryProvider,
      model: primaryModel,
      callCount: 0,
    };
  }

  let inputTokens = 0;
  let outputTokens = 0;
  let cachedTokens = 0;
  let totalCost = 0;
  let anyEstimated = false;

  for (const c of calls) {
    inputTokens += c.inputTokens || 0;
    outputTokens += c.outputTokens || 0;
    cachedTokens += c.cachedTokens || 0;
    totalCost += c.costUSD || 0;
    if (c.isEstimated) anyEstimated = true;
  }

  return {
    inputTokens,
    outputTokens,
    cachedTokens,
    totalTokens: inputTokens + outputTokens,
    estimatedCostUSD: roundUSD(totalCost),
    isEstimated: anyEstimated,
    provider: primaryProvider,
    model: primaryModel,
    callCount: calls.length,
  };
}
