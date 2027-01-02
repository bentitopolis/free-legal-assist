import { LegalMessage, LLMConversationMessage } from '../../shared/types';
import { estimateTokens } from '../tools/CorpusSearchIndex';

export interface ScopedConversationHistoryResult {
  messages: LLMConversationMessage[];
  includedMessageCount: number;
  summarizedEarlierCount: number;
  estimatedTokens: number;
  formattedForCli: string;
  lastUserPrompt?: string;
  hasPriorWorkProduct: boolean;
}

const DEFAULT_HISTORY_MAX_TOKENS = 8000;
const SUMMARY_RESERVE_TOKENS = 800;

export function isReferentialFollowUpPrompt(prompt: string): boolean {
  const p = (prompt || '').trim();
  if (!p) return false;
  if (p.length > 220) return false;
  return /\b(section\s+[ivx0-9]+|count\s+[ivx0-9]+|paragraph\s+\d+|¶\s*\d+|above|prior|previous|earlier|that\s+(?:draft|section|count|argument|paragraph|clause|citation|point|table|list|response)|the\s+(?:first|second|third|fourth|last)\s+(?:count|section|paragraph|point|argument|claim|citation)|tighten|shorten|expand|condense|trim|reword|strengthen|polish|remove\s+the|delete\s+the|fix\s+the|update\s+the|make\s+it|add\s+a|revise\s+that|revise\s+it)\b/i.test(
    p
  );
}

function condenseOversizedAssistantContent(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const lines = text.split(/\r?\n/);
  const headings = lines.filter((l) => /^#{1,4}\s+/.test(l.trim())).slice(0, 12);
  const headBudget = Math.floor(maxChars * 0.45);
  const tailBudget = Math.floor(maxChars * 0.35);
  const headingSummary =
    headings.length > 0
      ? `\n\n[Document outline: ${headings.map((h) => h.replace(/^#+\s*/, '').trim()).join(' | ')}]\n\n`
      : '\n\n';
  const head = text.slice(0, headBudget).trimEnd();
  const tail = text.slice(Math.max(headBudget, text.length - tailBudget)).trimStart();
  return `${head}${headingSummary}[... earlier pleading body condensed to fit conversation context budget ...]${tail ? `\n\n${tail}` : ''}`;
}

function buildEarlierSummary(messages: LegalMessage[], maxChars: number): string {
  const lines: string[] = ['[PRIOR WORKSTREAM SUMMARY — EARLIER TURNS CONDENSED]'];
  for (const msg of messages) {
    const clean = (msg.content || '').replace(/\s+/g, ' ').trim();
    if (!clean) continue;
    const roleLabel = msg.role === 'user' ? 'Attorney' : 'Assistant';
    const firstHeading =
      msg.role === 'assistant'
        ? msg.content.match(/^#{1,3}\s+(.+)$/m)?.[1]?.trim()
        : undefined;
    const snippetSource = firstHeading || clean;
    const snippet =
      snippetSource.length > 180
        ? `${snippetSource.slice(0, 177).trimEnd()}...`
        : snippetSource;
    lines.push(`- ${roleLabel}: ${snippet}`);
    if (lines.join('\n').length >= maxChars) {
      lines.push(`- [... ${messages.length} earlier message(s) summarized ...]`);
      break;
    }
  }
  return lines.join('\n').slice(0, maxChars);
}

/**
 * Normalizes a sequence of messages so Anthropic/OpenAI/Gemini receive strictly
 * alternating `user` -> `assistant` turns starting with `user`.
 */
export function normalizeConversationAlternation(
  input: LLMConversationMessage[]
): LLMConversationMessage[] {
  const cleaned = input.filter((m) => m.content && m.content.trim().length > 0);
  if (cleaned.length === 0) return [];

  const merged: LLMConversationMessage[] = [];
  for (const msg of cleaned) {
    const trimmed = msg.content.trim();
    if (merged.length === 0) {
      if (msg.role === 'assistant') {
        // Prepend a minimal synthetic context header so APIs that forbid starting with assistant accept it
        merged.push({ role: 'user', content: '[Continued from earlier workstream context]' });
        merged.push({ role: 'assistant', content: trimmed });
      } else {
        merged.push({ role: 'user', content: trimmed });
      }
      continue;
    }
    const prev = merged[merged.length - 1];
    if (prev.role === msg.role) {
      prev.content = `${prev.content}\n\n${trimmed}`;
    } else {
      merged.push({ role: msg.role, content: trimmed });
    }
  }

  // Since the caller appends the CURRENT user message right after this history,
  // avoid leaving a dangling trailing `user` message by folding it into an exchange marker
  // or pairing it cleanly with a brief acknowledgement marker.
  if (merged.length > 0 && merged[merged.length - 1].role === 'user') {
    merged.push({
      role: 'assistant',
      content: '[Prior instruction acknowledged; continuing with the attorney’s next message.]',
    });
  }

  return merged;
}

export function formatConversationHistoryForCli(
  history: LLMConversationMessage[]
): string {
  if (!history || history.length === 0) return '';
  const body = history
    .map((msg) => {
      const label = msg.role === 'user' ? 'ATTORNEY' : 'COUNSEL ASSISTANT';
      return `[${label}]:\n${msg.content.trim()}`;
    })
    .join('\n\n');
  return `PRIOR CONVERSATION IN THIS WORKSTREAM (${history.length} message(s)):\n${body}`;
}

export function buildScopedConversationHistory(
  rawMessages: LegalMessage[],
  options?: { maxTokens?: number; maxTurns?: number }
): ScopedConversationHistoryResult {
  const maxTokens = Math.max(1000, options?.maxTokens ?? DEFAULT_HISTORY_MAX_TOKENS);
  const maxMessageTokens = Math.max(600, Math.floor(maxTokens * 0.45));

  const valid: LegalMessage[] = [];
  for (const m of rawMessages || []) {
    const content = (m.content || '').trim();
    if (!content) continue;
    if (m.role === 'assistant' && content.startsWith('### Model Call Error')) {
      // Drop the failed user prompt paired with this synthetic error card so alternation stays clean
      if (valid.length > 0 && valid[valid.length - 1].role === 'user') {
        valid.pop();
      }
      continue;
    }
    valid.push(m);
  }

  if (valid.length === 0) {
    return {
      messages: [],
      includedMessageCount: 0,
      summarizedEarlierCount: 0,
      estimatedTokens: 0,
      formattedForCli: '',
      lastUserPrompt: undefined,
      hasPriorWorkProduct: false,
    };
  }

  const hasPriorWorkProduct = valid.some((m) => {
    if (m.role !== 'assistant' || m.category === 'ADVISORY') return false;
    const text = (m.content || '').trim();
    return (
      text.length > 200 ||
      /^#{1,4}\s+/m.test(text) ||
      /\b(count\s+[ivx0-9]+|motion\s+to|complaint|wherefore)\b/i.test(text)
    );
  });

  const lastUserMsg = [...valid].reverse().find((m) => m.role === 'user');
  const maxMessages =
    options?.maxTurns && options.maxTurns > 0 ? options.maxTurns * 2 : valid.length;

  const lastAssistantIdx = (() => {
    for (let i = valid.length - 1; i >= 0; i--) {
      if (valid[i].role === 'assistant') return i;
    }
    return -1;
  })();

  const selected: Array<{ original: LegalMessage; content: string; tokens: number }> = [];
  let usedTokens = 0;
  let cutoffIndex = valid.length;

  for (let i = valid.length - 1; i >= 0; i--) {
    if (selected.length >= maxMessages) {
      break;
    }
    const msg = valid[i];
    const willHaveEarlier = i > 0;
    const effectiveLimit = willHaveEarlier
      ? Math.max(800, maxTokens - SUMMARY_RESERVE_TOKENS)
      : maxTokens;

    let text = msg.content.trim();
    let tokens = estimateTokens(text);
    const perMessageLimit =
      msg.role === 'assistant' && i === lastAssistantIdx
        ? Math.max(maxMessageTokens, Math.floor(effectiveLimit * 0.85))
        : maxMessageTokens;

    if (msg.role === 'assistant' && tokens > perMessageLimit) {
      text = condenseOversizedAssistantContent(text, perMessageLimit * 4);
      tokens = estimateTokens(text);
    } else if (msg.role === 'user' && tokens > maxMessageTokens) {
      text = `${text.slice(0, maxMessageTokens * 4).trimEnd()}\n[... truncated to context budget ...]`;
      tokens = estimateTokens(text);
    }

    if (selected.length > 0 && usedTokens + tokens > effectiveLimit) {
      break;
    }

    // Even if the single newest message alone exceeds effectiveLimit, include a condensed version
    if (selected.length === 0 && tokens > effectiveLimit) {
      text = condenseOversizedAssistantContent(text, effectiveLimit * 4);
      tokens = estimateTokens(text);
    }

    selected.unshift({ original: msg, content: text, tokens });
    usedTokens += tokens;
    cutoffIndex = i;
  }

  const earlierMessages = valid.slice(0, cutoffIndex);
  const rawConversation: LLMConversationMessage[] = [];

  if (earlierMessages.length > 0) {
    const summaryText = buildEarlierSummary(
      earlierMessages,
      SUMMARY_RESERVE_TOKENS * 4
    );
    rawConversation.push({ role: 'user', content: summaryText });
  }

  for (const item of selected) {
    rawConversation.push({
      role: item.original.role,
      content: item.content,
    });
  }

  const normalized = normalizeConversationAlternation(rawConversation);
  const estimatedTotalTokens = normalized.reduce(
    (sum, m) => sum + estimateTokens(m.content),
    0
  );

  return {
    messages: normalized,
    includedMessageCount: selected.length,
    summarizedEarlierCount: earlierMessages.length,
    estimatedTokens: estimatedTotalTokens,
    formattedForCli: formatConversationHistoryForCli(normalized),
    lastUserPrompt: lastUserMsg?.content,
    hasPriorWorkProduct,
  };
}
