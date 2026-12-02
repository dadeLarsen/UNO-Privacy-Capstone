import { styleLabels, type Job, type RewriteStyle } from './api'
import { runsOf, styleActions } from './rewriteBlocks'

// Each action keeps a chat of its own: the rewrites in each style, and the category summaries.
export type Style = RewriteStyle | 'summary'

export const styles: Style[] = ['simplify_for_kids', 'simplify_for_adults', 'paraphrase', 'summary']

// Each action's name, as its button says it.
export const actionNames: Record<Style, string> = { ...styleLabels, summary: 'Summarize Categories' }

// What the chat shows: the labeled policy, or one action's chat.
// `first` is the labeled policy as it arrives, under the policy that was sent. `cited` is set when a source
// link led here, with the answer the link came from.
export type View =
  | { kind: 'labeled'; first: boolean; cited: { ids: number[]; entryId: number } | null }
  | { kind: 'style'; style: Style }

// One request in an action's chat and its answer.
// waiting: in line behind the job that is running. starting: asked of the API, with no job yet.
export type Entry = {
  id: number
  style: Style
  // The sentences it covers, or null for the whole policy.
  ids: number[] | null
  // The style and sentences together name a saved answer; asking for the same pair again shows it.
  key: string
  // Its place in its chat. Making it again gives it the last place, as the newest message.
  order: number
  status: 'waiting' | 'starting' | 'running' | 'done' | 'cancelled' | 'failed'
  job: Job | null
  error: string | null
  // The API no longer has the policy, so asking again needs the policy sent again.
  lost: boolean
}

// Saved answers last as long as the API keeps the policy: an hour after it was last used.
// The API's own limit is API_POLICY_TTL_SECONDS, 3600 unless it was changed.
export const SAVED_FOR_MS = 60 * 60 * 1000

export function keyOf(ids: number[] | null): string {
  return ids ? ids.join() : 'all'
}

// Sentences named from 1, as the labeled policy numbers them: "sentence 3", "sentences 3–4 and 6".
export function sentencesLabel(ids: number[]): string {
  const parts = runsOf(ids).map((run) => (run.length === 1 ? `${run[0] + 1}` : `${run[0] + 1}–${run[run.length - 1] + 1}`))
  const list = parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}` : parts[0]
  return `${ids.length === 1 ? 'sentence' : 'sentences'} ${list}`
}

export function scopeLabel(ids: number[] | null): string {
  if (!ids) return 'Whole policy'
  const label = sentencesLabel(ids)
  return label[0].toUpperCase() + label.slice(1)
}

// The request in the reader's words: "Simplify sentences 3–4 for kids".
export function requestText(style: Style, ids: number[] | null): string {
  if (style === 'summary') return 'Summarize the categories'
  const [verb, audience] = styleActions[style]
  return `${verb} ${ids ? sentencesLabel(ids) : 'the policy'}${audience}`
}

export function isActive(entry: Entry): boolean {
  return entry.status === 'waiting' || entry.status === 'starting' || entry.status === 'running'
}
