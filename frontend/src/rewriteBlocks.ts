import type { Job, Rewrite, RewriteStyle } from './api'

// One section of a rewrite: its sentences, and its rewrite once it has one.
export type Block = { ids: number[]; rewrite?: Rewrite }

// The sections of one rewrite job, in policy order. A job names all of its sections from its start, and
// carries the ones it finished in its result, also after a cancel or a failure ended it early.
export function blocksOf(job: Job): Block[] {
  const own = job.result?.kind === 'rewrite' ? job.result.rewrites : []
  if (!job.sections) return own.map((rewrite) => ({ ids: rewrite.source_sentence_ids, rewrite }))
  return job.sections.map((ids, index) => ({ ids, rewrite: own[index] }))
}

export function isRunning(job: Job): boolean {
  return job.status === 'queued' || job.status === 'running'
}

// A warning on every section, such as the note on the style prompt, shows once above them.
export function sharedWarnings(written: Rewrite[]): string[] {
  if (!written.length) return []
  return written[0].warnings.filter((warning) => written.every((item) => item.warnings.includes(warning)))
}

// Sentence IDs in runs that follow one another: 4, 5 and 9 give [[4, 5], [9]].
export function runsOf(ids: number[]): number[][] {
  const runs: number[][] = []
  for (const id of [...ids].sort((left, right) => left - right)) {
    const run = runs[runs.length - 1]
    if (run && id === run[run.length - 1] + 1) run.push(id)
    else runs.push([id])
  }
  return runs
}

// How a run reads on the page, numbered from 1: [4, 5, 6] gives "sentences 5–7".
export function runLabel(run: number[]): string {
  return run.length === 1 ? `sentence ${run[0] + 1}` : `sentences ${run[0] + 1}–${run[run.length - 1] + 1}`
}

// What the reply calls a finished rewrite in each style.
export const styleResultLabels: Record<RewriteStyle, string> = {
  paraphrase: 'Paraphrased',
  simplify_for_kids: 'Simplified for Kids',
  simplify_for_adults: 'Simplified for Adults',
}

// What the request says for each style, before and after what it rewrites: "Simplify the policy for kids".
export const styleActions: Record<RewriteStyle, [string, string]> = {
  paraphrase: ['Paraphrase', ''],
  simplify_for_kids: ['Simplify', ' for kids'],
  simplify_for_adults: ['Simplify', ' for adults'],
}
