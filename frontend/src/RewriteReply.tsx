import { useState, type ReactNode } from 'react'
import type { Job, RewriteStyle, Sentence } from './api'
import JobProgress from './JobProgress'
import SourceLinks from './SourceLinks'
import { blocksOf, isRunning, sharedWarnings, styleResultLabels } from './rewriteBlocks'

type Props = {
  style: RewriteStyle
  // The rewrite job as last polled; it stays after the job ends, with the sections it finished.
  job: Job
  onCite: (ids: number[], first: number) => void
  onCancel: () => void
  // The line under the title: what it covers, and whether it is saved.
  meta?: ReactNode
  // Buttons beside Copy rewrite on the title line once the job has ended, such as Make again.
  actions?: ReactNode
  // How many characters of policy text these sentences hold, to size the placeholder for a section.
  sourceLength: (ids: number[]) => number
  // The headings among these sentences. A rewrite leaves them as they are, so they stand above it.
  headings: (ids: number[]) => Sentence[]
}

// About how many characters of a rewrite fill one line of the bubble, and the most placeholder lines one
// section gets, so a long section does not fill the chat with grey.
const CHARACTERS_PER_LINE = 80
const MOST_LINES = 5

// The width of one placeholder line, in percent: full lines with a slight ragged edge and a shorter last line.
// A lone line is about as long as its text.
function lineWidth(index: number, count: number, length: number): number {
  if (count === 1) return Math.max(40, Math.min(100, (length / CHARACTERS_PER_LINE) * 100))
  return index === count - 1 ? 58 : 100 - (index % 2) * 4
}

// Faint lines where the section being rewritten will appear, about as long as its text will be.
function PendingLines({ length }: { length: number }) {
  const count = Math.min(MOST_LINES, Math.max(1, Math.round(length / CHARACTERS_PER_LINE)))
  return (
    <div aria-hidden="true" className="pending-lines">
      {Array.from({ length: count }, (_, index) => (
        <span key={index} style={{ width: `${lineWidth(index, count, length)}%` }} />
      ))}
    </div>
  )
}

// One rewrite as a reply: each finished section with links to its sentences, and the job's progress while it runs.
function RewriteReply({ style, job, onCite, onCancel, meta, actions, sourceLength, headings }: Props) {
  // What the last copy did, beside its button: "Copied" for a moment, or why it failed.
  const [copyNote, setCopyNote] = useState('')
  const blocks = blocksOf(job)
  const written = blocks.flatMap((block) => (block.rewrite ? [block.rewrite] : []))
  const shared = sharedWarnings(written)
  const running = isRunning(job)
  const total = blocks.length
  // The section being rewritten now: the first one without its rewrite.
  const current = running ? blocks.findIndex((block) => !block.rewrite) : -1
  const label = total > 1 ? `Rewriting section ${current + 1} of ${total}…` : 'Rewriting…'

  // Copies the rewrite as the reply shows it: each finished section under its headings, a blank line between them.
  async function copyRewrite() {
    const parts = blocks.flatMap((block) =>
      block.rewrite ? [...headings(block.ids).map((heading) => heading.text), block.rewrite.text] : [],
    )
    try {
      await navigator.clipboard.writeText(parts.join('\n\n'))
      setCopyNote('Copied')
      setTimeout(() => setCopyNote(''), 3000)
    } catch (cause: unknown) {
      setCopyNote(`Not copied: ${cause instanceof Error ? cause.message : String(cause)}`)
    }
  }

  let ending = ''
  if (job.status === 'cancelled') {
    ending = written.length ? `Cancelled after ${written.length} of ${total} sections.` : 'Cancelled before any section was finished.'
  } else if (job.status === 'failed') {
    const reason = job.error?.message ?? 'The rewrite failed.'
    ending = written.length ? `${reason} ${written.length} of ${total} sections were finished.` : reason
  }

  return (
    <div className="bubble bubble-ai bubble-rewrite">
      <div className="bubble-head">
        <p className="bubble-title">{styleResultLabels[style]}</p>
        {meta && <p className="bubble-meta">{meta}</p>}
        {!running && (written.length > 0 || actions) && (
          <div className="bubble-actions">
            <span className="copy-note" role="status">{copyNote}</span>
            {written.length > 0 && (
              <button className="button button-mini button-pen" onClick={copyRewrite} type="button">Copy rewrite</button>
            )}
            {actions}
          </div>
        )}
      </div>
      {shared.length > 0 && (
        <ul className="warnings">
          {shared.map((warning) => <li key={warning}>{warning}</li>)}
        </ul>
      )}
      {blocks.map((block, index) =>
        block.rewrite ? (
          <div className="rewrite-section" key={block.ids.join()}>
            {headings(block.ids).map((heading) => (
              <p className="rewrite-heading" key={heading.id}>{heading.text}</p>
            ))}
            <p className="rewrite-text">{block.rewrite.text}</p>
            <SourceLinks ids={block.ids} onCite={onCite} />
            {block.rewrite.warnings.some((warning) => !shared.includes(warning)) && (
              <ul className="warnings">
                {block.rewrite.warnings
                  .filter((warning) => !shared.includes(warning))
                  .map((warning) => <li key={warning}>{warning}</li>)}
              </ul>
            )}
          </div>
        ) : index === current ? (
          <PendingLines key={block.ids.join()} length={sourceLength(block.ids)} />
        ) : null,
      )}
      {running && (
        <div className="job-status" role="status">
          <span>{label}</span>
          <JobProgress progress={job.progress} />
          <button className="button button-small" onClick={onCancel} type="button">Cancel</button>
        </div>
      )}
      {ending && <p className="job-ending" role={job.status === 'failed' ? 'alert' : undefined}>{ending}</p>}
    </div>
  )
}

export default RewriteReply
