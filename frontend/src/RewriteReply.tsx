import { useState } from 'react'
import type { Job, RewriteStyle } from './api'
import JobProgress from './JobProgress'
import SourceLinks from './SourceLinks'
import Spinner from './Spinner'
import { blocksOf, isRunning, sharedWarnings, styleResultLabels } from './rewriteBlocks'

type Props = {
  style: RewriteStyle
  // The rewrite job as last polled; it stays after the job ends, with the sections it finished.
  job: Job
  onCite: (ids: number[], first: number) => void
  onCancel: () => void
}

// One rewrite as a reply: each finished section with links to its sentences, and the job's progress while it runs.
function RewriteReply({ style, job, onCite, onCancel }: Props) {
  // What the last copy did, beside its button: "Copied" for a moment, or why it failed.
  const [copyNote, setCopyNote] = useState('')
  const blocks = blocksOf(job)
  const written = blocks.flatMap((block) => (block.rewrite ? [block.rewrite] : []))
  const shared = sharedWarnings(written)
  const running = isRunning(job)
  const total = blocks.length
  const progress = job.progress

  async function copyRewrite() {
    try {
      await navigator.clipboard.writeText(written.map((rewrite) => rewrite.text).join('\n\n'))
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
      <p className="bubble-title">{styleResultLabels[style]}</p>
      {shared.length > 0 && (
        <ul className="warnings">
          {shared.map((warning) => <li key={warning}>{warning}</li>)}
        </ul>
      )}
      {blocks.map((block, index) =>
        block.rewrite ? (
          <div className="rewrite-section" key={block.ids.join()}>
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
        ) : running && index === (progress?.completed ?? 0) ? (
          <p className="rewrite-pending" key={block.ids.join()}>Rewriting this section…</p>
        ) : null,
      )}
      {running && (
        <div className="job-status" role="status">
          <Spinner />
          <span>{progress?.message ?? (total ? `Rewriting section 1 of ${total}…` : 'Starting the rewrite…')}</span>
          <JobProgress progress={progress} />
          <button className="button button-small" onClick={onCancel} type="button">Cancel</button>
        </div>
      )}
      {ending && <p className="job-ending" role={job.status === 'failed' ? 'alert' : undefined}>{ending}</p>}
      {!running && written.length > 0 && (
        <div className="bubble-foot">
          <span role="status">{copyNote}</span>
          <button className="button button-small button-pen" onClick={copyRewrite} type="button">Copy rewrite</button>
        </div>
      )}
    </div>
  )
}

export default RewriteReply
