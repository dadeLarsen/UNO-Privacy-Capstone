import type { Category, Sentence } from './api'
import { isActive, requestText, scopeLabel, type Entry } from './conversation'
import JobProgress from './JobProgress'
import RewriteReply from './RewriteReply'
import Spinner from './Spinner'
import SummaryReply from './SummaryReply'

type Props = {
  entry: Entry
  // True for a moment after the reader asked for this answer again and was shown it without a new run.
  found: boolean
  categories: Map<number, Category>
  highlighted: boolean
  onCite: (ids: number[], first: number) => void
  onCancel: () => void
  // Make again, Try again: run it once more as the newest message.
  onRedo: () => void
  // Take a request out of line before it starts.
  onDrop: () => void
  // The API has forgotten the policy, so it has to be sent again.
  onResend: () => void
  // How many characters of policy text these sentences hold.
  sourceLength: (ids: number[]) => number
  // The headings among these sentences, which a rewrite shows above its section.
  headings: (ids: number[]) => Sentence[]
}

// One request in an action's chat, and the answer to it in whatever state it is in.
function EntryReply({ entry, found, categories, highlighted, onCite, onCancel, onRedo, onDrop, onResend, sourceLength, headings }: Props) {
  const { job, status } = entry
  const done = status === 'done'
  // What the answer covers. The check on the action's button says it is saved.
  const meta = scopeLabel(entry.ids)
  const redo = (
    <button className="button button-mini" onClick={onRedo} type="button">
      {done ? 'Make again' : 'Try again'}
    </button>
  )
  const again = entry.lost ? (
    <button className="button button-mini button-pen" onClick={onResend} type="button">Label the policy again</button>
  ) : redo

  let reply
  if (status === 'waiting') {
    reply = (
      <div className="bubble bubble-ai bubble-working">
        <span>Next in line. The model runs one job at a time.</span>
        <button className="button button-small" onClick={onDrop} type="button">Don’t make it</button>
      </div>
    )
  } else if (status === 'starting' || (entry.style === 'summary' && status === 'running')) {
    reply = (
      <div className="bubble bubble-ai bubble-working" role="status">
        <Spinner />
        <span>{job?.progress?.message ?? (entry.style === 'summary' ? 'Summarizing each category…' : 'Starting the rewrite…')}</span>
        {job && <JobProgress progress={job.progress} />}
        {job && <button className="button button-small" onClick={onCancel} type="button">Cancel</button>}
      </div>
    )
  } else if (job && entry.style !== 'summary' && (status !== 'failed' || job.sections)) {
    // A rewrite keeps the sections it finished, also when a cancel or a failure ended it early.
    reply = (
      <RewriteReply
        actions={isActive(entry) ? undefined : again}
        headings={headings}
        job={job}
        meta={meta}
        onCancel={onCancel}
        onCite={onCite}
        sourceLength={sourceLength}
        style={entry.style}
      />
    )
  } else if (done && job?.result?.kind === 'summary') {
    reply = (
      <SummaryReply
        actions={redo}
        categories={categories}
        highlighted={highlighted}
        meta={meta}
        onCite={onCite}
        summaries={job.result.summaries}
      />
    )
  } else if (status === 'cancelled') {
    reply = (
      <div className="bubble bubble-ai">
        <p className="bubble-lead">Cancelled before it finished.</p>
        <div className="bubble-foot">{again}</div>
      </div>
    )
  } else {
    reply = (
      <div className="bubble bubble-ai bubble-error" role="alert">
        <p>{entry.error ?? job?.error?.message ?? 'It failed.'}</p>
        {again}
      </div>
    )
  }

  return (
    <div className="exchange">
      <div className="msg msg-user" id={`entry-${entry.id}`}>
        <span className="sender">You</span>
        <p className="bubble bubble-user">{requestText(entry.style, entry.ids)}</p>
      </div>
      <div className={`msg msg-ai ${found ? 'is-found' : ''}`}>
        <span className="sender">Classifier</span>
        {reply}
      </div>
    </div>
  )
}

export default EntryReply
