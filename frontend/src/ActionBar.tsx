import Spinner from './Spinner'
import { styleLabels, type Job, type RewriteStyle } from './api'

const styles: RewriteStyle[] = ['simplify_for_kids', 'simplify_for_adults', 'paraphrase']

type Props = {
  // True once the policy is labeled; the actions wait for it.
  ready: boolean
  labeling: boolean
  busy: boolean
  selectedCount: number
  citing: boolean
  // True when the message box holds a policy that can be labeled now.
  canLabel: boolean
  // The style of the newest rewrite in the conversation, shown as pressed.
  lastStyle: RewriteStyle | null
  // The action whose job is running, and how far it has got.
  running: RewriteStyle | 'summary' | null
  progress: Job['progress']
  onRewrite: (style: RewriteStyle) => void
  onSummarize: () => void
  // Label the policy in the message box, the same as pressing send.
  onLabel: () => void
  onClearSelection: () => void
  onShowAll: () => void
}

// The line that says what a rewrite will take, and the actions above the message box, in the order they are used:
// label the policy first, then rewrite or summarize it.
function ActionBar(props: Props) {
  const { ready, labeling, busy, canLabel, selectedCount, citing, lastStyle, running, progress } = props
  const blocked = !ready || busy
  // Labeled, with no new policy waiting in the message box.
  const labelDone = ready && !canLabel && !labeling
  let hint: string
  if (!ready) hint = labeling ? 'Labeling the policy…' : 'Press Label Policy to label the policy in the message box. The other actions unlock once it is labeled.'
  else if (citing) hint = 'Showing the sentences that answer came from; the others are dimmed.'
  else if (selectedCount) {
    hint = `${selectedCount} ${selectedCount === 1 ? 'sentence' : 'sentences'} selected. A rewrite uses only ${selectedCount === 1 ? 'it' : 'those'}.`
  } else hint = 'Click sentences to rewrite only those (Shift-click selects a range). Otherwise the whole policy is used.'

  // The running action's button keeps its full colour while the others fade, with a spinner and the sections done.
  function working(action: RewriteStyle | 'summary') {
    if (running !== action) return null
    const count = progress && progress.total > 1 ? `${progress.completed}/${progress.total}` : null
    return (
      <>
        <Spinner />
        {count && <span className="action-count">{count}</span>}
        <span className="visually-hidden">, working{count ? `, ${progress?.completed} of ${progress?.total} sections done` : ''}</span>
      </>
    )
  }

  return (
    <div className="action-area">
      <div className="hint-row">
        <p className="hint">{hint}</p>
        {ready && citing && (
          <button className="button button-small button-pen" onClick={props.onShowAll} type="button">Show all sentences</button>
        )}
        {ready && !citing && selectedCount > 0 && (
          <button className="button button-small" onClick={props.onClearSelection} type="button">Clear selection</button>
        )}
      </div>
      <div aria-label="Actions" className="action-bar" role="group">
        <button
          className={`button action ${!ready && canLabel ? 'is-next' : ''} ${labeling ? 'is-running' : ''}`}
          disabled={!canLabel}
          onClick={props.onLabel}
          type="button"
        >
          Label Policy
          {labeling && (
            <>
              <Spinner />
              <span className="visually-hidden">, working</span>
            </>
          )}
          {labelDone && (
            <>
              <svg aria-hidden="true" className="action-done" fill="none" height="16" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2.2" viewBox="0 0 24 24" width="16">
                <path d="M4 12.5l5 5L20 6.5" />
              </svg>
              <span className="visually-hidden">, done</span>
            </>
          )}
        </button>
        {styles.map((style) => (
          <button
            aria-pressed={lastStyle === style}
            className={`button action ${lastStyle === style ? 'is-last' : ''} ${running === style ? 'is-running' : ''}`}
            disabled={blocked}
            key={style}
            onClick={() => props.onRewrite(style)}
            type="button"
          >
            {styleLabels[style]}
            {working(style)}
          </button>
        ))}
        <button className={`button action ${running === 'summary' ? 'is-running' : ''}`} disabled={blocked} onClick={props.onSummarize} type="button">
          Summarize Categories
          {working('summary')}
        </button>
      </div>
    </div>
  )
}

export default ActionBar
