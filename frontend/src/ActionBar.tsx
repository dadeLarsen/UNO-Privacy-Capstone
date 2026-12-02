import type { ReactNode } from 'react'
import Spinner from './Spinner'
import type { Job } from './api'
import { actionNames, scopeLabel, styles, type Style } from './conversation'

type Props = {
  // True once the policy is labeled; the actions wait for it.
  ready: boolean
  labeling: boolean
  // True when the policy and its saved answers were cleared after an hour without use.
  expired: boolean
  // True when the message box holds a policy that can be labeled now.
  canLabel: boolean
  // What the chat shows: the labeled policy, one action's chat, or the sentences behind a source link.
  showing: 'labeled' | 'cited' | Style | null
  // The selected sentences, in order.
  selected: number[]
  // The action whose job is running, and how far it has got.
  running: Style | null
  progress: Job['progress']
  // Whether pressing the action now would show a saved answer instead of running it.
  saved: (style: Style) => boolean
  onAsk: (style: Style) => void
  // Label the policy in the message box, the same as pressing send.
  onLabel: () => void
  onShowLabeled: () => void
  onClearSelection: () => void
}

function Check() {
  return (
    <svg aria-hidden="true" className="action-done" fill="none" height="16" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2.2" viewBox="0 0 24 24" width="16">
      <path d="M4 12.5l5 5L20 6.5" />
    </svg>
  )
}

// The line that says what an action will do, and the actions above the message box, in the order they are used:
// label the policy first, then rewrite or summarize it. Each action keeps a chat of its own, and its button shows it.
function ActionBar(props: Props) {
  const { ready, labeling, expired, canLabel, showing, selected, running, progress } = props
  // The first button labels a policy waiting in the message box; once one is labeled, it shows it again.
  const labels = canLabel || !ready
  let hint: ReactNode
  if (expired) hint = 'Nothing was used for an hour, so the policy and its saved answers were cleared. Send a policy to start again.'
  else if (!ready) hint = labeling ? 'Labeling the policy…' : 'Press Label Policy to label the policy in the message box. The other actions unlock once it is labeled.'
  else if (showing === 'cited') hint = 'Showing the sentences that answer came from; the others are dimmed.'
  else if (selected.length) {
    hint = (
      <>
        <strong>{scopeLabel(selected)} selected.</strong> A rewrite uses only {selected.length === 1 ? 'it' : 'those'}; a summary
        still covers the whole policy.
      </>
    )
  } else if (showing === 'labeled') hint = 'Click sentences, or a category on the left, to rewrite only those (Shift-click selects a range). Otherwise the whole policy is used.'
  else hint = 'Each action keeps its own chat. A check on a button means that answer is saved and comes back right away.'

  // The running action's button shows a spinner and the sections done.
  function working(style: Style) {
    if (running !== style) return null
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
        {ready && showing !== 'cited' && selected.length > 0 && (
          <button className="button button-small" onClick={props.onClearSelection} type="button">Clear selection</button>
        )}
      </div>
      <div aria-label="Actions" className="action-bar" role="group">
        <button
          aria-pressed={labels ? undefined : showing === 'labeled'}
          className={`button action ${labels && canLabel ? 'is-next' : ''} ${labeling ? 'is-running' : ''}`}
          disabled={labeling || (labels && !canLabel)}
          onClick={labels ? props.onLabel : props.onShowLabeled}
          type="button"
        >
          {labels ? 'Label Policy' : 'Labeled Policy'}
          {labeling && (
            <>
              <Spinner />
              <span className="visually-hidden">, working</span>
            </>
          )}
        </button>
        {styles.map((style) => (
          <button
            aria-pressed={showing === style}
            className={`button action ${running === style ? 'is-running' : ''}`}
            disabled={!ready}
            key={style}
            onClick={() => props.onAsk(style)}
            type="button"
          >
            {actionNames[style]}
            {working(style)}
            {ready && running !== style && props.saved(style) && (
              <>
                <Check />
                <span className="visually-hidden">, saved</span>
              </>
            )}
          </button>
        ))}
      </div>
    </div>
  )
}

export default ActionBar
