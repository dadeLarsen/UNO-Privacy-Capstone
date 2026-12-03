import type { CSSProperties, ReactNode } from 'react'
import type { Category, Summary } from './api'
import SourceLinks from './SourceLinks'

type Props = {
  summaries: Summary[]
  categories: Map<number, Category>
  onCite: (ids: number[], first: number) => void
  // The line under the title: whether it is saved, and when it was made.
  meta?: ReactNode
  // Buttons on the title line, such as Make again.
  actions?: ReactNode
}

// The category summaries as one reply, each linked to the sentences it was drawn from.
function SummaryReply({ summaries, categories, onCite, meta, actions }: Props) {
  return (
    <div className="bubble bubble-ai">
      <div className="bubble-head">
        <p className="bubble-title">Category Summaries</p>
        {meta && <p className="bubble-meta">{meta}</p>}
        {actions && <div className="bubble-actions">{actions}</div>}
      </div>
      {summaries.length === 0 && <p className="rewrite-text">No category had sentences to summarize.</p>}
      {summaries.map((summary) => {
        const category = categories.get(summary.label_id)
        return (
          <div className="summary-item" key={summary.label_id}>
            <span
              className="marker summary-name is-on"
              style={category ? ({ '--c': category.color } as CSSProperties) : undefined}
            >
              {category?.display_name ?? summary.category}
            </span>
            <p className="rewrite-text">{summary.text}</p>
            <SourceLinks ids={summary.source_sentence_ids} onCite={onCite} />
          </div>
        )
      })}
    </div>
  )
}

export default SummaryReply
