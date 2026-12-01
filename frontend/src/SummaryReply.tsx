import type { CSSProperties } from 'react'
import type { Category, Summary } from './api'
import SourceLinks from './SourceLinks'

type Props = {
  summaries: Summary[]
  categories: Map<number, Category>
  hidden: Set<number>
  highlighted: boolean
  onCite: (ids: number[], first: number) => void
}

// The category summaries as one reply, each linked to the sentences it was drawn from.
function SummaryReply({ summaries, categories, hidden, highlighted, onCite }: Props) {
  return (
    <div className="bubble bubble-ai">
      <p className="bubble-title">Category summaries</p>
      {summaries.length === 0 && <p className="rewrite-text">No category had sentences to summarize.</p>}
      {summaries.map((summary) => {
        const category = categories.get(summary.label_id)
        const lit = highlighted && !hidden.has(summary.label_id)
        return (
          <div className="summary-item" key={summary.label_id}>
            <span
              className={`marker summary-name ${lit ? 'is-on' : 'is-off'}`}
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
