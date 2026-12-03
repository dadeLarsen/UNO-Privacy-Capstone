import type { CSSProperties, ReactNode } from 'react'
import type { Category, Sentence } from './api'

type Props = {
  sentences: Sentence[]
  categories: Map<number, Category>
  highlighted: boolean
  // Shows or hides every category's highlight.
  onHighlight: (highlighted: boolean) => void
  selected: Set<number>
  // The sources of the link followed last; every other sentence dims. Null shows them all.
  cited: number[] | null
  // A click or a key on a sentence; `range` is true when Shift was held.
  onPick: (id: number, range: boolean) => void
  // Shown above the sentences in place of the usual first line, such as the way back after a source link.
  lead?: ReactNode
}

// The labeled policy: each sentence highlighted in its category's colour, its category named on the right.
function ClassifiedReply({ sentences, categories, highlighted, onHighlight, selected, cited, onPick, lead }: Props) {
  const found = new Set(sentences.flatMap((sentence) => (sentence.label_id === null ? [] : [sentence.label_id])))
  const failed = sentences.filter((sentence) => sentence.error).length
  return (
    <div className="bubble bubble-ai bubble-wide">
      {lead ?? (
        <div className="bubble-lead lead-row">
          <p>
            I labeled your policy’s {sentences.length} {sentences.length === 1 ? 'sentence' : 'sentences'}. They fall
            into {found.size} of the {categories.size} categories.
            {failed > 0 && ` ${failed} could not be labeled; each says why.`}
          </p>
          <button
            aria-pressed={highlighted}
            className="button button-small button-pen highlight-toggle"
            onClick={() => onHighlight(!highlighted)}
            type="button"
          >
            {highlighted ? 'Highlights on' : 'Highlights off'}
          </button>
        </div>
      )}
      <div aria-label="Labeled sentences" className="sentence-list" role="group">
        {sentences.map((sentence) => {
          const category = sentence.label_id === null ? undefined : categories.get(sentence.label_id)
          const lit = highlighted && category !== undefined
          const isSelected = selected.has(sentence.id)
          const dimmed = cited !== null && !cited.includes(sentence.id)
          return (
            <button
              aria-pressed={isSelected}
              className={`sentence ${sentence.heading ? 'is-heading' : ''} ${isSelected ? 'is-selected' : ''} ${dimmed ? 'is-dimmed' : ''}`}
              id={`sentence-${sentence.id + 1}`}
              key={sentence.id}
              onClick={(event) => onPick(sentence.id, event.shiftKey)}
              onMouseDown={(event) => {
                // A Shift-click would also stretch the browser's text selection across the sentences.
                if (event.shiftKey) event.preventDefault()
              }}
              style={category ? ({ '--c': category.color } as CSSProperties) : undefined}
              type="button"
            >
              <span className="sentence-num">{String(sentence.id + 1).padStart(2, '0')}</span>
              <span className="sentence-text">
                <span className={lit ? 'marker is-on' : undefined}>{sentence.text}</span>
                {sentence.error && <span className="sentence-error">{sentence.error}</span>}
              </span>
              <span className="sentence-tag">
                {category ? (
                  <>
                    <span aria-hidden="true" className="swatch" />
                    {category.display_name}
                  </>
                ) : (
                  'Not labeled'
                )}
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}

export default ClassifiedReply
