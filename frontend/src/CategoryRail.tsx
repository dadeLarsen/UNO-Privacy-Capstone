import type { CSSProperties } from 'react'
import type { Category, Sentence } from './api'

type Props = {
  // Empty until the API has answered.
  categories: Category[]
  // How many sentences each category has; empty until a policy is labeled.
  counts: Map<number, number>
  sentences: Sentence[] | null
  hidden: Set<number>
  highlighted: boolean
  // Hides or shows the category's highlight.
  onToggle: (id: number) => void
}

// The categories down the left. A category the policy has is a button that hides or shows its highlight;
// the rest are listed with their 0.
function CategoryRail({ categories, counts, sentences, hidden, highlighted, onToggle }: Props) {
  return (
    <aside aria-label="Categories" className="rail sheet">
      <h2>Categories</h2>
      <p className="rail-sub">{sentences ? 'Sentences found in this policy' : 'Counts appear once a policy is labeled'}</p>
      {categories.length === 0 && <p className="rail-loading">Loading the categories…</p>}
      <ul className="rail-list">
        {categories.map((category) => {
          const count = counts.get(category.id) ?? 0
          const shown = !hidden.has(category.id)
          const name = (
            <>
              <span
                className={`marker ${highlighted && shown && count > 0 ? 'is-on' : 'is-off'}`}
                style={{ '--c': category.color } as CSSProperties}
              >
                {category.display_name}
              </span>
              <span className="rail-count">{count}</span>
            </>
          )
          return (
            <li className={`rail-row ${count ? '' : 'is-zero'}`} key={category.id}>
              {count > 0 ? (
                <button
                  aria-label={`${category.display_name}, ${count} ${count === 1 ? 'sentence' : 'sentences'}, highlight ${shown ? 'shown' : 'hidden'}`}
                  aria-pressed={shown}
                  className="rail-toggle"
                  onClick={() => onToggle(category.id)}
                  title={category.definition}
                  type="button"
                >
                  {name}
                </button>
              ) : (
                <div className="rail-toggle" title={category.definition}>{name}</div>
              )}
            </li>
          )
        })}
      </ul>
    </aside>
  )
}

export default CategoryRail
