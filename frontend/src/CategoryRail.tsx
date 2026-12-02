import type { CSSProperties } from 'react'
import type { Category, Sentence } from './api'

type Props = {
  // Empty until the API has answered.
  categories: Category[]
  // How many sentences each category has; empty until a policy is labeled.
  counts: Map<number, number>
  sentences: Sentence[] | null
  highlighted: boolean
  // The selected sentences, which a rewrite uses in place of the whole policy.
  selected: Set<number>
  // Selects the category's sentences, or clears them when they are all selected already.
  onSelect: (id: number) => void
}

// The categories down the left. A category the policy has is a button that selects its sentences for the next
// rewrite, or clears them again; the rest are listed with their 0.
function CategoryRail({ categories, counts, sentences, highlighted, selected, onSelect }: Props) {
  return (
    <aside aria-label="Categories" className="rail sheet">
      <h2>Categories</h2>
      <p className="rail-sub">
        {sentences ? 'Click a category to select its sentences for the next rewrite.' : 'Counts appear once a policy is labeled'}
      </p>
      {categories.length === 0 && <p className="rail-loading">Loading the categories…</p>}
      <ul className="rail-list">
        {categories.map((category) => {
          const count = counts.get(category.id) ?? 0
          const ids = (sentences ?? []).filter((sentence) => sentence.label_id === category.id).map((sentence) => sentence.id)
          const picked = ids.filter((id) => selected.has(id)).length
          const pressed = ids.length > 0 && picked === ids.length ? true : picked > 0 ? 'mixed' : false
          const name = (
            <>
              <span
                className={`marker ${highlighted && count > 0 ? 'is-on' : 'is-off'}`}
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
                  aria-label={`Select the ${count} ${category.display_name} ${count === 1 ? 'sentence' : 'sentences'}`}
                  aria-pressed={pressed}
                  className="rail-toggle"
                  onClick={() => onSelect(category.id)}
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
