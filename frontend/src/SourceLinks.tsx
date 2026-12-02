import { Fragment } from 'react'
import { runLabel, runsOf } from './rewriteBlocks'

type Props = {
  ids: number[]
  // Dims every sentence but these, and brings the first of the run that was followed into view.
  onCite: (ids: number[], first: number) => void
}

// One link for each run of source sentences: "Source: sentences 2–4, sentence 7".
function SourceLinks({ ids, onCite }: Props) {
  if (!ids.length) return null
  return (
    <span className="source-links">
      {ids.length === 1 ? 'Source: ' : 'Sources: '}
      {runsOf(ids).map((run, index) => (
        <Fragment key={run[0]}>
          {index > 0 && ', '}
          <a
            href={`#sentence-${run[0] + 1}`}
            onClick={(event) => {
              event.preventDefault()
              onCite(ids, run[0])
            }}
          >
            {runLabel(run)}
          </a>
        </Fragment>
      ))}
    </span>
  )
}

export default SourceLinks
