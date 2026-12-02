import type { Job } from './api'

// A running job's hairline. With several sections it fills one section at a time. A single section gives no
// progress until it is done, so a short segment glides along the line instead of it sitting empty.
function JobProgress({ progress }: { progress: Job['progress'] }) {
  const total = progress?.total ?? 0
  const completed = progress?.completed ?? 0
  if (total > 1) {
    return (
      <span aria-label="Sections rewritten" aria-valuemax={total} aria-valuemin={0} aria-valuenow={completed} className="hairline" role="progressbar">
        <span style={{ width: `${(completed / total) * 100}%` }} />
      </span>
    )
  }
  return (
    <span aria-label="Working" className="hairline is-flowing" role="progressbar">
      <span />
    </span>
  )
}

export default JobProgress
