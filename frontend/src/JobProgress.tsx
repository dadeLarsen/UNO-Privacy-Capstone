import type { Job } from './api'

// A running job's bar. With several sections it fills one section at a time. A single section gives no
// progress until it is done, so the bar shows the browser's moving "working" state instead of sitting at 0.
function JobProgress({ progress }: { progress: Job['progress'] }) {
  const total = progress?.total ?? 0
  if (total > 1) return <progress max={total} value={progress?.completed ?? 0} />
  return <progress aria-label="Working" />
}

export default JobProgress
