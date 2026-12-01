import { useEffect, useRef, useState } from 'react'
import {
  ApiError,
  cancelJob,
  classify,
  createPolicy,
  getCategories,
  getJob,
  getResults,
  startRewrite,
  startSummaries,
  uploadPolicy,
  type AnalysisSnapshot,
  type Category,
  type Job,
  type RewriteStyle,
  type Summary,
} from './api'
import './App.css'
import unoLogo from './assets/uno-icon-brand.png'
import ActionBar from './ActionBar'
import CategoryRail from './CategoryRail'
import ClassifiedReply from './ClassifiedReply'
import Composer, { type Draft } from './Composer'
import JobProgress from './JobProgress'
import RewriteReply from './RewriteReply'
import Spinner from './Spinner'
import SummaryReply from './SummaryReply'
import Thread from './Thread'
import { blocksOf, isRunning, styleActions } from './rewriteBlocks'

const examplePolicy = `At BrightCart, your privacy is important to us. When you sign up, place an order, or contact our support team, we collect personal information such as your name, email address, shipping details, and payment method to process your requests and improve your shopping experience.

We may share certain information, such as your email address, with trusted third-party marketing partners who assist us in delivering personalized promotions. These partners are required to maintain confidentiality and are not permitted to use your data for other purposes.

You have the ability to manage your communication preferences at any time. To stop receiving promotional emails, simply click the unsubscribe link in any message or update your account settings.`

// How long the page waits before it asks again while a local service is still starting.
const RETRY_MS = 2000
// How often the page asks how a running job is doing.
const POLL_MS = 250

// One message in the conversation. A rewrite keeps its own job, because the API holds only the latest rewrite.
type Entry =
  | { id: number; kind: 'policy'; text: string; filename?: string }
  | { id: number; kind: 'classified' }
  | { id: number; kind: 'request'; text: string }
  | { id: number; kind: 'rewrite'; style: RewriteStyle; job: Job }
  | { id: number; kind: 'summary'; summaries: Summary[] }
  | { id: number; kind: 'error'; text: string; retry?: boolean }

type NewEntry = Entry extends infer E ? (E extends Entry ? Omit<E, 'id'> : never) : never

// What the working bubble says while the page waits: labeling, a service starting, or a summary running.
type Working = { message: string; job?: Job }

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

function reducedMotion(): boolean {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
}

// The local service that a failed request has to wait for, or null when the failure has another cause.
function startingService(cause: unknown): string | null {
  // The model service opens its port once its classifier has loaded. Until then the API answers with this code.
  if (cause instanceof ApiError) return cause.code === 'model_service_unavailable' ? 'the model service' : null
  // fetch rejects with a TypeError when nothing answers at the API's address.
  return cause instanceof TypeError ? 'the API' : null
}

function App() {
  const [categories, setCategories] = useState<Category[]>([])
  const [draft, setDraft] = useState<Draft>({ text: examplePolicy })
  const [log, setLog] = useState<Entry[]>([])
  const [policyId, setPolicyId] = useState<string | null>(null)
  const [snapshot, setSnapshot] = useState<AnalysisSnapshot | null>(null)
  const [hidden, setHidden] = useState<Set<number>>(() => new Set())
  const [selected, setSelected] = useState<Set<number>>(() => new Set())
  const [highlighted, setHighlighted] = useState(true)
  // The sources of the link followed last; the other sentences dim until the reader moves on.
  const [cited, setCited] = useState<number[] | null>(null)
  const [working, setWorking] = useState<Working | null>(null)
  const [activeJob, setActiveJob] = useState<Job | null>(null)
  // The action whose job is running, so its button can show the work in progress.
  const [runningAction, setRunningAction] = useState<RewriteStyle | 'summary' | null>(null)
  // Bumped when the reader acts, so the thread follows to the newest message.
  const [follow, setFollow] = useState(0)
  // Counts the conversations the page has held. A request compares it with the count at its start, and
  // stops writing to the page once another conversation has begun.
  const generation = useRef(0)
  const activeJobRef = useRef<Job | null>(null)
  // The sentence last clicked or keyed, where a Shift range starts.
  const anchor = useRef<number | null>(null)
  const nextId = useRef(1)
  // The policy sent last, which Try again sends again.
  const lastSource = useRef<Draft>({ text: examplePolicy })

  const sentences = snapshot?.classification?.sentences ?? null
  const busy = working !== null || activeJob !== null
  const labeling = working !== null && !sentences

  // Show the category names as soon as the API answers, retrying while it starts.
  useEffect(() => {
    let current = true
    void (async () => {
      for (;;) {
        try {
          const list = await getCategories()
          if (current) setCategories(list.categories)
          return
        } catch {
          if (!current) return
          await sleep(RETRY_MS)
          if (!current) return
        }
      }
    })()
    return () => {
      current = false
    }
  }, [])

  function push(entry: NewEntry): number {
    const id = nextId.current++
    setLog((current) => [...current, { ...entry, id } as Entry])
    return id
  }

  function setActive(job: Job | null) {
    activeJobRef.current = job
    setActiveJob(job)
  }

  // End the conversation: drop its messages and results, and stop a job it left running.
  function clearConversation() {
    generation.current += 1
    anchor.current = null
    const running = activeJobRef.current
    // The cancel fails when the job has ended already, which is as good.
    if (running) cancelJob(running.id).catch(() => undefined)
    setActive(null)
    setRunningAction(null)
    setLog([])
    setPolicyId(null)
    setSnapshot(null)
    setSelected(new Set())
    setCited(null)
    setWorking(null)
  }

  // The presenter's reset: a clean page with the example policy waiting in the message box.
  function resetDemo() {
    clearConversation()
    setHidden(new Set())
    setHighlighted(true)
    setDraft({ text: examplePolicy })
    setFollow((count) => count + 1)
  }

  // Send a policy to be labeled. Each policy starts a conversation of its own.
  async function send(source: Draft = draft) {
    if (!source.file && !source.text.trim()) return
    clearConversation()
    const mine = generation.current
    lastSource.current = source
    setDraft({ text: '' })
    push({ kind: 'policy', text: source.text, filename: source.file?.name })
    setWorking({ message: 'Labeling each sentence…' })
    setFollow((count) => count + 1)
    let id: string | undefined
    for (;;) {
      try {
        const list = await getCategories()
        if (mine !== generation.current) return
        setCategories(list.categories)
        setWorking({ message: 'Labeling each sentence…' })
        id ??= (source.file ? await uploadPolicy(source.file) : await createPolicy(source.text)).id
        await classify(id)
        const results = await getResults(id)
        if (mine !== generation.current) return
        setPolicyId(id)
        setSnapshot(results)
        setWorking(null)
        push({ kind: 'classified' })
        return
      } catch (cause: unknown) {
        if (mine !== generation.current) return
        const service = startingService(cause)
        if (!service) {
          setWorking(null)
          push({ kind: 'error', text: messageOf(cause), retry: true })
          return
        }
        setWorking({ message: `Waiting for ${service} to start…` })
        await sleep(RETRY_MS)
        if (mine !== generation.current) return
      }
    }
  }

  function showFailure(cause: unknown) {
    if (cause instanceof ApiError && cause.code === 'not_found') {
      push({
        kind: 'error',
        text:
          'The API no longer had this policy in memory. It clears a policy after an hour without use, and when it ' +
          'restarts. Send the policy again to keep going.',
        retry: true,
      })
      return
    }
    push({ kind: 'error', text: messageOf(cause) })
  }

  // Follow a job to its end. A rewrite updates its own message as sections finish; a summary answers at the end.
  async function pollJob(jobId: string, id: string, mine: number, entryId?: number) {
    for (;;) {
      const job = await getJob(jobId)
      if (mine !== generation.current) {
        // The page holds another conversation now, so this job would only keep the model service busy.
        cancelJob(jobId).catch(() => undefined)
        return
      }
      if (entryId !== undefined) {
        setLog((current) => current.map((entry) => (entry.id === entryId && entry.kind === 'rewrite' ? { ...entry, job } : entry)))
      }
      if (isRunning(job)) {
        setActive(job)
        if (entryId === undefined) setWorking({ message: job.progress?.message ?? 'Summarizing each category…', job })
        await sleep(POLL_MS)
        continue
      }
      const results = await getResults(id)
      if (mine !== generation.current) return
      setActive(null)
      setSnapshot(results)
      setWorking(null)
      if (job.kind === 'summary') {
        if (job.status === 'succeeded') {
          push({ kind: 'summary', summaries: job.result?.kind === 'summary' ? job.result.summaries : results.summaries })
        } else {
          push({ kind: 'error', text: job.status === 'cancelled' ? 'Summary cancelled.' : job.error?.message ?? 'The summary failed.' })
        }
      }
      return
    }
  }

  // Ask for a rewrite or the summaries: the request appears as the reader's message, then the reply follows.
  async function runJob(request: string, start: (id: string) => Promise<Job>, style?: RewriteStyle) {
    if (!policyId || busy) return
    const mine = generation.current
    const id = policyId
    setCited(null)
    push({ kind: 'request', text: request })
    setRunningAction(style ?? 'summary')
    setWorking({ message: style ? 'Starting the rewrite…' : 'Summarizing each category…' })
    setFollow((count) => count + 1)
    try {
      const job = await start(id)
      if (mine !== generation.current) return
      setActive(job)
      let entryId: number | undefined
      if (style) {
        setWorking(null)
        entryId = push({ kind: 'rewrite', style, job })
      }
      await pollJob(job.id, id, mine, entryId)
    } catch (cause: unknown) {
      if (mine === generation.current) {
        setActive(null)
        setWorking(null)
        showFailure(cause)
      }
    } finally {
      if (mine === generation.current) setRunningAction(null)
    }
  }

  function rewrite(style: RewriteStyle) {
    const ids = selected.size ? [...selected].sort((left, right) => left - right) : undefined
    const [verb, audience] = styleActions[style]
    const target = !ids ? 'the policy' : ids.length === 1 ? 'this sentence' : `these ${ids.length} sentences`
    void runJob(`${verb} ${target}${audience}`, (id) => startRewrite(id, style, ids), style)
  }

  function summarize() {
    void runJob('Summarize the categories', (id) => startSummaries(id))
  }

  async function cancelActiveJob() {
    const job = activeJobRef.current
    if (!job) return
    try {
      // The poll that follows sees the cancelled job and says how far it got.
      await cancelJob(job.id)
    } catch (cause: unknown) {
      push({ kind: 'error', text: messageOf(cause) })
    }
  }

  // A click or a key on a sentence. With Shift it selects every sentence from the last one picked to this one.
  function pickSentence(id: number, range: boolean) {
    const from = range ? anchor.current : null
    anchor.current = id
    setCited(null)
    setSelected((current) => {
      const next = new Set(current)
      if (from !== null) {
        for (const sentence of sentences ?? []) {
          if (sentence.id >= Math.min(from, id) && sentence.id <= Math.max(from, id)) next.add(sentence.id)
        }
      } else if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  // A click on a category hides or shows its highlight.
  function toggleCategory(categoryId: number) {
    setHidden((current) => {
      const next = new Set(current)
      if (next.has(categoryId)) next.delete(categoryId)
      else next.add(categoryId)
      return next
    })
  }

  // A source link: dim every other sentence and bring the first source of the followed run into view.
  function cite(ids: number[], first: number) {
    setCited(ids)
    requestAnimationFrame(() => {
      const target = document.getElementById(`sentence-${first + 1}`)
      target?.scrollIntoView({ block: 'center', behavior: reducedMotion() ? 'auto' : 'smooth' })
      target?.focus({ preventScroll: true })
    })
  }

  const categoryMap = new Map(categories.map((category) => [category.id, category]))
  const counts = new Map(snapshot?.classification?.counts.map((count) => [count.label_id, count.count]) ?? [])
  const rewrites = log.filter((entry) => entry.kind === 'rewrite')
  const lastStyle = rewrites.length ? rewrites[rewrites.length - 1].style : null
  // Changes whenever the thread gains content, so it can keep to the newest message.
  const version =
    log
      .map((entry) =>
        entry.kind === 'rewrite'
          ? `${entry.id}:${blocksOf(entry.job).filter((block) => block.rewrite).length}:${entry.job.status}`
          : String(entry.id),
      )
      .join() + (working ? `|${working.message}` : '')

  return (
    <div
      className="app"
      onKeyDown={(event) => {
        if (event.key === 'Escape') setCited(null)
      }}
    >
      <CategoryRail
        categories={categories}
        counts={counts}
        hidden={hidden}
        highlighted={highlighted}
        onToggle={toggleCategory}
        sentences={sentences}
      />

      <main className="chat sheet">
        <header className="chat-header">
          <h1>Privacy Policy Text Classifier Using LLM</h1>
          <img alt="University of Nebraska Omaha" className="header-logo" height="489" src={unoLogo} width="500" />
          <button className="reset-button" onClick={resetDemo} title="Clear the chat and load the BrightCart example policy" type="button">
            <svg aria-hidden="true" fill="none" height="16" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" viewBox="0 0 24 24" width="16">
              <path d="M3 12a9 9 0 1 0 3-6.7" />
              <path d="M3 3v6h6" />
            </svg>
            Reset demo
          </button>
        </header>

        <Thread follow={follow} version={version}>
          {log.length === 0 && !working && (
            <div className="empty-state">
              <p className="empty-title">Ready for a policy</p>
              <p>
                {draft.text.trim()
                  ? 'The policy is in the message box. Press Label Policy and each sentence comes back labeled with its category.'
                  : 'Paste a privacy policy into the message box, or open a .txt file, then press Label Policy.'}
              </p>
            </div>
          )}

          {log.map((entry) => {
            switch (entry.kind) {
              case 'policy':
                return (
                  <div className="msg msg-user" key={entry.id}>
                    <span className="sender">You</span>
                    <div className="bubble bubble-user bubble-policy">
                      {entry.filename && <span className="file-chip">{entry.filename}</span>}
                      {entry.text}
                    </div>
                  </div>
                )
              case 'request':
                return (
                  <div className="msg msg-user" key={entry.id}>
                    <span className="sender">You</span>
                    <p className="bubble bubble-user">{entry.text}</p>
                  </div>
                )
              case 'classified':
                return sentences ? (
                  <div className="msg msg-ai msg-wide" key={entry.id}>
                    <span className="sender">Classifier</span>
                    <ClassifiedReply
                      categories={categoryMap}
                      cited={cited}
                      hidden={hidden}
                      highlighted={highlighted}
                      onHighlight={setHighlighted}
                      onPick={pickSentence}
                      selected={selected}
                      sentences={sentences}
                    />
                  </div>
                ) : null
              case 'rewrite':
                return (
                  <div className="msg msg-ai" key={entry.id}>
                    <span className="sender">Classifier</span>
                    <RewriteReply job={entry.job} onCancel={cancelActiveJob} onCite={cite} style={entry.style} />
                  </div>
                )
              case 'summary':
                return (
                  <div className="msg msg-ai" key={entry.id}>
                    <span className="sender">Classifier</span>
                    <SummaryReply
                      categories={categoryMap}
                      hidden={hidden}
                      highlighted={highlighted}
                      onCite={cite}
                      summaries={entry.summaries}
                    />
                  </div>
                )
              case 'error':
                return (
                  <div className="msg msg-ai" key={entry.id}>
                    <span className="sender">Classifier</span>
                    <div className="bubble bubble-ai bubble-error" role="alert">
                      <p>{entry.text}</p>
                      {entry.retry && (
                        <button className="button button-small" disabled={busy} onClick={() => void send(lastSource.current)} type="button">
                          Try again
                        </button>
                      )}
                    </div>
                  </div>
                )
            }
          })}

          {working && (
            <div className="msg msg-ai">
              <span className="sender">Classifier</span>
              <div className="bubble bubble-ai bubble-working" role="status">
                <Spinner />
                <span>{working.message}</span>
                {working.job && <JobProgress progress={working.job.progress} />}
                {working.job && (
                  <button className="button button-small" onClick={cancelActiveJob} type="button">Cancel</button>
                )}
              </div>
            </div>
          )}
        </Thread>

        <div className="chat-foot">
          <ActionBar
            busy={busy}
            canLabel={!busy && (draft.file !== undefined || draft.text.trim().length > 0)}
            citing={cited !== null}
            labeling={labeling}
            lastStyle={lastStyle}
            progress={activeJob?.progress ?? null}
            running={runningAction}
            onClearSelection={() => setSelected(new Set())}
            onLabel={() => void send()}
            onRewrite={rewrite}
            onShowAll={() => setCited(null)}
            onSummarize={summarize}
            ready={sentences !== null}
            selectedCount={selected.size}
          />
          <Composer
            busy={busy}
            draft={draft}
            onChange={setDraft}
            onFileError={(message) => push({ kind: 'error', text: `The file could not be opened: ${message}` })}
            onSend={() => void send()}
          />
        </div>
      </main>
    </div>
  )
}

export default App
