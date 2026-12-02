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
  type Sentence,
} from './api'
import './App.css'
import unoLogo from './assets/uno-icon-brand.png'
import ActionBar from './ActionBar'
import CategoryRail from './CategoryRail'
import ClassifiedReply from './ClassifiedReply'
import Composer, { type Draft } from './Composer'
import EntryReply from './EntryReply'
import Spinner from './Spinner'
import Thread, { type Follow, type Place, type Target } from './Thread'
import {
  actionNames,
  keyOf,
  SAVED_FOR_MS,
  type Entry,
  type Style,
  type View,
} from './conversation'
import { blocksOf, isRunning } from './rewriteBlocks'

const examplePolicy = `At BrightCart, your privacy is important to us. When you sign up, place an order, or contact our support team, we collect personal information such as your name, email address, shipping details, and payment method to process your requests and improve your shopping experience.

We may share certain information, such as your email address, with trusted third-party marketing partners who assist us in delivering personalized promotions. These partners are required to maintain confidentiality and are not permitted to use your data for other purposes.

You have the ability to manage your communication preferences at any time. To stop receiving promotional emails, simply click the unsubscribe link in any message or update your account settings.`

// How long the page waits before it asks again while a local service is still starting.
const RETRY_MS = 2000
// How often the page asks how a running job is doing.
const POLL_MS = 250
// How long an answer asked for again stays marked as shown without a new run.
const FOUND_MS = 4000

const LOST_TEXT =
  'The API no longer had this policy in memory. It clears a policy after an hour without use, and when it ' +
  'restarts. Label the policy again to keep going.'

// The policy that was sent, and how its labeling is going.
type Intro = { text: string; filename?: string; status: 'working' | 'error' | 'done'; message: string }

// A request waiting for the model. The model runs one job at a time, so the page sends them one by one.
type Queued = { entryId: number; style: Style; ids: number[] | null }

const firstView: View = { kind: 'labeled', cited: null }

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

// The time now, for the idle clock. Only handlers and timers read it.
function clock(): number {
  return Date.now()
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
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
  const [intro, setIntro] = useState<Intro | null>(null)
  const [snapshot, setSnapshot] = useState<AnalysisSnapshot | null>(null)
  // Every request in every action's chat. Each chat shows its own, in `order`.
  const [entries, setEntries] = useState<Entry[]>([])
  const [view, setView] = useState<View>(firstView)
  const [selected, setSelected] = useState<Set<number>>(() => new Set())
  const [highlighted, setHighlighted] = useState(true)
  // The action whose job is running, and how far it has got, for its button.
  const [running, setRunning] = useState<{ style: Style; progress: Job['progress'] } | null>(null)
  // A saved answer the reader asked for again, marked for a moment.
  const [found, setFound] = useState<number | null>(null)
  // True once the policy and its saved answers were cleared after an hour without use.
  const [expired, setExpired] = useState(false)
  // A problem with a file opened into the message box.
  const [notice, setNotice] = useState<string | null>(null)
  const [follow, setFollow] = useState<Follow>({ count: 0, smooth: true })
  const [target, setTarget] = useState<Target | null>(null)

  // Counts the conversations the page has held. A request compares it with the count at its start, and
  // stops writing to the page once another conversation has begun.
  const generation = useRef(0)
  // The labeled policy's ID at the API, once it has one.
  const policyId = useRef<string | null>(null)
  const queue = useRef<Queued[]>([])
  // The request the model is working on, with its job once the API has started one.
  const current = useRef<{ entryId: number; jobId: string | null } | null>(null)
  // When the reader last did something with the policy, as a Date.now() reading.
  const lastUsed = useRef(0)
  const foundTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  // The sentence last clicked or keyed, where a Shift range starts.
  const anchor = useRef<number | null>(null)
  const nextId = useRef(1)
  const nextOrder = useRef(1)
  // The policy sent last, which Try again sends again.
  const lastSource = useRef<Draft>({ text: examplePolicy })
  // Where the reader left each chat, so switching back returns there. The thread writes it as the reader scrolls,
  // and a new policy starts every chat afresh.
  const places = useRef(new Map<string, Place>())

  const sentences = snapshot?.classification?.sentences ?? null
  const ready = sentences !== null
  const labeling = intro?.status === 'working'
  const picked = [...selected].sort((left, right) => left - right)

  // Show the category names as soon as the API answers, retrying while it starts.
  useEffect(() => {
    let live = true
    void (async () => {
      for (;;) {
        try {
          const list = await getCategories()
          if (live) setCategories(list.categories)
          return
        } catch {
          if (!live) return
          await sleep(RETRY_MS)
          if (!live) return
        }
      }
    })()
    return () => {
      live = false
    }
  }, [])

  // Closing or reloading the page stops the job it was running. Otherwise the model would keep working on it,
  // and the next policy's labeling would wait behind it.
  useEffect(() => {
    function leave() {
      const jobId = current.current?.jobId
      if (jobId) cancelJob(jobId, true).catch(() => undefined)
    }
    window.addEventListener('pagehide', leave)
    return () => window.removeEventListener('pagehide', leave)
  }, [])

  function touch() {
    lastUsed.current = clock()
  }

  // Follow to the newest message: after the reader asks for something, or when another chat is shown.
  function followBottom(smooth: boolean) {
    setFollow((last) => ({ count: last.count + 1, smooth }))
  }

  // Bring one message or sentence into view instead of the bottom, or return to where the reader left its chat.
  function aim(id: string, block: Target['block'], smooth: boolean, options: Pick<Target, 'focus' | 'place' | 'bottom'> = {}) {
    // An answer in a chat has newer messages under it; the labeled policy is a page read from the top.
    const jump = id.startsWith('entry-')
    setTarget((last) => ({ count: (last?.count ?? 0) + 1, id, block, smooth, jump, ...options }))
  }

  function patch(entryId: number, changes: Partial<Entry>) {
    setEntries((list) => list.map((entry) => (entry.id === entryId ? { ...entry, ...changes } : entry)))
  }

  // End the conversation: drop its messages and saved answers, and stop the job it left running.
  function clearConversation() {
    generation.current += 1
    anchor.current = null
    // The cancel fails when the job has ended already, which is as good.
    const jobId = current.current?.jobId
    if (jobId) cancelJob(jobId).catch(() => undefined)
    current.current = null
    queue.current = []
    policyId.current = null
    places.current.clear()
    setEntries([])
    setSnapshot(null)
    setIntro(null)
    setView(firstView)
    setSelected(new Set())
    setRunning(null)
    setFound(null)
    setExpired(false)
    setNotice(null)
  }

  // Saved answers last an hour after the policy was last used, as the policy does at the API. The check runs
  // every half minute, and when the page comes back into view after the computer slept.
  useEffect(() => {
    function tick() {
      if (policyId.current && !current.current && clock() - lastUsed.current >= SAVED_FOR_MS) {
        clearConversation()
        setExpired(true)
      }
    }
    const timer = setInterval(tick, 30_000)
    document.addEventListener('visibilitychange', tick)
    return () => {
      clearInterval(timer)
      document.removeEventListener('visibilitychange', tick)
    }
  }, [])

  // The presenter's reset: a clean page with the example policy waiting in the message box.
  function resetDemo() {
    clearConversation()
    setHighlighted(true)
    setDraft({ text: examplePolicy })
    followBottom(false)
  }

  // Send a policy to be labeled. Each policy starts a conversation of its own.
  async function send(source: Draft = draft) {
    if (!source.file && !source.text.trim()) return
    clearConversation()
    const mine = generation.current
    lastSource.current = source
    touch()
    setDraft({ text: '' })
    setIntro({ text: source.text, filename: source.file?.name, status: 'working', message: 'Labeling each sentence…' })
    followBottom(true)
    let id: string | undefined
    for (;;) {
      try {
        const list = await getCategories()
        if (mine !== generation.current) return
        setCategories(list.categories)
        setIntro((last) => last && { ...last, message: 'Labeling each sentence…' })
        id ??= (source.file ? await uploadPolicy(source.file) : await createPolicy(source.text)).id
        await classify(id)
        const results = await getResults(id)
        if (mine !== generation.current) return
        policyId.current = id
        touch()
        setSnapshot(results)
        setIntro((last) => last && { ...last, status: 'done' })
        return
      } catch (cause: unknown) {
        if (mine !== generation.current) return
        const service = startingService(cause)
        if (!service) {
          setIntro((last) => last && { ...last, status: 'error', message: messageOf(cause) })
          return
        }
        setIntro((last) => last && { ...last, message: `Waiting for ${service} to start…` })
        await sleep(RETRY_MS)
        if (mine !== generation.current) return
      }
    }
  }

  function enqueue(item: Queued) {
    queue.current.push(item)
    pump()
  }

  // Start the next request in line, unless the model is busy with one.
  function pump() {
    if (current.current || !policyId.current) return
    const item = queue.current.shift()
    if (!item) return
    current.current = { entryId: item.entryId, jobId: null }
    void run(item, policyId.current, generation.current)
  }

  // Run one request to its end. A rewrite's message fills in as sections finish; a summary answers at the end.
  async function run(item: Queued, policy: string, mine: number) {
    patch(item.entryId, { status: 'starting' })
    setRunning({ style: item.style, progress: null })
    try {
      const job =
        item.style === 'summary' ? await startSummaries(policy) : await startRewrite(policy, item.style, item.ids ?? undefined)
      if (mine !== generation.current) {
        // The page holds another conversation now, so this job would only keep the model busy.
        cancelJob(job.id).catch(() => undefined)
        return
      }
      if (current.current) current.current.jobId = job.id
      patch(item.entryId, { status: 'running', job })
      for (;;) {
        await sleep(POLL_MS)
        const polled = await getJob(job.id)
        if (mine !== generation.current) {
          cancelJob(job.id).catch(() => undefined)
          return
        }
        // A job being followed is use of its policy, as it is at the API, so a long line cannot expire.
        touch()
        if (isRunning(polled)) {
          patch(item.entryId, { job: polled })
          setRunning({ style: item.style, progress: polled.progress })
          continue
        }
        patch(item.entryId, {
          job: polled,
          status: polled.status === 'succeeded' ? 'done' : polled.status === 'cancelled' ? 'cancelled' : 'failed',
          error: polled.error?.message ?? null,
        })
        return
      }
    } catch (cause: unknown) {
      if (mine !== generation.current) return
      const lost = cause instanceof ApiError && cause.code === 'not_found'
      patch(item.entryId, { status: 'failed', error: lost ? LOST_TEXT : messageOf(cause), lost })
    } finally {
      if (mine === generation.current) {
        current.current = null
        setRunning(null)
        pump()
      }
    }
  }

  // Put a request back in line as the newest message of its chat: Make again, Try again.
  function requeue(entry: Entry) {
    patch(entry.id, { order: nextOrder.current++, status: 'waiting', job: null, error: null, lost: false })
    enqueue({ entryId: entry.id, style: entry.style, ids: entry.ids })
  }

  function markFound(entryId: number) {
    setFound(entryId)
    clearTimeout(foundTimer.current)
    foundTimer.current = setTimeout(() => setFound(null), FOUND_MS)
  }

  // An action button: show that action's chat, with the answer for the selected sentences, or for the whole
  // policy when none are selected. A saved answer shows again; anything else is asked for, as the newest message.
  function ask(style: Style) {
    if (!policyId.current) return
    touch()
    const ids = style !== 'summary' && picked.length ? picked : null
    const key = keyOf(ids)
    const chat = entries.filter((entry) => entry.style === style)
    const existing = chat.find((entry) => entry.key === key)
    // Within the same chat the move glides; a chat swapped in starts where the reader left it.
    const smooth = view.kind === 'style' && view.style === style
    setView({ kind: 'style', style })
    if (existing && existing.status !== 'cancelled' && existing.status !== 'failed') {
      const newest = existing.order === Math.max(...chat.map((entry) => entry.order))
      if (!smooth) aim(`entry-${existing.id}`, 'start', false, { place: places.current.get(style), bottom: newest })
      else if (newest) followBottom(true)
      else aim(`entry-${existing.id}`, 'start', true)
      if (existing.status === 'done') markFound(existing.id)
      return
    }
    if (existing) requeue(existing)
    else {
      const entry: Entry = {
        id: nextId.current++,
        style,
        ids,
        key,
        order: nextOrder.current++,
        status: 'waiting',
        job: null,
        error: null,
        lost: false,
      }
      setEntries((list) => [...list, entry])
      enqueue({ entryId: entry.id, style, ids })
    }
    followBottom(smooth)
  }

  function redo(entry: Entry) {
    touch()
    requeue(entry)
    followBottom(true)
  }

  // Take a request out of line before it starts. A chat left empty gives way to the labeled policy.
  function drop(entry: Entry) {
    touch()
    queue.current = queue.current.filter((item) => item.entryId !== entry.id)
    setEntries((list) => list.filter((item) => item.id !== entry.id))
    if (!entries.some((item) => item.style === entry.style && item.id !== entry.id)) {
      places.current.delete(entry.style)
      setView({ kind: 'labeled', cited: null })
      aim('labeled-reply', 'start', false, { place: places.current.get('labeled') })
    }
  }

  function cancelRunning() {
    // The poll that follows sees the cancelled job and says how far it got.
    const jobId = current.current?.jobId
    if (jobId) cancelJob(jobId).catch(() => undefined)
  }

  // The Labeled Policy button: the labeled policy again, to read or to pick sentences from. From another chat it
  // returns to where the reader left the labeled policy; pressed on it, it brings the labels to the top.
  function showLabeled() {
    touch()
    const smooth = view.kind === 'labeled'
    setView({ kind: 'labeled', cited: null })
    aim('labeled-reply', 'start', smooth, { place: smooth ? undefined : places.current.get('labeled') })
  }

  // A source link: the labeled policy, with every other sentence dimmed and the first source of the run in view.
  function cite(entry: Entry, ids: number[], first: number) {
    touch()
    setView({ kind: 'labeled', cited: { ids, entryId: entry.id } })
    aim(`sentence-${first + 1}`, 'center', false, { focus: true })
  }

  // Back from a source link to the answer it came from, where the reader left it.
  function backTo(entry: Entry) {
    touch()
    setView({ kind: 'style', style: entry.style })
    aim(`entry-${entry.id}`, 'start', false, { place: places.current.get(entry.style) })
  }

  function showAllSentences() {
    setView((last) => (last.kind === 'labeled' ? { ...last, cited: null } : last))
  }

  // A click or a key on a sentence. With Shift it selects every sentence from the last one picked to this one.
  function pickSentence(id: number, range: boolean) {
    touch()
    const from = range ? anchor.current : null
    anchor.current = id
    showAllSentences()
    setSelected((last) => {
      const next = new Set(last)
      if (from !== null) {
        for (const sentence of sentences ?? []) {
          if (sentence.id >= Math.min(from, id) && sentence.id <= Math.max(from, id)) next.add(sentence.id)
        }
      } else if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  // A click on a category selects all of its sentences for the next rewrite, alongside any already selected.
  // When they are all selected already, the click clears them again.
  function selectCategory(categoryId: number) {
    touch()
    anchor.current = null
    showAllSentences()
    const ids = (sentences ?? []).filter((sentence) => sentence.label_id === categoryId).map((sentence) => sentence.id)
    setSelected((last) => {
      const next = new Set(last)
      const all = ids.every((id) => next.has(id))
      for (const id of ids) {
        if (all) next.delete(id)
        else next.add(id)
      }
      return next
    })
  }

  const categoryMap = new Map(categories.map((category) => [category.id, category]))
  const counts = new Map(snapshot?.classification?.counts.map((count) => [count.label_id, count.count]) ?? [])
  const chat =
    view.kind === 'style'
      ? entries.filter((entry) => entry.style === view.style).sort((left, right) => left.order - right.order)
      : []
  const cited = view.kind === 'labeled' ? view.cited : null
  const citedFrom = cited ? entries.find((entry) => entry.id === cited.entryId) : undefined
  const showingLabeled = view.kind === 'labeled' || !ready
  // Changes whenever the chat on screen gains content, so it can keep to the newest message.
  const version = showingLabeled
    ? `labeled|${intro?.status}|${intro?.message}|${expired}|${notice}`
    : `${view.kind === 'style' ? view.style : ''}|${notice}|` +
      chat
        .map((entry) => `${entry.id}:${entry.order}:${entry.status}:${entry.job ? blocksOf(entry.job).filter((block) => block.rewrite).length : 0}`)
        .join()

  // The length of the policy text behind these sentences, which sizes a rewrite's placeholder.
  function sourceLength(ids: number[]): number {
    const wanted = new Set(ids)
    return (sentences ?? []).reduce((sum, sentence) => (wanted.has(sentence.id) ? sum + sentence.text.length + 1 : sum), 0)
  }

  // The headings among these sentences, which a rewrite leaves as they are.
  function headingsOf(ids: number[]): Sentence[] {
    return (sentences ?? []).filter((sentence) => sentence.heading && ids.includes(sentence.id))
  }

  function savedFor(style: Style): boolean {
    const key = keyOf(style !== 'summary' && picked.length ? picked : null)
    return entries.some((entry) => entry.style === style && entry.key === key && entry.status === 'done')
  }

  const policyMessage = intro && (
    <div className="msg msg-user">
      <span className="sender">You</span>
      <div className="bubble bubble-user bubble-policy">
        {intro.filename && <span className="file-chip">{intro.filename}</span>}
        {intro.text}
      </div>
    </div>
  )

  return (
    <div
      className="app"
      onKeyDown={(event) => {
        if (event.key === 'Escape') showAllSentences()
      }}
    >
      <CategoryRail
        categories={categories}
        counts={counts}
        highlighted={highlighted}
        onSelect={selectCategory}
        selected={selected}
        sentences={sentences}
      />

      <main className="chat sheet">
        <header className="chat-header">
          <h1>Privacy Rights Interpreter &amp; Summary Machine</h1>
          <img alt="University of Nebraska Omaha" className="header-logo" height="489" src={unoLogo} width="500" />
          <button className="reset-button" onClick={resetDemo} title="Clear the chat and the saved answers, and load the BrightCart example policy" type="button">
            <svg aria-hidden="true" fill="none" height="16" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" viewBox="0 0 24 24" width="16">
              <path d="M3 12a9 9 0 1 0 3-6.7" />
              <path d="M3 3v6h6" />
            </svg>
            Reset demo
          </button>
        </header>

        <Thread
          chat={!showingLabeled && view.kind === 'style' ? view.style : 'labeled'}
          follow={follow}
          places={places}
          target={target}
          version={version}
        >
          {expired && (
            <div className="empty-state">
              <p className="empty-title">This policy was cleared</p>
              <p>Nothing was used for an hour, so the policy and its saved answers were removed from this computer. Paste the policy again to start over.</p>
            </div>
          )}

          {!expired && !intro && !notice && (
            <div className="empty-state">
              <p className="empty-title">Ready for a policy</p>
              <p>
                {draft.text.trim()
                  ? 'The policy is in the message box. Press Send and each sentence comes back labeled with its category.'
                  : 'Paste a privacy policy into the message box, or open a .txt file, then press Send.'}
              </p>
            </div>
          )}

          {intro && showingLabeled && (
            <div className="exchange">
              {policyMessage}

              {intro.status === 'working' && (
                <div className="msg msg-ai">
                  <span className="sender">Classifier</span>
                  <div className="bubble bubble-ai bubble-working" role="status">
                    <Spinner />
                    <span>{intro.message}</span>
                  </div>
                </div>
              )}

              {intro.status === 'error' && (
                <div className="msg msg-ai">
                  <span className="sender">Classifier</span>
                  <div className="bubble bubble-ai bubble-error" role="alert">
                    <p>{intro.message}</p>
                    <button className="button button-small" onClick={() => void send(lastSource.current)} type="button">
                      Try again
                    </button>
                  </div>
                </div>
              )}

              {sentences && (
                <div className="msg msg-ai msg-wide" id="labeled-reply">
                  <span className="sender">Classifier</span>
                  <ClassifiedReply
                    categories={categoryMap}
                    cited={cited?.ids ?? null}
                    highlighted={highlighted}
                    lead={
                      citedFrom && (
                        <div className="bubble-lead cite-bar">
                          <p>These are the sentences behind part of the answer to “{actionNames[citedFrom.style]}”.</p>
                          <button className="button button-small button-pen" onClick={() => backTo(citedFrom)} type="button">
                            <svg aria-hidden="true" fill="none" height="16" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" viewBox="0 0 24 24" width="16">
                              <path d="M19 12H5M11 18l-6-6 6-6" />
                            </svg>
                            Back to the answer
                          </button>
                          <button className="button button-small" onClick={showAllSentences} type="button">Show all sentences</button>
                        </div>
                      )
                    }
                    onHighlight={(on) => {
                      touch()
                      setHighlighted(on)
                    }}
                    onPick={pickSentence}
                    selected={selected}
                    sentences={sentences}
                  />
                </div>
              )}
            </div>
          )}

          {!showingLabeled &&
            chat.map((entry) => (
              <EntryReply
                categories={categoryMap}
                entry={entry}
                found={found === entry.id}
                headings={headingsOf}
                highlighted={highlighted}
                key={entry.id}
                onCancel={cancelRunning}
                onCite={(ids, first) => cite(entry, ids, first)}
                onDrop={() => drop(entry)}
                onRedo={() => redo(entry)}
                onResend={() => void send(lastSource.current)}
                sourceLength={sourceLength}
              />
            ))}

          {notice && (
            <div className="msg msg-ai">
              <span className="sender">Classifier</span>
              <div className="bubble bubble-ai bubble-error" role="alert">
                <p>{notice}</p>
              </div>
            </div>
          )}
        </Thread>

        <div className="chat-foot">
          <ActionBar
            expired={expired}
            labeling={labeling}
            onAsk={ask}
            onClearSelection={() => setSelected(new Set())}
            onShowLabeled={showLabeled}
            progress={running?.progress ?? null}
            ready={ready}
            running={running?.style ?? null}
            saved={savedFor}
            selected={picked}
            showing={!ready ? null : view.kind === 'style' ? view.style : cited ? 'cited' : 'labeled'}
          />
          <Composer
            busy={labeling}
            draft={draft}
            onChange={(next) => {
              setNotice(null)
              setDraft(next)
            }}
            onFileError={(message) => setNotice(`The file could not be opened: ${message}`)}
            onSend={() => void send()}
          />
        </div>
      </main>
    </div>
  )
}

export default App
