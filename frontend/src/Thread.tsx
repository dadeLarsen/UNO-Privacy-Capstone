import { useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from 'react'

// How far from the bottom, in pixels, still counts as reading the newest message.
const NEAR_BOTTOM = 80

// A request to follow to the newest message. `count` changes each time the reader acts; `smooth` is false when
// the chat has just been swapped for another, where a glide from the old place would mean nothing.
export type Follow = { count: number; smooth: boolean }

// A request to bring one element into view instead of the bottom: a saved answer asked for again, or the
// sentence a source link points at. `count` changes each time. `jump` offers the way down to the newest message,
// for an older answer in a chat; the labeled policy is read from the top and needs none.
// `place` is where the reader left this chat; the thread returns there instead when the element is in view there,
// so the reader can switch between chats and compare the same part of each. `bottom` follows to the newest
// message when there is no place to return to, in place of bringing the element into view.
export type Target = {
  count: number
  id: string
  block: 'start' | 'center'
  smooth: boolean
  jump: boolean
  focus?: boolean
  place?: Place
  bottom?: boolean
}

// Where the reader left one chat: how far down it was, and whether they had scrolled up from the newest message.
export type Place = { top: number; away: boolean }

type Props = {
  // The chat on screen: 'labeled', or the action whose chat it is. Each keeps its own place.
  chat: string
  // The place each chat was left at, which the thread keeps up to date as the reader scrolls. The page reads it
  // to return to a chat, and clears it when another policy is sent.
  places: RefObject<Map<string, Place>>
  // Changes whenever the thread gains content: a message, a reply, a finished rewrite section.
  version: string
  // Changes when the reader acts. The thread then follows to the bottom even if they had scrolled up.
  follow: Follow
  target: Target | null
  children: ReactNode
}

function reducedMotion(): boolean {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
}

// The conversation's scroll area. Only it scrolls; it keeps to the newest message the way a chat app does,
// unless the reader has scrolled up to read something, when a button offers the way back down instead.
function Thread({ chat, places, version, follow, target, children }: Props) {
  const scroller = useRef<HTMLDivElement>(null)
  // Whether the reader was away from the bottom before this render added content.
  const away = useRef(false)
  // Where the last scroll event left the thread, to tell the reader scrolling up from the thread's own
  // smooth scroll down, which passes through the same positions on its way to the bottom.
  const lastTop = useRef(0)
  const lastFollow = useRef(follow.count)
  const lastTarget = useRef(target?.count)
  const [showJump, setShowJump] = useState(false)
  const [unread, setUnread] = useState(false)

  function toBottom(smooth: boolean) {
    const element = scroller.current
    if (!element) return
    element.scrollTo({ top: element.scrollHeight, behavior: smooth && !reducedMotion() ? 'smooth' : 'auto' })
    away.current = false
    setShowJump(false)
    setUnread(false)
  }

  // Back to where the reader left this chat, without a glide, as if the chat had stayed open. False when there is
  // no such place, or when the message asked for is not in view there: then the reader gets what they asked for.
  function restore(node: HTMLElement, place: Place): boolean {
    const element = scroller.current
    if (!element) return false
    const most = element.scrollHeight - element.clientHeight
    // A reader who was following the newest message follows it again, also when it has grown since.
    const top = place.away ? Math.min(most, place.top) : most
    const box = (node.closest('.exchange') ?? node).getBoundingClientRect()
    const offset = box.top - element.getBoundingClientRect().top + element.scrollTop
    if (offset >= top + element.clientHeight || offset + box.height <= top) return false
    element.scrollTo({ top, behavior: 'auto' })
    away.current = most - top > NEAR_BOTTOM
    setShowJump(away.current)
    setUnread(false)
    return true
  }

  function toTarget(aim: Target) {
    const element = scroller.current
    const node = document.getElementById(aim.id)
    if (!element || !node) return
    if (aim.place && restore(node, aim.place)) return
    if (aim.bottom) {
      toBottom(aim.smooth)
      return
    }
    const offset = node.getBoundingClientRect().top - element.getBoundingClientRect().top + element.scrollTop
    const most = element.scrollHeight - element.clientHeight
    const wanted = aim.block === 'center' ? offset - (element.clientHeight - node.offsetHeight) / 2 : offset - 12
    const top = Math.max(0, Math.min(most, wanted))
    element.scrollTo({ top, behavior: aim.smooth && !reducedMotion() ? 'smooth' : 'auto' })
    // Short of the bottom, new content no longer pulls the chat down, as when the reader scrolls up.
    away.current = most - top > NEAR_BOTTOM
    setShowJump(away.current && aim.jump)
    setUnread(false)
    if (aim.focus && node instanceof HTMLElement) node.focus({ preventScroll: true })
  }

  useLayoutEffect(() => {
    const followed = follow.count !== lastFollow.current
    const aimed = target !== null && target.count !== lastTarget.current
    lastFollow.current = follow.count
    lastTarget.current = target?.count
    if (aimed) toTarget(target)
    else if (followed) toBottom(follow.smooth)
    else if (!away.current) toBottom(true)
    else setUnread(true)
  }, [version, follow, target])

  return (
    <div className="thread-frame">
      <div
        aria-label="Conversation"
        className="thread"
        onScroll={(event) => {
          const element = event.currentTarget
          const movedUp = element.scrollTop < lastTop.current
          lastTop.current = element.scrollTop
          const nearBottom = element.scrollHeight - element.scrollTop - element.clientHeight <= NEAR_BOTTOM
          // Only the reader scrolls up. A reply that lands while the thread is still gliding down to the
          // last message must not read as the reader having left the bottom.
          if (nearBottom) {
            away.current = false
            setShowJump(false)
            setUnread(false)
          } else if (movedUp) {
            away.current = true
            setShowJump(true)
          }
          places.current.set(chat, { top: element.scrollTop, away: away.current })
        }}
        ref={scroller}
        role="log"
        tabIndex={-1}
      >
        <div className="thread-inner">{children}</div>
      </div>
      {showJump && (
        <button className="jump" onClick={() => toBottom(true)} type="button">
          <svg aria-hidden="true" fill="none" height="16" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" viewBox="0 0 24 24" width="16">
            <path d="M12 5v14M5 12l7 7 7-7" />
          </svg>
          {unread ? 'New reply' : 'Jump to latest'}
        </button>
      )}
    </div>
  )
}

export default Thread
