import { useLayoutEffect, useRef, useState, type ReactNode } from 'react'

// How far from the bottom, in pixels, still counts as reading the newest message.
const NEAR_BOTTOM = 80

type Props = {
  // Changes whenever the thread gains content: a message, a reply, a finished rewrite section.
  version: string
  // Changes when the reader acts. The thread then follows to the bottom even if they had scrolled up.
  follow: number
  children: ReactNode
}

function reducedMotion(): boolean {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
}

// The conversation's scroll area. Only it scrolls; it keeps to the newest message the way a chat app does,
// unless the reader has scrolled up to read something, when a button offers the way back down instead.
function Thread({ version, follow, children }: Props) {
  const scroller = useRef<HTMLDivElement>(null)
  // Whether the reader was away from the bottom before this render added content.
  const away = useRef(false)
  // Where the last scroll event left the thread, to tell the reader scrolling up from the thread's own
  // smooth scroll down, which passes through the same positions on its way to the bottom.
  const lastTop = useRef(0)
  const lastFollow = useRef(follow)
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

  useLayoutEffect(() => {
    const followed = follow !== lastFollow.current
    lastFollow.current = follow
    if (followed || !away.current) toBottom(true)
    else setUnread(true)
  }, [version, follow])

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
