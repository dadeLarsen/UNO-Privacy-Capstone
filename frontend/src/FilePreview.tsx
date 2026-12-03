import { useLayoutEffect, useRef } from 'react'

type Props = {
  name: string
  // The file's text, as it will be sent.
  text: string
  onClose: () => void
}

// The text of a file attached to the message box, in a window over the page. Escape, a click outside it, or
// Close shuts it. The browser's modal dialog keeps the focus inside while it is open and returns it after.
function FilePreview({ name, text, onClose }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  // Where the last press began. A click outside closes the window only if it also began outside, so
  // selecting text and letting go past the edge keeps the window open.
  const pressedOutside = useRef(false)

  useLayoutEffect(() => {
    dialog.current?.showModal()
  }, [])

  return (
    <dialog
      aria-labelledby="file-preview-title"
      className="file-preview"
      // The window fills the dialog, so a press on the dialog itself is a press on the dimmed page around it.
      onClick={(event) => {
        if (event.target === event.currentTarget && pressedOutside.current) event.currentTarget.close()
      }}
      onClose={onClose}
      onMouseDown={(event) => {
        pressedOutside.current = event.target === event.currentTarget
      }}
      ref={dialog}
    >
      <div className="file-preview-head">
        <h2 id="file-preview-title">{name}</h2>
        <button className="button button-small" onClick={() => dialog.current?.close()} type="button">
          Close
        </button>
      </div>
      <div className="file-preview-text">{text}</div>
    </dialog>
  )
}

export default FilePreview
