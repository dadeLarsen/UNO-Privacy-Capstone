import { useLayoutEffect, useRef, useState, type ChangeEvent, type ClipboardEvent, type FormEvent } from 'react'
import FilePreview from './FilePreview'
import { markedText } from './paste'

// The policy in the message box. `file` is the file it was opened from; `text` is then that file's text, which
// the box does not show.
export type Draft = { text: string; file?: File }

type Props = {
  draft: Draft
  busy: boolean
  onChange: (draft: Draft) => void
  onSend: () => void
  // Reading the file failed, for instance because it is not text.
  onFileError: (message: string) => void
}

// The message box: paste or open a policy, then send it to be labeled. An opened file shows as its name, which
// opens a preview of its text, with a button to remove it; the text field comes back once it is removed.
function Composer({ draft, busy, onChange, onSend, onFileError }: Props) {
  const box = useRef<HTMLTextAreaElement>(null)
  const picker = useRef<HTMLInputElement>(null)
  const chip = useRef<HTMLButtonElement>(null)
  const [previewing, setPreviewing] = useState(false)
  // Where the focus goes once a file is attached or removed: the field it was in is about to be swapped out.
  const focusNext = useRef<'chip' | 'box' | null>(null)
  const canSend = !busy && (draft.file !== undefined || draft.text.trim().length > 0)
  // modelService's heading line (sentences.py): one to six `#` and a space at the start of a line.
  const hasHeadings = /^[ \t]*#{1,6}[ \t]+\S/m.test(draft.text)

  useLayoutEffect(() => {
    if (focusNext.current === 'chip') chip.current?.focus()
    else if (focusNext.current === 'box') box.current?.focus()
    focusNext.current = null
  }, [draft.file])

  // The box grows with its text up to its CSS max-height, then scrolls.
  useLayoutEffect(() => {
    const element = box.current
    if (!element) return
    element.style.height = 'auto'
    element.style.height = `${element.scrollHeight}px`
  }, [draft.text])

  function submit(event: FormEvent) {
    event.preventDefault()
    if (canSend) onSend()
  }

  // A page copied in a browser brings its markup. Where that names headings or list items, the box gets the
  // text with them marked; any other paste goes in as the browser's own plain text.
  function onPaste(event: ClipboardEvent<HTMLTextAreaElement>) {
    const marked = markedText(event.clipboardData.getData('text/html'))
    if (marked === null) return
    event.preventDefault()
    const element = event.currentTarget
    element.setRangeText(marked, element.selectionStart, element.selectionEnd, 'end')
    onChange({ text: element.value })
  }

  async function onFile(event: ChangeEvent<HTMLInputElement>) {
    const input = event.target
    const file = input.files?.[0]
    input.value = ''
    if (!file) return
    try {
      // The text is kept for the preview. The API reads the file itself, and refuses one that is not UTF-8 text.
      const text = await file.text()
      focusNext.current = 'chip'
      onChange({ text, file })
    } catch (cause: unknown) {
      onFileError(cause instanceof Error ? cause.message : String(cause))
    }
  }

  function removeFile() {
    focusNext.current = 'box'
    onChange({ text: '' })
  }

  return (
    <form className="composer" onSubmit={submit}>
      <button aria-label="Open a .txt file" className="icon-button" onClick={() => picker.current?.click()} type="button">
        <svg aria-hidden="true" fill="none" height="22" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" viewBox="0 0 24 24" width="22">
          <path d="M21.4 11.1l-9.2 9.2a6 6 0 0 1-8.5-8.5l9.2-9.2a4 4 0 0 1 5.7 5.7l-9.2 9.2a2 2 0 0 1-2.8-2.8l8.5-8.5" />
        </svg>
      </button>
      <input accept=".txt,text/plain" hidden onChange={onFile} ref={picker} type="file" />
      <div className="composer-field">
        {draft.file ? (
          <div className="attachment">
            <button
              aria-label={`Preview ${draft.file.name}`}
              className="file-chip file-chip-button"
              onClick={() => setPreviewing(true)}
              ref={chip}
              title="Preview the file"
              type="button"
            >
              <svg aria-hidden="true" fill="none" height="15" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" viewBox="0 0 24 24" width="15">
                <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" />
                <path d="M14 3v5h5M9 13h6M9 17h6" />
              </svg>
              <span className="file-chip-name">{draft.file.name}</span>
            </button>
            <button aria-label={`Remove ${draft.file.name}`} className="chip-remove" onClick={removeFile} title="Remove the file" type="button">
              <svg aria-hidden="true" fill="none" height="16" stroke="currentColor" strokeLinecap="round" strokeWidth="2" viewBox="0 0 24 24" width="16">
                <path d="M6 6l12 12M18 6L6 18" />
              </svg>
            </button>
          </div>
        ) : (
          <>
            <label className="visually-hidden" htmlFor="policy-text">Privacy policy text</label>
            <textarea
              id="policy-text"
              onChange={(event) => onChange({ text: event.target.value })}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault()
                  if (canSend) onSend()
                }
              }}
              onPaste={onPaste}
              placeholder="Please upload/enter privacy policy"
              ref={box}
              rows={1}
              value={draft.text}
            />
            {/* Explains the marks only to a reader who has some, such as after a paste from a web page. */}
            {hasHeadings && (
              <p className="composer-hint">
                Lines that start with <code>#</code> are headings. A rewrite keeps each heading as it is and starts a new
                section under it.
              </p>
            )}
          </>
        )}
      </div>
      <button aria-label="Send the policy to be labeled" className="send-button" disabled={!canSend} title="Send the policy to be labeled" type="submit">
        <svg aria-hidden="true" fill="none" height="20" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" viewBox="0 0 24 24" width="20">
          <path d="M12 19V5M5 12l7-7 7 7" />
        </svg>
      </button>
      {previewing && draft.file && <FilePreview name={draft.file.name} onClose={() => setPreviewing(false)} text={draft.text} />}
    </form>
  )
}

export default Composer
