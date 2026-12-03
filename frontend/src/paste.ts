// Reads the structure of a copied page from the clipboard's HTML. A browser copy carries the page's markup
// beside its plain text, and the plain text alone no longer says which line was a heading or a list item.

type Kind = 'heading' | 'item' | 'text'

const HEADING = /^H[1-6]$/
// The elements that stand on lines of their own.
const BLOCKS = new Set([
  'ADDRESS', 'ARTICLE', 'ASIDE', 'BLOCKQUOTE', 'DD', 'DETAILS', 'DIV', 'DL', 'DT', 'FIELDSET', 'FIGCAPTION', 'FIGURE',
  'FOOTER', 'FORM', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'HEADER', 'HR', 'LI', 'MAIN', 'NAV', 'OL', 'P', 'PRE',
  'SECTION', 'SUMMARY', 'TABLE', 'TBODY', 'TFOOT', 'THEAD', 'TR', 'UL',
])
const SKIPPED = new Set(['HEAD', 'NOSCRIPT', 'SCRIPT', 'STYLE', 'TEMPLATE', 'TITLE'])
const XHTML = 'http://www.w3.org/1999/xhtml'
// A bold line this short is a heading the page did not tag as one, unless it reads as part of a sentence:
// it starts in lower case, or it ends a clause or opens a list.
const BOLD_HEADING_CHARACTERS = 150
const PART_OF_A_SENTENCE = /^\p{Ll}|[.!;,:]["')\]}”’]*$/u

// Whether an element's own markup makes its text bold or plain; null leaves that to its parent.
function boldOf(element: Element): boolean | null {
  const weight = element instanceof HTMLElement ? element.style.fontWeight : ''
  if (weight) return weight === 'bold' || weight === 'bolder' || Number(weight) >= 600
  return element.tagName === 'B' || element.tagName === 'STRONG' ? true : null
}

// The pasted page as plain text that keeps its structure: a blank line between blocks, `# ` before a
// heading and `- ` before a list item. Null when the markup names no heading and no list item, so that a
// paste from a text editor goes in as the browser's own plain text.
export function markedText(html: string): string | null {
  if (!html) return null
  const blocks: { kind: Kind; text: string }[] = []
  // The block being read, as its lines, and whether any of its text is not bold.
  let lines = ['']
  let plain = false

  function end(kind: Kind) {
    const text = lines.map((line) => line.replace(/\s+/g, ' ').trim()).filter(Boolean).join('\n')
    const boldHeading =
      kind === 'text' && !plain && !text.includes('\n') && text.length <= BOLD_HEADING_CHARACTERS && !PART_OF_A_SENTENCE.test(text)
    if (text) blocks.push({ kind: boldHeading ? 'heading' : kind, text })
    lines = ['']
    plain = false
  }

  function read(node: Node, kind: Kind, bold: boolean) {
    if (node.nodeType === Node.TEXT_NODE) {
      const text = node.nodeValue ?? ''
      lines[lines.length - 1] += text
      if (!bold && text.trim()) plain = true
      return
    }
    // Only HTML elements hold the page's text; a drawing's or a formula's markup does not.
    if (!(node instanceof Element) || node.namespaceURI !== XHTML || SKIPPED.has(node.tagName)) return
    if (node.tagName === 'BR') {
      lines.push('')
      return
    }
    // A copy writes the styles of the page into the markup. One of them can put an element that is
    // otherwise part of a line on a line of its own, as it does for the links of a menu.
    const display = node instanceof HTMLElement ? node.style.display : ''
    if (display === 'none') return
    const block = BLOCKS.has(node.tagName) || (display !== '' && display !== 'contents' && !display.startsWith('inline'))
    const inner: Kind = HEADING.test(node.tagName) ? 'heading' : node.tagName === 'LI' ? 'item' : kind
    if (block) end(kind)
    const within = boldOf(node) ?? bold
    node.childNodes.forEach((child) => read(child, inner, within))
    // The cells of a table row stand on one line.
    if (node.tagName === 'TD' || node.tagName === 'TH') lines[lines.length - 1] += ' '
    if (block) end(inner)
  }

  read(new DOMParser().parseFromString(html, 'text/html').body, 'text', false)
  end('text')
  if (!blocks.some((block) => block.kind !== 'text')) return null
  return blocks
    .map(({ kind, text }) => (kind === 'heading' ? `# ${text.replace(/\n/g, ' ')}` : kind === 'item' ? `- ${text}` : text))
    .join('\n\n')
}
