/**
 * Thẻ nhịp 2a (docs/KE_HOACH_KHOA_LUAN.md mục 3.7), gõ thẳng trong văn bản, mở và đóng trong cùng một câu:
 *   [ngắt] hoặc [ngắt 0,6]   ngừng tại đó; không ghi số thì theo phong cách của giọng (sách nói 0,71 s, tin tức 0,32 s)
 *   [nhấn]…[/nhấn]           kéo dài 1,2 lần và to hơn 3 dB
 *   [chậm]…[/chậm]           đọc chậm: độ dài × 1,25
 *   [nhanh]…[/nhanh]         đọc nhanh: độ dài × 0,8
 * Số sau tên thẻ đôi là hệ số độ dài, ví dụ [chậm 1,5]. Backend đọc thẻ bằng tach_the và text_to_ipa_the của
 * matcha_prep/vi_frontend.py. File này kiểm cùng luật để báo lỗi ngay khi gõ; kết luận cuối vẫn là của backend.
 */

export type TagKind = 'ngat' | 'nhan' | 'cham' | 'nhanh'

interface TagSpec {
  /** chữ trên nút */
  label: string
  /** tên trong ngoặc vuông */
  name: string
  /** thẻ đôi [x]…[/x]; thẻ đơn [x] */
  paired: boolean
  /** hệ số độ dài mặc định (THE_2A của tools_vi/synth_checkpoints.py) */
  factor: number
  hint: string
}

export const TAGS: Record<TagKind, TagSpec> = {
  ngat: { label: 'Ngắt', name: 'ngắt', paired: false, factor: 1, hint: 'Chèn chỗ ngừng tại con trỏ' },
  nhan: { label: 'Nhấn', name: 'nhấn', paired: true, factor: 1.2, hint: 'Nhấn phần đang chọn: dài hơn 1,2 lần, to hơn 3 dB' },
  cham: { label: 'Chậm', name: 'chậm', paired: true, factor: 1.25, hint: 'Đọc chậm phần đang chọn (độ dài × 1,25)' },
  nhanh: { label: 'Nhanh', name: 'nhanh', paired: true, factor: 0.8, hint: 'Đọc nhanh phần đang chọn (độ dài × 0,8)' },
}

export const TAG_KINDS: TagKind[] = ['ngat', 'nhan', 'cham', 'nhanh']

/** Cùng biểu thức với _THE của vi_frontend.py */
const TAG_RE = /\[\s*(\/?)\s*(ngắt|ngat|nhấn|nhan|chậm|cham|nhanh)\s*([0-9]+(?:[.,][0-9]+)?)?\s*\]/giu
const TAG_TEST = new RegExp(TAG_RE.source, 'iu')
const KIND_OF: Record<string, TagKind> = {
  'ngắt': 'ngat',
  ngat: 'ngat',
  'nhấn': 'nhan',
  nhan: 'nhan',
  'chậm': 'cham',
  cham: 'cham',
  nhanh: 'nhanh',
}
/** Ngoặc vuông ngắn không phải thẻ (gõ nhầm tên thẻ) */
const BRACKET_RE = /\[[^[\]\n]{0,24}\]/gu
const WORD_RE = /[\p{L}\p{N}]/u

interface TagToken {
  kind: TagKind
  closing: boolean
  /** số ghi trong thẻ: giây ngừng của [ngắt], hệ số độ dài của thẻ đôi */
  value: number | null
  start: number
  end: number
}

function tokens(text: string): TagToken[] {
  return [...text.matchAll(TAG_RE)].map((m) => {
    const start = m.index ?? 0
    return {
      kind: KIND_OF[m[2].toLowerCase()],
      closing: m[1] === '/',
      value: m[3] ? Number(m[3].replace(',', '.')) : null,
      start,
      end: start + m[0].length,
    }
  })
}

/** Tách câu như split_text của tools_vi/app.py: theo dòng, rồi sau dấu . ! ? … có khoảng trắng */
export function splitSentences(text: string): string[] {
  return text
    .split(/\n+/)
    .flatMap((paragraph) => paragraph.trim().split(/(?<=[.!?…])\s+/u))
    .map((s) => s.trim())
    .filter(Boolean)
}

export interface TagIssue {
  severity: 'error' | 'warning'
  message: string
}

const quote = (s: string) => `“${s.length > 60 ? `${s.slice(0, 57)}…` : s}”`

/** Lỗi thẻ (chặn gửi) và cảnh báo (vẫn gửi được), kiểm theo từng câu */
export function checkTags(text: string): TagIssue[] {
  const issues: TagIssue[] = []
  const error = (message: string) => issues.push({ severity: 'error', message })
  const normalized = text.normalize('NFC')
  for (const sentence of splitSentences(normalized)) {
    const open = new Map<TagKind, TagToken>()
    for (const t of tokens(sentence)) {
      const name = TAGS[t.kind].name
      if (!TAGS[t.kind].paired) {
        if (t.closing) error(`[/${name}] không dùng được: [${name}] là thẻ đơn, không cần đóng.`)
        continue
      }
      if (!t.closing) {
        if (open.has(t.kind)) error(`Thẻ [${name}] lồng trong một thẻ [${name}] khác: ${quote(sentence)}`)
        else open.set(t.kind, t)
        continue
      }
      const opening = open.get(t.kind)
      if (!opening) {
        error(`[/${name}] không có thẻ mở trong cùng câu: ${quote(sentence)}`)
        continue
      }
      open.delete(t.kind)
      if (!WORD_RE.test(sentence.slice(opening.end, t.start).replace(TAG_RE, ' '))) {
        error(`Thẻ [${name}] không bao từ nào: ${quote(sentence)}`)
      }
    }
    for (const kind of open.keys()) error(`Thẻ [${TAGS[kind].name}] chưa đóng trong cùng câu: ${quote(sentence)}`)
  }
  const unknown = new Set(normalized.replace(TAG_RE, ' ').match(BRACKET_RE) ?? [])
  for (const bracket of unknown) {
    issues.push({ severity: 'warning', message: `Không nhận ra thẻ ${bracket}: chỉ có [ngắt], [nhấn], [chậm], [nhanh].` })
  }
  return issues
}

export function hasTagErrors(text: string): boolean {
  return checkTags(text).some((issue) => issue.severity === 'error')
}

export function hasTags(text: string): boolean {
  return TAG_TEST.test(text.normalize('NFC'))
}

/** Bỏ thẻ, giữ chữ */
export function stripTags(text: string): string {
  return text
    .normalize('NFC')
    .replace(TAG_RE, ' ')
    .replace(/[ \t]+/g, ' ')
    .replace(/ ([,.;:!?…])/g, '$1')
    .replace(/ *\n */g, '\n')
    .trim()
}

export interface TaggedWord {
  text: string
  /** hệ số độ dài của từ: tích hệ số các thẻ đang mở */
  rate: number
  emphasis: boolean
  /** giây ngừng sau từ: không có = không có [ngắt]; null = [ngắt] không ghi số */
  pauseAfter?: number | null
}

/** Tách một câu có thẻ thành từ kèm tác dụng của thẻ (backend giả lập dùng để mô phỏng) */
export function parseTaggedWords(sentence: string): TaggedWord[] {
  const text = sentence.normalize('NFC')
  const words: TaggedWord[] = []
  const active = new Map<TagKind, number>()
  const push = (chunk: string) => {
    const rate = [...active.values()].reduce((a, b) => a * b, 1)
    for (const w of chunk.split(/\s+/)) {
      if (WORD_RE.test(w)) words.push({ text: w, rate, emphasis: active.has('nhan') })
    }
  }
  let pos = 0
  for (const t of tokens(text)) {
    push(text.slice(pos, t.start))
    pos = t.end
    if (t.kind === 'ngat') {
      const last = words.at(-1)
      if (last) last.pauseAfter = t.value
    } else if (t.closing) {
      active.delete(t.kind)
    } else {
      active.set(t.kind, t.value ?? TAGS[t.kind].factor)
    }
  }
  push(text.slice(pos))
  return words
}

export interface TextEdit {
  value: string
  selectionStart: number
  selectionEnd: number
}

/**
 * Chèn thẻ vào ô văn bản. Thẻ đôi bao quanh phần đang chọn (khoảng trắng hai đầu để ngoài thẻ) và giữ phần đó được chọn;
 * chưa chọn gì thì đặt con trỏ giữa hai thẻ. [ngắt] chèn ở cuối vùng chọn.
 */
export function insertTag(value: string, start: number, end: number, kind: TagKind): TextEdit {
  const { name, paired } = TAGS[kind]
  if (!paired) {
    const before = value.slice(0, end)
    const after = value.slice(end)
    const pre = before && !/\s$/.test(before) ? ' ' : ''
    const post = after && !/^[\s,.;:!?…]/.test(after) ? ' ' : ''
    const inserted = `${pre}[${name}]${post}`
    const caret = end + pre.length + name.length + 2
    return { value: before + inserted + after, selectionStart: caret, selectionEnd: caret }
  }
  const selected = value.slice(start, end)
  const inner = selected.trim()
  const from = start + (selected.length - selected.trimStart().length)
  const open = `[${name}]`
  const close = `[/${name}]`
  const next = value.slice(0, from) + open + inner + close + value.slice(from + inner.length)
  const innerStart = from + open.length
  return { value: next, selectionStart: innerStart, selectionEnd: innerStart + inner.length }
}
