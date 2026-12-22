import { useLayoutEffect, useMemo, useRef, type KeyboardEvent } from 'react'
import { EXAMPLES } from '../examples.ts'
import { checkTags, hasTags, insertTag, stripTags, TAG_KINDS, TAGS, type TagKind } from '../lib/tags.ts'

interface Props {
  id: string
  value: string
  onChange: (value: string) => void
  maxChars: number
  /** Ctrl+Enter */
  onSubmit?: () => void
  rows?: number
}

/** Ô văn bản kèm nút chèn thẻ nhịp, câu ví dụ, đếm ký tự và báo lỗi thẻ ngay khi gõ */
export function TextEditor({ id, value, onChange, maxChars, onSubmit, rows = 8 }: Props) {
  const input = useRef<HTMLTextAreaElement>(null)
  const pendingSelection = useRef<[number, number] | null>(null)
  const issues = useMemo(() => checkTags(value), [value])
  const over = value.length > maxChars
  const hasError = issues.some((issue) => issue.severity === 'error')

  // sau khi chèn thẻ: trả con trỏ, vùng chọn về ô văn bản
  useLayoutEffect(() => {
    const selection = pendingSelection.current
    const el = input.current
    if (selection && el) {
      el.focus()
      el.setSelectionRange(selection[0], selection[1])
      pendingSelection.current = null
    }
  }, [value])

  const addTag = (kind: TagKind) => {
    const el = input.current
    if (!el) return
    const edit = insertTag(value, el.selectionStart, el.selectionEnd, kind)
    pendingSelection.current = [edit.selectionStart, edit.selectionEnd]
    onChange(edit.value)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (onSubmit && event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault()
      onSubmit()
    }
  }

  return (
    <div className="editor">
      <div className="editor__head">
        <label className="label" htmlFor={id}>
          Văn bản
        </label>

      </div>
        <div className="examples">
          <span>Đoạn mẫu</span>
          {EXAMPLES.map((example) => (
            <button key={example.label} type="button" className="link" onClick={() => onChange(example.text)}>
              {example.label}
            </button>
          ))}
        </div>
      <textarea
        id={id}
        ref={input}
        className="editor__input"
        rows={rows}
        value={value}
        spellCheck={false}
        placeholder="Nhập văn bản tiếng Việt, kể cả số và ngày tháng…"
        aria-invalid={over || hasError}
        aria-describedby={`${id}-help`}
        aria-keyshortcuts={onSubmit ? "Control+Enter Meta+Enter" : undefined}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={onKeyDown}
      />
      <div className="editor__foot">
        <div className="toolbar" role="toolbar" aria-label="Chèn thẻ nhịp">
          {TAG_KINDS.map((kind) => (
            <button
              key={kind}
              type="button"
              className="btn btn--small btn--tag"
              title={TAGS[kind].hint}
              // giữ vùng chọn trong ô văn bản khi bấm nút
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => addTag(kind)}
            >
              {TAGS[kind].label}
            </button>
          ))}
          <button
            type="button"
            className="btn btn--small btn--ghost"
            disabled={!hasTags(value)}
            onClick={() => onChange(stripTags(value))}
          >
            Bỏ mọi thẻ
          </button>
        </div>
        <span className={over ? 'counter counter--over' : 'counter'}>
          {value.length.toLocaleString('vi-VN')} / {maxChars.toLocaleString('vi-VN')} ký tự
        </span>
      </div>
      <p id={`${id}-help`} className="visually-hidden">
        Chọn cụm từ để đổi nhịp, hoặc đặt con trỏ để chèn khoảng ngắt.{onSubmit && ' Ctrl+Enter để đọc thử.'}
      </p>
      {issues.length > 0 && (
        <ul className="issues">
          {issues.map((issue, i) => (
            <li key={i} className={`issue issue--${issue.severity}`}>
              {issue.message}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
