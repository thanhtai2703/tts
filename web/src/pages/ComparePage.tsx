import { useMemo, useRef, useState } from 'react'
import {
  api,
  errorMessage,
  isAbortError,
  type ServerInfo,
  type SynthesisMode,
  type SynthesisRequest,
  type SynthesisResult,
  type SynthesisSettings,
  type VoiceCatalog,
} from '../api/index.ts'
import { TextEditor } from '../components/TextEditor.tsx'
import { EXAMPLES } from '../examples.ts'
import { useReleaseUrls } from '../hooks/useReleaseUrls.ts'
import { formatNumber, formatSeconds } from '../lib/format.ts'
import { hasTagErrors } from '../lib/tags.ts'
import { stylesWithVoices, voicesOfStyle } from '../lib/voices.ts'

type Kind = 'voices' | 'modes'
type RowStatus = 'waiting' | 'running' | 'done' | 'error' | 'stopped'

interface Row {
  key: string
  title: string
  detail: string
  request: SynthesisRequest
  status: RowStatus
  result?: SynthesisResult
  error?: string
}

/** Ba cách đưa thông tin giọng vào mô hình, cho cùng một giọng đã học */
const MODE_ROWS: { mode: SynthesisMode; title: string; detail: string }[] = [
  { mode: 'id_audio', title: 'ID + audio mẫu', detail: 'Chế độ chọn giọng, như tab Đọc văn bản' },
  { mode: 'audio', title: 'Chỉ audio mẫu', detail: 'Như giọng mới: audio mẫu đã lưu của giọng, không ID' },
  { mode: 'id', title: 'Chỉ ID', detail: 'Không audio mẫu' },
]

const randomSeed = () => Math.floor(Math.random() * 2 ** 31)

interface Props {
  info: ServerInfo
  catalog: VoiceCatalog
  settings: SynthesisSettings
}

/** Tab "So sánh": cùng một văn bản, đọc bằng mọi giọng hoặc theo nhiều chế độ, dùng chung một seed */
export function ComparePage({ info, catalog, settings }: Props) {
  const [text, setText] = useState(EXAMPLES[3].text)
  const [kind, setKind] = useState<Kind>('voices')
  const [voiceId, setVoiceId] = useState(() => catalog.voices[0]?.id ?? 0)
  const [rows, setRows] = useState<Row[]>([])
  const [seed, setSeed] = useState<number | null>(null)
  const [running, setRunning] = useState(false)
  const controller = useRef<AbortController | null>(null)
  useReleaseUrls(rows.flatMap((row) => (row.result ? [row.result.audioUrl] : [])))

  const styles = stylesWithVoices(catalog)

  const blocker = useMemo(() => {
    if (!text.trim()) return 'Nhập văn bản cần đọc.'
    if (text.length > info.maxTextChars) return `Văn bản dài hơn ${info.maxTextChars.toLocaleString('vi-VN')} ký tự.`
    if (hasTagErrors(text)) return 'Sửa lỗi thẻ nhịp trước khi đọc.'
    if (catalog.voices.length === 0) return 'Backend chưa có giọng nào.'
    return null
  }, [text, info.maxTextChars, catalog.voices.length])

  const plan = (s: SynthesisSettings): Row[] => {
    if (kind === 'voices') {
      return styles.flatMap((style) =>
        voicesOfStyle(catalog, style.id).map(
          (v): Row => ({
            key: `giong-${v.id}`,
            title: `${style.label} · ${v.name}`,
            detail: v.hours !== undefined ? `${formatNumber(v.hours, 1)} giờ dữ liệu` : '',
            request: { text, mode: 'id_audio', voiceId: v.id, settings: s },
            status: 'waiting',
          }),
        ),
      )
    }
    const voice = catalog.voices.find((v) => v.id === voiceId)
    if (!voice) return []
    return MODE_ROWS.filter((row) => info.hasReferenceBranch || row.mode === 'id').map(
      (row): Row => ({
        key: `che-do-${row.mode}`,
        title: row.title,
        detail: row.detail,
        request: { text, mode: row.mode, voiceId: voice.id, settings: s },
        status: 'waiting',
      }),
    )
  }

  const update = (key: string, patch: Partial<Row>) =>
    setRows((current) => current.map((row) => (row.key === key ? { ...row, ...patch } : row)))

  const start = async () => {
    if (blocker || running) return
    const s = { ...settings, seed: settings.seed ?? randomSeed() }
    const list = plan(s)
    const ctrl = new AbortController()
    controller.current = ctrl
    setRows(list)
    setSeed(s.seed)
    setRunning(true)
    // đọc lần lượt: backend chạy trên CPU, mỗi lúc một yêu cầu
    for (const row of list) {
      if (ctrl.signal.aborted) break
      update(row.key, { status: 'running' })
      try {
        const result = await api.synthesize(row.request, ctrl.signal)
        update(row.key, { status: 'done', result })
      } catch (e) {
        if (isAbortError(e)) break
        update(row.key, { status: 'error', error: errorMessage(e) })
      }
    }
    setRows((current) =>
      current.map((row) => (row.status === 'waiting' || row.status === 'running' ? { ...row, status: 'stopped' } : row)),
    )
    controller.current = null
    setRunning(false)
  }

  return (
    <div className="compare">
      <section className="panel">
        <TextEditor id="cmp-text" value={text} onChange={setText} maxChars={info.maxTextChars} rows={4} onSubmit={() => void start()} />
        <fieldset className="field compare__kind">
          <legend className="label">So sánh theo</legend>
          <label className="radio">
            <input type="radio" name="cmp-kind" checked={kind === 'voices'} onChange={() => setKind('voices')} />
            <span>
              <strong>Các giọng</strong>: cùng câu, mỗi giọng đã học một bản ({catalog.voices.length} bản)
            </span>
          </label>
          <label className="radio">
            <input type="radio" name="cmp-kind" checked={kind === 'modes'} onChange={() => setKind('modes')} />
            <span>
              <strong>Các chế độ</strong>: cùng một giọng, đọc với ID + audio mẫu, chỉ audio mẫu, chỉ ID
            </span>
          </label>
        </fieldset>
        {kind === 'modes' && (
          <div className="field">
            <label className="label" htmlFor="cmp-voice">
              Giọng
            </label>
            <select id="cmp-voice" value={voiceId} onChange={(event) => setVoiceId(Number(event.target.value))}>
              {styles.map((style) => (
                <optgroup key={style.id} label={style.label}>
                  {voicesOfStyle(catalog, style.id).map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </div>
        )}
        <p className="hint">
          Tốc độ và phần Nâng cao lấy theo tab Đọc văn bản. Mọi bản dùng chung một seed để so cho công bằng.
        </p>
        <div className="actions actions--inline">
          {running ? (
            <button type="button" className="btn btn--danger-outline" onClick={() => controller.current?.abort()}>
              Dừng
            </button>
          ) : (
            <button type="button" className="btn btn--primary" disabled={blocker !== null} onClick={() => void start()}>
              Đọc để so sánh
            </button>
          )}
          {!running && blocker && <span className="hint">{blocker}</span>}
        </div>
      </section>

      {rows.length > 0 && (
        <section className="panel">
          <h2 className="panel__title">
            Kết quả so sánh{seed !== null && <span className="muted"> · seed {seed}</span>}
          </h2>
          <ul className="compare-list">
            {rows.map((row) => (
              <li key={row.key} className="compare-row">
                <div className="compare-row__info">
                  <strong>{row.title}</strong>
                  {row.detail && <span className="muted">{row.detail}</span>}
                </div>
                <div className="compare-row__body">
                  <RowBody row={row} />
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}

function RowBody({ row }: { row: Row }) {
  switch (row.status) {
    case 'waiting':
      return <span className="muted">Chờ</span>
    case 'running':
      return (
        <span className="status">
          <span className="spinner" aria-hidden="true" /> Đang đọc…
        </span>
      )
    case 'stopped':
      return <span className="muted">Đã dừng</span>
    case 'error':
      return <span className="alert alert--error">{row.error}</span>
    case 'done':
      if (!row.result) return null
      return (
        <>
          <audio controls preload="metadata" src={row.result.audioUrl} />
          <span className="muted">{formatSeconds(row.result.durationS)}</span>
          <a className="btn btn--small btn--ghost" href={row.result.audioUrl} download={`so-sanh_${row.key}.wav`}>
            Tải
          </a>
        </>
      )
  }
}
