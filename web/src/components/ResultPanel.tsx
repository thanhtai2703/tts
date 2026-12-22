import type { SynthesisResult, SynthesisSettings } from '../api/index.ts'
import { formatClock, formatNumber, formatSeconds } from '../lib/format.ts'

/** Một lần đọc đã xong, kèm thông tin để nghe lại và so sánh */
export interface ResultEntry extends SynthesisResult {
  id: string
  voiceId?: number
  createdAt: Date
  /** ví dụ "Sách nói · anh_khoi" hoặc "Audio mẫu · ghi_am.wav" */
  label: string
  text: string
  settings: SynthesisSettings
}

interface Props {
  /** mới nhất trước */
  entries: ResultEntry[]
  running: boolean
  elapsed: number
  error?: string
  onAlternate?: () => void
}

/** Bản vừa đọc (nghe, tải, thông tin, văn bản đã chuẩn hóa) và các lần đọc trước */
export function ResultPanel({ entries, running, elapsed, error, onAlternate }: Props) {
  const [current, ...older] = entries
  const previous = older[0]
  const pair = current && previous && current.text === previous.text && current.voiceId !== undefined && previous.voiceId !== undefined && current.voiceId !== previous.voiceId && current.settings.seed === previous.settings.seed
  return (
    <section className="panel result">
      <h2 className="panel__title">Bản thu</h2>
      {running && (
        <p className="status" role="status">
          <span className="spinner" aria-hidden="true" /> Đang đọc… {formatSeconds(elapsed)}
        </p>
      )}
      {error && <p className="alert alert--error">{error}</p>}
      {!current && !running && !error && (
        <p className="empty">
          Chưa có kết quả. Nhập văn bản, chọn giọng rồi bấm <strong>Đọc thử</strong>.
        </p>
      )}
      {current && (
        <>
          <div className={pair ? 'take-pair' : undefined}>
            {pair && <div><h3>Bản A</h3><CurrentResult entry={previous} autoPlay={false} /></div>}
            <div>{pair && <h3>Bản B</h3>}<CurrentResult entry={current} autoPlay /></div>
          </div>
          {onAlternate && <button type="button" disabled={running} className="btn" onClick={onAlternate}>Đọc bằng giọng khác</button>}
        </>
      )}
      {older.length > (pair ? 1 : 0) && (
        <div className="history">
          <h3 className="history__title">Các lần đọc trước</h3>
          <ul>
            {(pair ? older.slice(1) : older).map((entry) => (
              <li key={entry.id} className="history-item">
                <div className="history-item__head">
                  <strong>{entry.label}</strong>
                  <span className="muted">
                    {formatClock(entry.createdAt)} · {formatSeconds(entry.durationS)}
                  </span>
                </div>
                <p className="history-item__text" title={entry.text}>
                  {entry.text}
                </p>
                <div className="history-item__row">
                  <audio controls preload="none" src={entry.audioUrl} />
                  <a className="btn btn--small btn--ghost" href={entry.audioUrl} download={downloadName(entry)}>
                    Tải
                  </a>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}

function CurrentResult({ entry, autoPlay }: { entry: ResultEntry; autoPlay: boolean }) {
  const s = entry.settings
  const rtf = entry.durationS > 0 ? entry.elapsedS / entry.durationS : 0
  return (
    <div className="result__current">
      <div className="result__head">
        <strong>{entry.label}</strong>
        <span className="muted">{formatClock(entry.createdAt)}</span>
      </div>
      <div className="result__player">
        <audio key={entry.id} className="player" controls autoPlay={autoPlay} src={entry.audioUrl} />
        <a className="btn btn--small" href={entry.audioUrl} download={downloadName(entry)}>
          Tải WAV
        </a>
      </div>
      <ul className="meta">
        <li>{formatSeconds(entry.durationS)} âm thanh</li>
        <li>
          sinh trong {formatSeconds(entry.elapsedS)} (RTF {formatNumber(rtf, 2)})
        </li>
        <li>{entry.segments.length} đoạn sinh riêng</li>
        {entry.vocoder && <li>{entry.vocoder}</li>}
        <li>
          tốc độ ×{formatNumber(s.speed, 2)} · T {formatNumber(s.temperature, 2)} · {s.steps} bước
          {s.seed !== null && ` · seed ${s.seed}`}
        </li>
      </ul>
      {entry.warnings.map((warning) => (
        <p key={warning} className="alert alert--warning">
          {warning}
        </p>
      ))}
      {entry.segments.length > 0 && (
        <details className="segments">
          <summary>Văn bản đã chuẩn hóa ({entry.segments.length} đoạn)</summary>
          <ol>
            {entry.segments.map((segment, i) => (
              <li key={i}>
                {segment.text}
                {segment.ipa && <code className="ipa">{segment.ipa}</code>}
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  )
}

/** tts_sach-noi-anh_khoi_20261211-143005.wav */
function downloadName(entry: ResultEntry): string {
  const slug = entry.label
    .normalize('NFD')
    .replace(/\p{M}/gu, '')
    .replace(/[đĐ]/g, 'd')
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, '-')
    .replace(/^-+|-+$/g, '')
  const d = entry.createdAt
  const pad = (n: number) => String(n).padStart(2, '0')
  const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`
  return `tts_${slug}_${stamp}.wav`
}
