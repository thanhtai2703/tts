import { useEffect, useRef, useState, type DragEvent as ReactDragEvent } from 'react'
import { api, errorMessage, type ReferenceInfo } from '../api/index.ts'
import { REFERENCE } from '../config.ts'
import { useRecorder } from '../hooks/useRecorder.ts'
import { toWav } from '../lib/audio.ts'
import { formatNumber, formatPercent, formatSeconds } from '../lib/format.ts'

/** Audio mẫu đã nhận: đã đổi sang WAV mono 22 050 Hz, kèm kết quả kiểm của backend */
export interface ReferenceAudio {
  file: File
  /** object URL để nghe lại */
  url: string
  /** tên file gốc, hoặc "Bản thu từ micro" */
  name: string
  durationS: number
  analysis?: ReferenceInfo
  /** backend chưa kiểm được: vẫn đọc được, chỉ thiếu thông tin */
  analysisError?: string
}

interface Props {
  value: ReferenceAudio | null
  onChange: (value: ReferenceAudio | null) => void
  consent: boolean
  onConsentChange: (consent: boolean) => void
}

/** Tải file hoặc thu từ micro một đoạn 5–10 s; kiểm độ dài, đổi sang WAV, nhờ backend kiểm 3 s được dùng */
export function ReferenceAudioInput({ value, onChange, consent, onConsentChange }: Props) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string>()
  const [dragging, setDragging] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const latest = useRef(value)

  useEffect(() => {
    latest.current = value
  })

  const replace = (next: ReferenceAudio | null) => {
    if (latest.current) URL.revokeObjectURL(latest.current.url)
    latest.current = next
    onChange(next)
  }

  const accept = async (blob: Blob, name: string) => {
    setError(undefined)
    if (blob.size > REFERENCE.maxFileBytes) {
      setError(`File lớn hơn ${REFERENCE.maxFileBytes / 1024 / 1024} MB.`)
      return
    }
    setBusy(true)
    try {
      let converted: { wav: Blob; duration: number }
      try {
        converted = await toWav(blob)
      } catch {
        setError('Không đọc được file audio. Hãy dùng WAV, MP3, M4A hoặc OGG.')
        return
      }
      if (converted.duration < REFERENCE.minSeconds) {
        setError(
          `Audio mẫu chỉ dài ${formatSeconds(converted.duration)}, cần ít nhất ${REFERENCE.minSeconds} s. ` +
            'Nên đọc liền 5–10 s.',
        )
        return
      }
      const file = new File([converted.wav], 'audio_mau.wav', { type: 'audio/wav' })
      let analysis: ReferenceInfo | undefined
      let analysisError: string | undefined
      try {
        analysis = await api.analyzeReference(file)
      } catch (e) {
        analysisError = errorMessage(e)
      }
      replace({ file, url: URL.createObjectURL(file), name, durationS: converted.duration, analysis, analysisError })
    } finally {
      setBusy(false)
    }
  }

  const recorder = useRecorder(REFERENCE.recordSeconds, (audio) => accept(audio, 'Bản thu từ micro'))
  const recording = recorder.status === 'recording'
  const locked = busy || recorder.status !== 'idle'

  const onDrop = (event: ReactDragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragging(false)
    const file = event.dataTransfer.files[0]
    if (file && !locked) void accept(file, file.name)
  }

  const shownError = error ?? recorder.error

  return (
    <div className="reference">
      <div className="label">Audio mẫu</div>
      <p className="hint">
        Đọc liền 5–10 s bằng giọng tự nhiên, phòng yên, không nhạc nền. Hệ thống tự lấy 3 s có tiếng nói.
      </p>

      {value ? (
        <div className="reference__loaded">
          <div className="reference__row">
            <strong title={value.name}>{value.name}</strong>
            <span className="muted">{formatSeconds(value.durationS)}</span>
            <button type="button" className="btn btn--small btn--ghost" disabled={locked} onClick={() => replace(null)}>
              Đổi
            </button>
          </div>
          <audio className="player" controls src={value.url} />
          {value.analysis && (
            <p className="hint">
              Dùng {formatSeconds(value.analysis.usedS)} bắt đầu từ giây {formatNumber(value.analysis.startS)} · tiếng
              nói {formatPercent(value.analysis.speechRatio)}
            </p>
          )}
          {value.durationS > REFERENCE.maxSeconds && (
            <p className="alert alert--info">Audio dài hơn {REFERENCE.maxSeconds} s: hệ thống chỉ dùng 3 s.</p>
          )}
          {value.analysis?.warnings.map((warning) => (
            <p key={warning} className="alert alert--warning">
              {warning}
            </p>
          ))}
          {value.analysisError && (
            <p className="alert alert--warning">Chưa kiểm được audio mẫu: {value.analysisError}</p>
          )}
        </div>
      ) : (
        <div
          className={dragging ? 'dropzone is-dragging' : 'dropzone'}
          onDragOver={(event) => {
            event.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          <div className="dropzone__buttons">
            <button type="button" className="btn" disabled={locked} onClick={() => fileInput.current?.click()}>
              Chọn file
            </button>
            {recording ? (
              <button type="button" className="btn btn--danger" onClick={recorder.stop}>
                ■ Dừng thu · {formatNumber(recorder.seconds)} s
              </button>
            ) : (
              <button type="button" className="btn" disabled={locked} onClick={() => void recorder.start()}>
                ● Thu âm
              </button>
            )}
          </div>
          <span className="hint">
            hoặc kéo thả file vào đây · WAV, MP3, M4A, OGG · thu tối đa {REFERENCE.recordSeconds} s
          </span>
          {recording && (
            <progress max={REFERENCE.recordSeconds} value={recorder.seconds} aria-label="Thời gian đã thu" />
          )}
          <input
            ref={fileInput}
            type="file"
            accept="audio/*"
            hidden
            onChange={(event) => {
              const file = event.target.files?.[0]
              event.target.value = ''
              if (file) void accept(file, file.name)
            }}
          />
        </div>
      )}

      {busy && (
        <p className="status" role="status">
          <span className="spinner" aria-hidden="true" /> Đang xử lý audio mẫu…
        </p>
      )}
      {shownError && <p className="alert alert--error">{shownError}</p>}

      <label className="checkbox">
        <input type="checkbox" checked={consent} onChange={(event) => onConsentChange(event.target.checked)} />
        <span>
          Tôi xác nhận audio mẫu là giọng của tôi hoặc của người đã đồng ý cho dùng, và chỉ dùng kết quả cho nghiên cứu.
        </span>
      </label>
    </div>
  )
}
