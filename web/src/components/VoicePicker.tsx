import { useEffect, useRef, useState } from 'react'
import type { Voice, VoiceCatalog } from '../api/index.ts'
import { formatNumber } from '../lib/format.ts'
import { defaultVoice, stylesWithVoices, voicesOfStyle } from '../lib/voices.ts'

interface Props {
  catalog: VoiceCatalog
  styleId: string
  voiceId: number | null
  onChange: (styleId: string, voiceId: number | null) => void
}

/** Bước 1 chọn phong cách, bước 2 chọn giọng trong phong cách đó; đổi phong cách thì chọn sẵn giọng đề xuất */
export function VoicePicker({ catalog, styleId, voiceId, onChange }: Props) {
  const styles = stylesWithVoices(catalog)
  const style = styles.find((s) => s.id === styleId)
  const preview = usePreview()

  return (
    <div className="voice-picker">
      <fieldset className="field">
        <legend className="label">
          <span className="step">1</span>Phong cách
        </legend>
        <div className="style-tabs">
          {styles.map((s) => (
            <label key={s.id} className={s.id === styleId ? 'style-tab is-active' : 'style-tab'}>
              <input
                type="radio"
                name="style"
                className="visually-hidden"
                checked={s.id === styleId}
                onChange={() => onChange(s.id, defaultVoice(catalog, s.id)?.id ?? null)}
              />
              {s.label}
              <span className="style-tab__count">{voicesOfStyle(catalog, s.id).length}</span>
            </label>
          ))}
        </div>
        {style?.description && <p className="hint">{style.description}</p>}
      </fieldset>
      <fieldset className="field">
        <legend className="label">
          <span className="step">2</span>Giọng
        </legend>
        <div className="voice-grid">
          {voicesOfStyle(catalog, styleId).map((voice) => (
            <VoiceCard
              key={voice.id}
              voice={voice}
              active={voice.id === voiceId}
              onSelect={() => onChange(styleId, voice.id)}
              preview={preview}
            />
          ))}
        </div>
      </fieldset>
    </div>
  )
}

interface CardProps {
  voice: Voice
  active: boolean
  onSelect: () => void
  preview: ReturnType<typeof usePreview>
}

function VoiceCard({ voice, active, onSelect, preview }: CardProps) {
  const url = voice.previewUrl
  return (
    <div className={active ? 'voice-card is-active' : 'voice-card'}>
      <label className="voice-card__main">
        <input type="radio" name="voice" className="visually-hidden" checked={active} onChange={onSelect} />
        <span className="voice-card__name">{voice.name}</span>
        <span className="voice-card__meta">
          {voice.recommended && <span className="badge badge--accent">Đề xuất</span>}
          {voice.gender && <span className="badge">{voice.gender === 'nam' ? 'Nam' : 'Nữ'}</span>}
          {voice.hours !== undefined && <span className="badge">{formatNumber(voice.hours, 1)} giờ dữ liệu</span>}
        </span>
        {voice.description && <span className="voice-card__desc">{voice.description}</span>}
      </label>
      {url && (
        <button
          type="button"
          className="btn btn--small btn--ghost voice-card__preview"
          aria-label={`Nghe thử giọng ${voice.name}`}
          onClick={() => preview.toggle(url)}
        >
          {preview.playing === url ? '■ Dừng' : '▶ Nghe thử'}
        </button>
      )}
    </div>
  )
}

/** Phát một audio nghe thử tại một thời điểm */
function usePreview() {
  const audio = useRef<HTMLAudioElement | null>(null)
  const [playing, setPlaying] = useState<string | null>(null)

  useEffect(() => () => audio.current?.pause(), [])

  const toggle = (url: string) => {
    audio.current?.pause()
    if (playing === url) {
      setPlaying(null)
      return
    }
    const element = new Audio(url)
    element.onended = () => setPlaying(null)
    audio.current = element
    setPlaying(url)
    element.play().catch(() => setPlaying(null))
  }

  return { playing, toggle }
}
