import { useMemo, useState } from 'react'
import type { ServerInfo, SynthesisRequest, SynthesisSettings, VoiceCatalog } from '../api/index.ts'
import { ModeSwitch, type MainMode } from '../components/ModeSwitch.tsx'
import { ReferenceAudioInput, type ReferenceAudio } from '../components/ReferenceAudioInput.tsx'
import { ResultPanel, type ResultEntry } from '../components/ResultPanel.tsx'
import { SettingsPanel } from '../components/SettingsPanel.tsx'
import { TextEditor } from '../components/TextEditor.tsx'
import { VoicePicker } from '../components/VoicePicker.tsx'
import { HISTORY_SIZE } from '../config.ts'
import { EXAMPLES } from '../examples.ts'
import { useReleaseUrls } from '../hooks/useReleaseUrls.ts'
import { useSynthesis } from '../hooks/useSynthesis.ts'
import { formatSeconds } from '../lib/format.ts'
import { hasTagErrors } from '../lib/tags.ts'
import { defaultVoice, stylesWithVoices } from '../lib/voices.ts'

let resultCounter = 0

interface Props {
  info: ServerInfo
  catalog: VoiceCatalog
  settings: SynthesisSettings
  onSettingsChange: (settings: SynthesisSettings) => void
}

/** Tab "Đọc văn bản": nhập văn bản, chọn giọng có sẵn hoặc đưa audio mẫu, đọc, nghe và tải */
export function SynthesizePage({ info, catalog, settings, onSettingsChange }: Props) {
  const [text, setText] = useState(EXAMPLES[0].text)
  const [mode, setMode] = useState<MainMode>('id_audio')
  const [styleId, setStyleId] = useState(() => stylesWithVoices(catalog)[0]?.id ?? '')
  const [voiceId, setVoiceId] = useState<number | null>(() => defaultVoice(catalog, styleId)?.id ?? null)
  const [reference, setReference] = useState<ReferenceAudio | null>(null)
  const [consent, setConsent] = useState(false)
  const [entries, setEntries] = useState<ResultEntry[]>([])
  const synth = useSynthesis()
  const running = synth.status === 'running'
  useReleaseUrls(entries.map((entry) => entry.audioUrl))

  const voice = catalog.voices.find((v) => v.id === voiceId)

  /** Lý do chưa đọc được; null là đọc được */
  const blocker = useMemo(() => {
    if (!text.trim()) return 'Nhập văn bản cần đọc.'
    if (text.length > info.maxTextChars) return `Văn bản dài hơn ${info.maxTextChars.toLocaleString('vi-VN')} ký tự.`
    if (hasTagErrors(text)) return 'Sửa lỗi thẻ nhịp trước khi đọc.'
    if (mode === 'id_audio' && !voice) return 'Chọn một giọng.'
    if (mode === 'audio' && !reference) return 'Tải lên hoặc thu audio mẫu.'
    if (mode === 'audio' && !consent) return 'Đánh dấu ô xác nhận quyền dùng giọng trong audio mẫu.'
    return null
  }, [text, info.maxTextChars, mode, voice, reference, consent])

  const read = async (alternate = false) => {
    if (blocker || running) return
    const nextVoice = alternate ? catalog.voices.find((v) => v.id !== voiceId && v.styleId === styleId)
      ?? catalog.voices.find((v) => v.id !== voiceId) : voice
    const chosen = alternate && entries[0] ? entries[0].settings : settings
    const takeSettings = { ...chosen, seed: chosen.seed ?? Math.floor(Math.random() * 2 ** 31) }
    let request: SynthesisRequest
    let label: string
    if (mode === 'audio' && reference) {
      request = { text, mode: 'audio', referenceAudio: reference.file, settings: takeSettings }
      label = `Audio mẫu · ${reference.name}`
    } else if (mode === 'id_audio' && nextVoice) {
      request = { text, mode: 'id_audio', voiceId: nextVoice.id, settings: takeSettings }
      const styleLabel = catalog.styles.find((s) => s.id === nextVoice.styleId)?.label ?? nextVoice.styleId
      label = `${styleLabel} · ${nextVoice.name}`
    } else {
      return
    }
    if (alternate && nextVoice) {
      setVoiceId(nextVoice.id)
      setStyleId(nextVoice.styleId)
    }
    const result = await synth.run(request)
    if (!result) return
    const entry: ResultEntry = { ...result, id: `r${++resultCounter}`, createdAt: new Date(), label, text, voiceId: request.voiceId, settings: takeSettings }
    setEntries((old) => [entry, ...old].slice(0, HISTORY_SIZE))
  }

  return (
    <div className="workspace">
      <section className="panel studio-sheet" aria-label="Tổng hợp giọng nói">
        <div className="workspace__controls" aria-label="Giọng và cài đặt">
          <ModeSwitch value={mode} onChange={setMode} audioAvailable={info.hasReferenceBranch} />
          {mode === 'id_audio' ? (
            <VoicePicker
              catalog={catalog}
              styleId={styleId}
              voiceId={voiceId}
              onChange={(nextStyle, nextVoice) => {
                setStyleId(nextStyle)
                setVoiceId(nextVoice)
              }}
            />
          ) : (
            <ReferenceAudioInput value={reference} onChange={setReference} consent={consent} onConsentChange={setConsent} />
          )}
          <SettingsPanel value={settings} defaults={info.defaults} onChange={onSettingsChange} />
        </div>
        <section className="workspace__text">
          <TextEditor id="doc-text" rows={4} value={text} onChange={setText} maxChars={info.maxTextChars} onSubmit={() => void read()} />
        </section>

        <div className="actions">
          {running ? (
            <button type="button" className="btn btn--large btn--danger-outline" onClick={synth.cancel}>
              Hủy · {formatSeconds(synth.elapsed)}
            </button>
          ) : (
            <button type="button" className="btn btn--large btn--primary" disabled={blocker !== null} onClick={() => void read()}>
              ▶ Đọc thử
            </button>
          )}
          {!running && blocker && <p className="hint">{blocker}</p>}
        </div>
      </section>

      <div className="workspace__result">
        <ResultPanel entries={entries} running={running} elapsed={synth.elapsed} error={synth.error}
          onAlternate={mode === 'id_audio' && catalog.voices.length > 1 && entries[0]?.text === text && entries[0].voiceId === voiceId ? () => void read(true) : undefined} />
      </div>
    </div>
  )
}
