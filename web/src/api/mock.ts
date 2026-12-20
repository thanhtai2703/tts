/**
 * Backend giả lập chạy ngay trong trình duyệt, như `app.py --fake`: để làm và xem giao diện khi chưa có backend thật.
 * - Danh sách giọng theo data/matcha/ct/speakers_demo_ct.tsv (5 giọng web hiện tại).
 * - Âm thanh là tiếng bíp, mỗi từ một tiếng, mỗi giọng một cao độ. Thẻ nhịp được mô phỏng thô: [ngắt] chèn khoảng
 *   lặng, [nhấn] dài và to hơn, [chậm]/[nhanh] đổi độ dài. Không chuẩn hóa số, không có IPA.
 * - Kiểm audio mẫu bằng năng lượng đơn giản, không phải cách chọn 3 s thật của tools_vi/audio_mau.py.
 */
import { decodeAudio, type DecodedAudio } from '../lib/audio.ts'
import { checkTags, parseTaggedWords, splitSentences, stripTags } from '../lib/tags.ts'
import { concatSamples, encodeWav } from '../lib/wav.ts'
import {
  ApiError,
  type ReferenceInfo,
  type ServerInfo,
  type SynthesisRequest,
  type TtsApi,
  type Voice,
  type VoiceCatalog,
} from './types.ts'

const SR = 22050
/** Dưới mức này thì nhắc thu lại (AM_TIENG_NOI_TOI_THIEU của app.py, rút từ đợt đo Z1) */
const MIN_SPEECH_RATIO = 0.85
/** Giây ngừng của [ngắt] không ghi số theo phong cách (NGAT_MAC_DINH, NGAT_KHAC của synth_checkpoints.py) */
const PAUSE_BY_STYLE: Record<string, number> = { Audiobook: 0.71, News: 0.32 }
const PAUSE_OTHER = 0.5

const INFO: ServerInfo = {
  model: 'giả lập (chưa nối mô hình)',
  device: 'trình duyệt',
  sampleRate: SR,
  hasReferenceBranch: true,
  maxTextChars: 5000,
  defaults: { speed: 1, temperature: 0.3, steps: 10 },
}

const CATALOG: VoiceCatalog = {
  styles: [
    { id: 'Audiobook', label: 'Sách nói', description: 'Giọng đọc truyện, sách nói.' },
    { id: 'News', label: 'Tin tức', description: 'Giọng đọc bản tin.' },
  ],
  // Tên và số giờ như speakers_demo_ct.tsv. Giọng đề xuất do backend quyết; ở đây lấy giọng đầu mỗi phong cách.
  voices: [
    { id: 0, name: 'anh_khoi', styleId: 'Audiobook', hours: 2.94, recommended: true },
    { id: 1, name: 'hong_nhung', styleId: 'Audiobook', hours: 6.93 },
    { id: 2, name: 'manh_tuan', styleId: 'Audiobook', hours: 8.86 },
    { id: 3, name: 'news_01', styleId: 'News', hours: 5.19, recommended: true },
    { id: 4, name: 'news_02', styleId: 'News', hours: 4.29 },
  ],
}

export const mockApi: TtsApi = {
  async getInfo(signal) {
    await sleep(200, signal)
    return structuredClone(INFO)
  },

  async getVoices(signal) {
    await sleep(250, signal)
    return {
      styles: structuredClone(CATALOG.styles),
      voices: CATALOG.voices.map((v) => ({ ...v, previewUrl: previewUrl(v) })),
    }
  },

  async analyzeReference(audio, signal) {
    const info = await analyze(audio)
    await sleep(300, signal)
    return info
  },

  async synthesize(request, signal) {
    const t0 = performance.now()
    const text = request.text.trim()
    if (!text) throw new ApiError('Chưa nhập văn bản.', 400)
    if (text.length > INFO.maxTextChars) throw new ApiError(`Văn bản dài hơn ${INFO.maxTextChars} ký tự.`, 400)
    const tagError = checkTags(text).find((issue) => issue.severity === 'error')
    if (tagError) throw new ApiError(tagError.message, 400)
    const voice = CATALOG.voices.find((v) => v.id === request.voiceId)
    let reference: ReferenceInfo | undefined
    if (request.mode === 'audio') {
      if (request.referenceAudio) reference = await analyze(request.referenceAudio)
      else if (!voice) throw new ApiError('Chưa có audio mẫu: tải lên hoặc thu 5–10 s giọng cần bắt chước.', 400)
    } else if (!voice) {
      throw new ApiError('Chưa chọn giọng.', 400)
    }
    const segments = segmentsOf(text)
    const samples = render(segments, request, voice)
    const durationS = samples.length / SR
    await sleep(Math.min(4000, 300 + 150 * durationS), signal) // giả thời gian sinh để thấy trạng thái chờ
    return {
      audioUrl: URL.createObjectURL(encodeWav(samples, SR)),
      durationS,
      elapsedS: (performance.now() - t0) / 1000,
      segments: segments.map((s) => ({ text: stripTags(s) })),
      // universal chỉ cho audio mẫu tải lên; giọng đã học (kể cả "chỉ audio mẫu" ở tab So sánh) dùng bản tinh chỉnh
      vocoder: request.referenceAudio ? 'HiFi-GAN universal (giả lập)' : 'HiFi-GAN tinh chỉnh (giả lập)',
      reference,
      warnings: reference?.warnings ?? [],
    }
  },
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const abort = () => reject(new DOMException('Đã hủy', 'AbortError'))
    if (signal?.aborted) return abort()
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    function onAbort() {
      clearTimeout(timer)
      abort()
    }
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

/** Gộp câu liền nhau thành đoạn 80–250 ký tự như split_text của app.py, để số đoạn gần với backend thật */
function segmentsOf(text: string): string[] {
  const out: string[] = []
  for (const paragraph of text.split(/\n+/)) {
    const group: string[] = []
    for (const sentence of splitSentences(paragraph)) {
      const last = group.at(-1)
      if (last !== undefined) {
        const joined = `${last} ${sentence}`
        if (joined.length <= 250 && (last.length < 80 || joined.length <= 180)) {
          group[group.length - 1] = joined
          continue
        }
      }
      group.push(sentence)
    }
    out.push(...group)
  }
  return out
}

/** Mỗi giọng một cao độ, như FakeEngine của app.py */
const pitchOf = (voice: Voice | undefined) => (voice ? 220 + 55 * voice.id : 180)

function render(segments: string[], request: SynthesisRequest, voice: Voice | undefined): Float32Array {
  const zeroShot = request.mode === 'audio'
  const scale = 1 / request.settings.speed
  const f0 = zeroShot ? 180 : pitchOf(voice)
  const pause = zeroShot ? PAUSE_OTHER : (PAUSE_BY_STYLE[voice?.styleId ?? ''] ?? PAUSE_OTHER)
  const parts: Float32Array[] = []
  let k = 0
  for (const segment of segments) {
    for (const word of parseTaggedWords(segment)) {
      parts.push(tone(f0 * (1 + 0.06 * Math.sin(1.7 * k++)), 0.2 * scale * word.rate, word.emphasis ? 0.25 : 0.18))
      let gap = 0.05
      if (/[,;:]$/.test(word.text)) gap = 0.25
      else if (/[.!?…]$/.test(word.text)) gap = 0.45
      if (word.pauseAfter !== undefined) gap = word.pauseAfter ?? pause
      parts.push(silence(gap * scale))
    }
    parts.push(silence(0.4 * scale)) // nghỉ giữa các đoạn (GAP_SENTENCE của app.py)
  }
  return concatSamples(parts)
}

function tone(freq: number, seconds: number, amplitude: number): Float32Array {
  const n = Math.max(2, Math.round(seconds * SR))
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const envelope = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1))
    const phase = (2 * Math.PI * freq * i) / SR
    out[i] = amplitude * envelope * (0.75 * Math.sin(phase) + 0.25 * Math.sin(2 * phase))
  }
  return out
}

const silence = (seconds: number) => new Float32Array(Math.max(0, Math.round(seconds * SR)))

const previews = new Map<number, string>()

/** Audio nghe thử giả: vài tiếng bíp ở cao độ của giọng */
function previewUrl(voice: Voice): string {
  let url = previews.get(voice.id)
  if (!url) {
    const f0 = pitchOf(voice)
    const notes = [1, 1.12, 0.94, 1.05, 0.9].flatMap((k) => [tone(f0 * k, 0.16, 0.18), silence(0.05)])
    url = URL.createObjectURL(encodeWav(concatSamples(notes), SR))
    previews.set(voice.id, url)
  }
  return url
}

/** Chọn cửa sổ 3 s có nhiều khung tiếng nói nhất, theo năng lượng khung 20 ms */
async function analyze(audio: Blob): Promise<ReferenceInfo> {
  let decoded: DecodedAudio
  try {
    decoded = await decodeAudio(audio, SR)
  } catch {
    throw new ApiError('Không đọc được file audio.', 400)
  }
  const { samples, duration } = decoded
  const hop = Math.round(0.02 * SR)
  const db: number[] = []
  for (let i = 0; i + hop <= samples.length; i += hop) {
    let energy = 0
    for (let j = i; j < i + hop; j++) energy += samples[j] * samples[j]
    db.push(10 * Math.log10(energy / hop + 1e-12))
  }
  const peak = db.reduce((a, b) => Math.max(a, b), -Infinity)
  const speech = db.map((d) => d > peak - 35 && d > -55) // có tiếng nói: cách đỉnh dưới 35 dB và to hơn −55 dBFS
  const win = Math.min(speech.length, Math.round(3 / 0.02))
  let best = 0
  let bestStart = 0
  let count = 0
  for (let i = 0; i < speech.length; i++) {
    if (speech[i]) count++
    if (i >= win && speech[i - win]) count--
    if (i >= win - 1 && count > best) {
      best = count
      bestStart = i - win + 1
    }
  }
  const ratio = win > 0 ? best / win : 0
  const warnings: string[] = []
  if (duration < 3) warnings.push('Audio mẫu ngắn hơn 3 s, giọng sẽ kém giống: nên thu lại, đọc liền 5–10 s.')
  else if (ratio < MIN_SPEECH_RATIO) warnings.push('Audio mẫu ít tiếng nói, giọng sẽ kém giống: nên thu lại, đọc liền 5–10 s.')
  return { durationS: duration, startS: bestStart * 0.02, usedS: win * 0.02, speechRatio: ratio, warnings }
}
