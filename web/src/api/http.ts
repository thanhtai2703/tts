import { API_BASE } from '../config.ts'
import {
  ApiError,
  isAbortError,
  type ReferenceInfo,
  type ServerInfo,
  type SynthesisResult,
  type TtsApi,
  type VoiceCatalog,
} from './types.ts'

// Gọi backend thật. Đường truyền dùng snake_case như phía Python; các hàm doc* đổi sang kiểu của giao diện.
// Python trả None thành null trong JSON, nên mọi trường không bắt buộc đều nhận cả null.

interface WireInfo {
  model: string
  device: string
  sample_rate: number
  has_reference_branch: boolean
  max_text_chars: number
  defaults: { speed: number; temperature: number; steps: number }
}

interface WireVoice {
  id: number
  name: string
  style_id: string
  gender?: 'nam' | 'nu' | null
  hours?: number | null
  description?: string | null
  recommended?: boolean | null
  preview_url?: string | null
}

interface WireCatalog {
  styles: { id: string; label: string; description?: string | null }[]
  voices: WireVoice[]
}

interface WireReference {
  duration_s: number
  start_s: number
  used_s: number
  speech_ratio: number
  warnings?: string[] | null
}

interface WireResult {
  audio_url: string
  duration_s: number
  elapsed_s: number
  segments: { text: string; ipa?: string | null }[]
  vocoder?: string | null
  reference?: WireReference | null
  warnings?: string[] | null
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  let res: Response
  try {
    res = await fetch(API_BASE + path, init)
  } catch (error) {
    if (isAbortError(error)) throw error
    throw new ApiError('Không kết nối được backend. Kiểm tra backend đã chạy chưa.')
  }
  if (!res.ok) throw new ApiError(await readError(res), res.status)
  return (await res.json()) as T
}

/** FastAPI trả lỗi dạng {"detail": "..."}; lỗi kiểm tra dữ liệu dạng {"detail": [{"msg": "..."}]} */
async function readError(res: Response): Promise<string> {
  try {
    const body: unknown = await res.json()
    const detail = (body as { detail?: unknown } | null)?.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) return detail.map((d) => (d as { msg?: string } | null)?.msg ?? String(d)).join('; ')
  } catch {
    // thân lỗi không phải JSON
  }
  return `Máy chủ báo lỗi (HTTP ${res.status}).`
}

function docReference(w: WireReference): ReferenceInfo {
  return {
    durationS: w.duration_s,
    startS: w.start_s,
    usedS: w.used_s,
    speechRatio: w.speech_ratio,
    warnings: w.warnings ?? [],
  }
}

function docResult(w: WireResult): SynthesisResult {
  return {
    audioUrl: w.audio_url,
    durationS: w.duration_s,
    elapsedS: w.elapsed_s,
    segments: w.segments.map((s) => ({ text: s.text, ipa: s.ipa ?? undefined })),
    vocoder: w.vocoder ?? undefined,
    reference: w.reference ? docReference(w.reference) : undefined,
    warnings: w.warnings ?? [],
  }
}

/** Bản thu không có tên file: đặt tên để backend biết là WAV */
function fileName(blob: Blob): string {
  return blob instanceof File && blob.name ? blob.name : 'audio_mau.wav'
}

export const httpApi: TtsApi = {
  async getInfo(signal): Promise<ServerInfo> {
    const w = await call<WireInfo>('/info', { signal })
    return {
      model: w.model,
      device: w.device,
      sampleRate: w.sample_rate,
      hasReferenceBranch: w.has_reference_branch,
      maxTextChars: w.max_text_chars,
      defaults: w.defaults,
    }
  },

  async getVoices(signal): Promise<VoiceCatalog> {
    const w = await call<WireCatalog>('/voices', { signal })
    return {
      styles: w.styles.map((s) => ({ id: s.id, label: s.label, description: s.description ?? undefined })),
      voices: w.voices.map((v) => ({
        id: v.id,
        name: v.name,
        styleId: v.style_id,
        gender: v.gender ?? undefined,
        hours: v.hours ?? undefined,
        description: v.description ?? undefined,
        recommended: v.recommended ?? undefined,
        previewUrl: v.preview_url ?? undefined,
      })),
    }
  },

  async analyzeReference(audio, signal) {
    const form = new FormData()
    form.set('reference_audio', audio, fileName(audio))
    return docReference(await call<WireReference>('/reference/analyze', { method: 'POST', body: form, signal }))
  },

  async synthesize(request, signal) {
    const s = request.settings
    const form = new FormData()
    form.set('text', request.text)
    form.set('mode', request.mode)
    if (request.voiceId !== undefined) form.set('voice_id', String(request.voiceId))
    form.set('speed', String(s.speed))
    form.set('temperature', String(s.temperature))
    form.set('steps', String(s.steps))
    if (s.seed !== null) form.set('seed', String(s.seed))
    if (request.referenceAudio) form.set('reference_audio', request.referenceAudio, fileName(request.referenceAudio))
    return docResult(await call<WireResult>('/synthesize', { method: 'POST', body: form, signal }))
  },
}
