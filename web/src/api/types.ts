/**
 * Kiểu dữ liệu giao diện dùng khi nói chuyện với backend. Đây là hợp đồng để viết backend (FastAPI): tên trường trên
 * đường truyền là snake_case, xem README mục "Hợp đồng API" và api/http.ts.
 */

/**
 * Chế độ sinh, cùng giá trị với --che-do của _demo_moi/tools_vi/app.py:
 * - id_audio: chọn giọng; mô hình nhận ID và audio mẫu cố định của giọng (chế độ chính);
 * - id: chỉ ID, không audio mẫu (dùng ở tab So sánh);
 * - audio: audio mẫu (zero-shot); ID rỗng, giọng lấy từ audio mẫu.
 */
export type SynthesisMode = 'id_audio' | 'id' | 'audio'

/** Tham số sinh người dùng chỉnh được */
export interface SynthesisSettings {
  /** 1 = tốc độ mặc định của giọng; lớn hơn là nhanh hơn (backend: length_scale của giọng / speed) */
  speed: number
  /** temperature của nhiễu đầu vào bộ giải mã */
  temperature: number
  /** số bước ODE */
  steps: number
  /** null = ngẫu nhiên; cố định thì cùng văn bản, cùng cài đặt cho cùng kết quả */
  seed: number | null
}

/** Giá trị mặc định của cấu hình web, do backend gửi */
export type ModelDefaults = Omit<SynthesisSettings, 'seed'>

export interface ServerInfo {
  /** tên checkpoint đang nạp */
  model: string
  /** cpu hoặc cuda */
  device: string
  sampleRate: number
  /** checkpoint có nhánh audio mẫu; không có thì chỉ dùng được chế độ id */
  hasReferenceBranch: boolean
  maxTextChars: number
  defaults: ModelDefaults
}

/** Phong cách đọc: nhãn của một nhóm giọng (sách nói, tin tức, podcast, giọng địa phương) */
export interface Style {
  /** mã phong cách, như cột phong_cach của speakers.tsv: Audiobook, News, Podcast... */
  id: string
  /** tên hiển thị: Sách nói, Tin tức... */
  label: string
  description?: string
}

export interface Voice {
  /** ID của giọng trong speakers.tsv, đưa thẳng vào mô hình */
  id: number
  /** tên hiển thị; giọng lấy từ YouTube dùng tên ẩn danh khi đưa lên công khai (KE_HOACH mục 7) */
  name: string
  styleId: string
  gender?: 'nam' | 'nu'
  /** số giờ dữ liệu huấn luyện của giọng */
  hours?: number
  description?: string
  /** giọng đề xuất của phong cách, được chọn sẵn khi đổi phong cách */
  recommended?: boolean
  /** audio nghe thử ngắn */
  previewUrl?: string
}

export interface VoiceCatalog {
  styles: Style[]
  voices: Voice[]
}

export interface SynthesisRequest {
  /** văn bản thô, có thể chứa thẻ nhịp [ngắt], [nhấn]…[/nhấn]; backend chuẩn hóa số, ngày tháng */
  text: string
  mode: SynthesisMode
  /** id_audio, id: giọng được chọn. audio: không gửi file thì backend dùng audio mẫu đã lưu của giọng này */
  voiceId?: number
  /** chế độ audio: audio mẫu tải lên hoặc thu (WAV mono 22 050 Hz, đã đổi trong trình duyệt) */
  referenceAudio?: Blob
  settings: SynthesisSettings
}

/** Backend tự lấy khoảng 3 s có tiếng nói trong audio mẫu (tools_vi/audio_mau.py) */
export interface ReferenceInfo {
  /** độ dài audio nhận được (giây) */
  durationS: number
  /** đoạn được dùng bắt đầu ở giây này */
  startS: number
  /** độ dài đoạn được dùng (khoảng 3 s) */
  usedS: number
  /** tỉ lệ tiếng nói trong đoạn được dùng, 0–1 */
  speechRatio: number
  /** lời nhắc, ví dụ audio ít tiếng nói nên thu lại */
  warnings: string[]
}

/** Một đoạn được sinh riêng (backend gộp câu thành đoạn gần độ dài clip train) */
export interface SynthesisSegment {
  /** văn bản đã chuẩn hóa: số, ngày tháng đã đọc thành chữ */
  text: string
  /** phiên âm IPA đưa vào mô hình */
  ipa?: string
}

export interface SynthesisResult {
  /** đường dẫn file WAV kết quả */
  audioUrl: string
  /** độ dài âm thanh (giây) */
  durationS: number
  /** thời gian sinh trên máy chủ (giây) */
  elapsedS: number
  segments: SynthesisSegment[]
  /** vocoder đã dùng (giọng đã học: HiFi-GAN tinh chỉnh; audio mẫu tải lên: universal) */
  vocoder?: string
  /** chỉ có ở chế độ audio khi có file audio mẫu */
  reference?: ReferenceInfo
  warnings: string[]
}

/** Các hàm giao diện cần. Có hai bản: api/http.ts (backend thật) và api/mock.ts (giả lập) */
export interface TtsApi {
  getInfo(signal?: AbortSignal): Promise<ServerInfo>
  getVoices(signal?: AbortSignal): Promise<VoiceCatalog>
  analyzeReference(audio: Blob, signal?: AbortSignal): Promise<ReferenceInfo>
  synthesize(request: SynthesisRequest, signal?: AbortSignal): Promise<SynthesisResult>
}

/** Lỗi trả về từ backend; message là câu tiếng Việt để hiện cho người dùng */
export class ApiError extends Error {
  status: number

  constructor(message: string, status = 0) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError'
}

export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message
  if (error instanceof Error) return `Lỗi: ${error.message}`
  return 'Đã xảy ra lỗi không rõ.'
}
