import type { SynthesisSettings } from './api/types.ts'

/**
 * mock: backend giả lập chạy ngay trong trình duyệt (âm thanh là tiếng bíp, như `app.py --fake`), để làm giao diện khi
 * chưa có backend; http: gọi backend thật qua API_BASE. Đặt bằng VITE_API_MODE; không đặt thì dev = mock, bản build = http.
 */
export const API_MODE: 'mock' | 'http' = (() => {
  const mode = import.meta.env.VITE_API_MODE
  if (mode === 'mock' || mode === 'http') return mode
  return import.meta.env.DEV ? 'mock' : 'http'
})()

export const API_BASE: string = import.meta.env.VITE_API_BASE || '/api'

/**
 * Chỉ dùng khi backend chưa gửi giá trị mặc định (/api/info). Cấu hình web đã chốt: T 0,3, 10 bước ODE
 * (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, "Quy ước đo chung").
 */
export const FALLBACK_SETTINGS: SynthesisSettings = { speed: 1, temperature: 0.3, steps: 10, seed: null }

/** Giới hạn các thanh trượt, như _demo_moi/tools_vi/app.py */
export const SLIDERS = {
  speed: { min: 0.7, max: 1.4, step: 0.05 },
  temperature: { min: 0.3, max: 1, step: 0.01 },
  steps: { min: 2, max: 30, step: 1 },
} as const

/** Audio mẫu: tải 3–10 s, hệ thống tự lấy 3 s có tiếng nói (docs/KE_HOACH_KHOA_LUAN.md mục 7) */
export const REFERENCE = {
  minSeconds: 3,
  /** dài hơn vẫn nhận, chỉ nhắc */
  maxSeconds: 10,
  /** thu âm tự dừng sau chừng này giây */
  recordSeconds: 10,
  maxFileBytes: 20 * 1024 * 1024,
  /** đổi về WAV mono 22 050 Hz như dữ liệu train trước khi gửi */
  sampleRate: 22050,
} as const

/** Số lần đọc giữ lại để nghe lại trên trang */
export const HISTORY_SIZE = 6
