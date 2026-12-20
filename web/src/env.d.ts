// Biến môi trường riêng của giao diện (đặt trong .env.*, xem README)
interface ImportMetaEnv {
  /** mock: backend giả lập trong trình duyệt; http: backend thật qua /api. Không đặt: dev = mock, bản build = http */
  readonly VITE_API_MODE?: string
  /** Gốc đường dẫn API, mặc định /api */
  readonly VITE_API_BASE?: string
}
