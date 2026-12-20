import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

// Giao diện gọi backend qua đường dẫn /api. Với `npm run dev:api` và `npm run preview`, Vite chuyển tiếp /api tới backend
// FastAPI, mặc định http://127.0.0.1:8000 (đổi bằng biến môi trường BACKEND_URL hoặc dòng BACKEND_URL=... trong .env.local).
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const proxy = { '/api': { target: env.BACKEND_URL || 'http://127.0.0.1:8000', changeOrigin: true } }
  return {
    plugins: [react()],
    server: { port: 5173, proxy },
    preview: { port: 4173, proxy },
  }
})
