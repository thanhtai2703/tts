import { API_MODE } from '../config.ts'
import { httpApi } from './http.ts'
import { mockApi } from './mock.ts'
import type { TtsApi } from './types.ts'

/** API giao diện dùng: backend giả lập hoặc backend thật, theo VITE_API_MODE (config.ts) */
export const api: TtsApi = API_MODE === 'mock' ? mockApi : httpApi

export * from './types.ts'
