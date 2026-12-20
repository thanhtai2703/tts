import { useEffect, useRef } from 'react'
import { releaseAudioUrl } from '../lib/audio.ts'

/** Thu hồi object URL của các bản sinh không còn trên trang (lịch sử bị cắt bớt, chạy so sánh mới) để giải phóng bộ nhớ */
export function useReleaseUrls(urls: readonly string[]): void {
  const known = useRef(new Set<string>())
  useEffect(() => {
    const live = new Set(urls)
    for (const url of known.current) {
      if (!live.has(url)) {
        releaseAudioUrl(url)
        known.current.delete(url)
      }
    }
    for (const url of live) known.current.add(url)
  })
}
