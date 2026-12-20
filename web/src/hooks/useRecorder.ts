import { useCallback, useEffect, useRef, useState } from 'react'

export type RecorderStatus = 'idle' | 'waiting' | 'recording' | 'processing'

/**
 * Thu âm từ micro bằng MediaRecorder, tự dừng sau maxSeconds. Bản thu gốc (WebM, OGG hoặc MP4 tùy trình duyệt) được
 * chuyển cho onDone. Trình duyệt chỉ cho dùng micro khi trang mở qua localhost hoặc https.
 */
export function useRecorder(maxSeconds: number, onDone: (audio: Blob) => void | Promise<void>) {
  const [status, setStatus] = useState<RecorderStatus>('idle')
  const [seconds, setSeconds] = useState(0)
  const [error, setError] = useState<string>()
  const recorder = useRef<MediaRecorder | null>(null)
  const done = useRef(onDone)

  useEffect(() => {
    done.current = onDone
  })

  // rời trang khi đang thu: tắt micro, bỏ bản thu
  useEffect(
    () => () => {
      const rec = recorder.current
      if (rec && rec.state !== 'inactive') {
        rec.onstop = null
        rec.stop()
        rec.stream.getTracks().forEach((track) => track.stop())
      }
    },
    [],
  )

  const stop = useCallback(() => {
    if (recorder.current?.state === 'recording') recorder.current.stop()
  }, [])

  const start = useCallback(async () => {
    setError(undefined)
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setError('Trình duyệt không cho thu âm ở trang này: cần mở trang qua localhost hoặc https.')
      return
    }
    setStatus('waiting')
    let stream: MediaStream
    try {
      // Tắt xử lý của trình duyệt để giữ nguyên âm sắc; backend tự chỉnh độ to về −20 LUFS như dữ liệu train
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      })
    } catch {
      setError('Không mở được micro: hãy cho phép trang dùng micro.')
      setStatus('idle')
      return
    }
    const rec = new MediaRecorder(stream)
    const chunks: Blob[] = []
    const t0 = performance.now()
    const timer = window.setInterval(() => {
      const s = (performance.now() - t0) / 1000
      setSeconds(Math.min(s, maxSeconds))
      if (s >= maxSeconds && rec.state === 'recording') rec.stop()
    }, 100)
    rec.ondataavailable = (event) => {
      if (event.data.size > 0) chunks.push(event.data)
    }
    rec.onstop = async () => {
      window.clearInterval(timer)
      stream.getTracks().forEach((track) => track.stop())
      recorder.current = null
      setStatus('processing')
      try {
        await done.current(new Blob(chunks, { type: rec.mimeType }))
      } finally {
        setStatus('idle')
      }
    }
    recorder.current = rec
    setSeconds(0)
    rec.start()
    setStatus('recording')
  }, [maxSeconds])

  return { status, seconds, error, start, stop }
}
