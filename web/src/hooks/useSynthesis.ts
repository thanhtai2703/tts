import { useCallback, useEffect, useRef, useState } from 'react'
import { api, errorMessage, isAbortError, type SynthesisRequest, type SynthesisResult } from '../api/index.ts'
import { releaseAudioUrl } from '../lib/audio.ts'

export type SynthesisStatus = 'idle' | 'running' | 'done' | 'error'

/** Một yêu cầu đọc tại một thời điểm: trạng thái, thời gian đã chờ, hủy. Gửi yêu cầu mới thì hủy yêu cầu cũ. */
export function useSynthesis() {
  const [status, setStatus] = useState<SynthesisStatus>('idle')
  const [error, setError] = useState<string>()
  const [elapsed, setElapsed] = useState(0)
  const active = useRef<AbortController | null>(null)

  useEffect(() => () => active.current?.abort(), [])

  const run = useCallback(async (request: SynthesisRequest): Promise<SynthesisResult | null> => {
    active.current?.abort()
    const controller = new AbortController()
    active.current = controller
    const isActive = () => active.current === controller
    setStatus('running')
    setError(undefined)
    setElapsed(0)
    const t0 = performance.now()
    const timer = window.setInterval(() => {
      if (isActive()) setElapsed((performance.now() - t0) / 1000)
    }, 100)
    try {
      const result = await api.synthesize(request, controller.signal)
      if (!isActive()) {
        releaseAudioUrl(result.audioUrl)
        return null
      }
      setStatus('done')
      return result
    } catch (e) {
      if (isActive()) {
        if (isAbortError(e)) {
          setStatus('idle')
        } else {
          setError(errorMessage(e))
          setStatus('error')
        }
      }
      return null
    } finally {
      window.clearInterval(timer)
      if (isActive()) active.current = null
    }
  }, [])

  const cancel = useCallback(() => active.current?.abort(), [])

  return { status, error, elapsed, run, cancel }
}
