import { useCallback, useEffect, useState } from 'react'
import { api, errorMessage, type ServerInfo, type VoiceCatalog } from '../api/index.ts'

interface BackendState {
  info?: ServerInfo
  catalog?: VoiceCatalog
  error?: string
}

/** Tải thông tin mô hình và danh sách giọng khi mở trang; reload để thử lại khi lỗi */
export function useBackend() {
  const [state, setState] = useState<BackendState>({})
  const [round, setRound] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    Promise.all([api.getInfo(controller.signal), api.getVoices(controller.signal)]).then(
      ([info, catalog]) => {
        if (!controller.signal.aborted) setState({ info, catalog })
      },
      (error: unknown) => {
        if (!controller.signal.aborted) setState({ error: errorMessage(error) })
      },
    )
    return () => controller.abort()
  }, [round])

  const reload = useCallback(() => {
    setState({})
    setRound((r) => r + 1)
  }, [])

  return { ...state, reload }
}
