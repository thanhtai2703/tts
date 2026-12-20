import { useState } from 'react'
import type { ServerInfo, SynthesisSettings } from './api/index.ts'
import { API_MODE, FALLBACK_SETTINGS } from './config.ts'
import { useBackend } from './hooks/useBackend.ts'
import { ComparePage } from './pages/ComparePage.tsx'
import { SynthesizePage } from './pages/SynthesizePage.tsx'

type TabId = 'doc' | 'so-sanh'

const TABS: { id: TabId; label: string }[] = [
  { id: 'doc', label: 'Đọc văn bản' },
  { id: 'so-sanh', label: 'So sánh' },
]

export default function App() {
  const backend = useBackend()
  const [tab, setTab] = useState<TabId>('doc')
  // null: người dùng chưa chỉnh gì, dùng mặc định backend gửi
  const [edited, setEdited] = useState<SynthesisSettings | null>(null)
  const settings = edited ?? (backend.info ? { ...backend.info.defaults, seed: null } : FALLBACK_SETTINGS)

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <img src={`${import.meta.env.BASE_URL}favicon.svg`} alt="" width={40} height={40} />
          <div>
            <h1 className="brand__title">TTS tiếng Việt nhiều giọng</h1>
            <p className="brand__sub">Matcha-TTS cải tiến · chọn giọng theo phong cách · đọc bằng giọng mới từ audio mẫu</p>
          </div>
        </div>
        <ServerStatus info={backend.info} error={backend.error} />
      </header>

      {API_MODE === 'mock' && (
        <p className="banner">
          Đang chạy <strong>giả lập</strong>: chưa nối mô hình, âm thanh chỉ là tiếng bíp. Khi có backend, chạy{' '}
          <code>npm run dev:api</code>.
        </p>
      )}

      <nav className="tabs" role="tablist" aria-label="Chức năng">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            id={`tab-${t.id}`}
            aria-controls={`panel-${t.id}`}
            aria-selected={tab === t.id}
            className="tab"
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      <main className="app-main">
        {backend.error ? (
          <div className="panel boot-error">
            <p className="alert alert--error">{backend.error}</p>
            <button type="button" className="btn" onClick={backend.reload}>
              Thử lại
            </button>
          </div>
        ) : !backend.info || !backend.catalog ? (
          <p className="loading" role="status">
            <span className="spinner" aria-hidden="true" /> Đang tải danh sách giọng…
          </p>
        ) : (
          <>
            {/* Hai tab cùng được giữ trên trang (chỉ ẩn đi) để không mất văn bản, giọng đã chọn và kết quả khi đổi tab */}
            <div role="tabpanel" id="panel-doc" aria-labelledby="tab-doc" hidden={tab !== 'doc'}>
              <SynthesizePage
                info={backend.info}
                catalog={backend.catalog}
                settings={settings}
                onSettingsChange={setEdited}
              />
            </div>
            <div role="tabpanel" id="panel-so-sanh" aria-labelledby="tab-so-sanh" hidden={tab !== 'so-sanh'}>
              <ComparePage info={backend.info} catalog={backend.catalog} settings={settings} />
            </div>
          </>
        )}
      </main>

      <footer className="app-footer">
        Chỉ phục vụ nghiên cứu học thuật phi thương mại. Không dùng để giả mạo danh tính hay tạo nội dung sai lệch.
      </footer>
    </div>
  )
}

function ServerStatus({ info, error }: { info?: ServerInfo; error?: string }) {
  if (error) return <span className="chip chip--error">Mất kết nối backend</span>
  if (!info) return <span className="chip">Đang kết nối…</span>
  return (
    <span className="chip chip--ok" title="Mô hình đang nạp · thiết bị">
      {info.model} · {info.device}
    </span>
  )
}
