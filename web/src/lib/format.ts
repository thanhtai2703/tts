const formatters = new Map<number, Intl.NumberFormat>()

/** Số kiểu Việt: dấu phẩy thập phân, dấu chấm phân nhóm (1.250,5) */
export function formatNumber(x: number, digits = 1): string {
  let f = formatters.get(digits)
  if (!f) {
    f = new Intl.NumberFormat('vi-VN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
    formatters.set(digits, f)
  }
  return f.format(x)
}

/** 4,5 s; từ một phút trở lên: 1 phút 05 s */
export function formatSeconds(seconds: number): string {
  if (seconds < 59.95) return `${formatNumber(seconds, 1)} s`
  const total = Math.round(seconds)
  return `${Math.floor(total / 60)} phút ${String(total % 60).padStart(2, '0')} s`
}

export function formatPercent(ratio: number): string {
  return `${Math.round(ratio * 100)} %`
}

export function formatClock(date: Date): string {
  return date.toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
}
