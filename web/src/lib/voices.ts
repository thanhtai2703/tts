import type { Style, Voice, VoiceCatalog } from '../api/types.ts'

/** Phong cách có ít nhất một giọng, theo thứ tự backend gửi */
export function stylesWithVoices(catalog: VoiceCatalog): Style[] {
  return catalog.styles.filter((style) => catalog.voices.some((v) => v.styleId === style.id))
}

export function voicesOfStyle(catalog: VoiceCatalog, styleId: string): Voice[] {
  return catalog.voices.filter((v) => v.styleId === styleId)
}

/** Giọng được chọn sẵn khi đổi phong cách: giọng đề xuất, không có thì giọng đầu tiên */
export function defaultVoice(catalog: VoiceCatalog, styleId: string): Voice | undefined {
  const voices = voicesOfStyle(catalog, styleId)
  return voices.find((v) => v.recommended) ?? voices[0]
}
