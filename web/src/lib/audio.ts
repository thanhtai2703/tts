import { REFERENCE } from '../config.ts'
import { encodeWav } from './wav.ts'

export interface DecodedAudio {
  /** mono, đã đổi về sampleRate */
  samples: Float32Array
  sampleRate: number
  duration: number
}

/** Giải mã file audio (WAV, MP3, M4A, OGG, WebM… tùy trình duyệt), đổi về `sampleRate` và trộn các kênh về mono. */
export async function decodeAudio(blob: Blob, sampleRate: number = REFERENCE.sampleRate): Promise<DecodedAudio> {
  const context = new OfflineAudioContext({ numberOfChannels: 1, length: 1, sampleRate })
  const buffer = await context.decodeAudioData(await blob.arrayBuffer())
  const samples = new Float32Array(buffer.length)
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const channel = buffer.getChannelData(c)
    for (let i = 0; i < channel.length; i++) samples[i] += channel[i] / buffer.numberOfChannels
  }
  return { samples, sampleRate: buffer.sampleRate, duration: buffer.duration }
}

/** Đổi audio bất kỳ thành WAV mono 22 050 Hz như dữ liệu train, để backend chỉ phải đọc WAV. */
export async function toWav(blob: Blob): Promise<{ wav: Blob; duration: number }> {
  const { samples, sampleRate, duration } = await decodeAudio(blob)
  return { wav: encodeWav(samples, sampleRate), duration }
}

/** Thu hồi object URL do trình duyệt tạo (blob:); URL của backend thì bỏ qua. */
export function releaseAudioUrl(url: string): void {
  if (url.startsWith('blob:')) URL.revokeObjectURL(url)
}
