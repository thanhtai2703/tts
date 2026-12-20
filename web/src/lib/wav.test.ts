import { describe, expect, it } from 'vitest'
import { concatSamples, encodeWavBuffer } from './wav.ts'

describe('encodeWavBuffer', () => {
  it('ghi đúng phần đầu WAV PCM 16-bit mono và cắt giá trị ngoài −1…1', () => {
    const buffer = encodeWavBuffer(new Float32Array([0, 0.5, -1, 2]), 22050)
    const view = new DataView(buffer)
    const tag = (offset: number) => String.fromCharCode(...new Uint8Array(buffer, offset, 4))
    expect(buffer.byteLength).toBe(44 + 4 * 2)
    expect([tag(0), tag(8), tag(12), tag(36)]).toEqual(['RIFF', 'WAVE', 'fmt ', 'data'])
    expect(view.getUint16(22, true)).toBe(1) // mono
    expect(view.getUint32(24, true)).toBe(22050)
    expect(view.getUint16(34, true)).toBe(16)
    expect(view.getUint32(40, true)).toBe(8)
    expect([0, 1, 2, 3].map((i) => view.getInt16(44 + 2 * i, true))).toEqual([0, 16384, -32768, 32767])
  })
})

describe('concatSamples', () => {
  it('nối các đoạn theo thứ tự', () => {
    expect([...concatSamples([new Float32Array([1, 2]), new Float32Array(0), new Float32Array([3])])]).toEqual([1, 2, 3])
  })
})
