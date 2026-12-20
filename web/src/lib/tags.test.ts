import { describe, expect, it } from 'vitest'
import { checkTags, hasTags, insertTag, parseTaggedWords, splitSentences, stripTags } from './tags.ts'

const errors = (text: string) => checkTags(text).filter((issue) => issue.severity === 'error')

describe('checkTags: cùng luật với tach_the, text_to_ipa_the của vi_frontend.py', () => {
  it.each([
    // SELFTEST_THE của vi_frontend.py
    'Mẹ ơi, [nhấn]con[/nhấn] về [ngắt] rồi đây.',
    '[chậm]Ngày xưa, ở một làng nọ[/chậm] có hai anh em[ngắt 0,6] sống với nhau.',
    'Có [nhanh]2 người[/nhanh] đến[ngắt].',
    // không thẻ; chữ hoa; không dấu; hai thẻ khác loại chồng nhau
    'Không có thẻ nào.',
    '[NHẤN]Hoa[/Nhấn] và [nhan]khong dau[/nhan].',
    '[chậm]Một [nhấn]hai[/nhấn] ba[/chậm].',
  ])('nhận: %s', (text) => {
    expect(errors(text)).toEqual([])
  })

  it.each([
    // bốn ca lỗi trong selftest của vi_frontend.py
    'Mẹ [nhấn]ơi.',
    'Mẹ ơi[/chậm].',
    '[nhấn][/nhấn]Mẹ ơi.',
    '[ngắt][/ngắt]',
    // thẻ vượt qua ranh giới câu; lồng cùng loại
    '[nhấn]Câu một. Câu hai[/nhấn].',
    '[chậm]a [chậm]b[/chậm] c[/chậm].',
  ])('báo lỗi: %s', (text) => {
    expect(errors(text).length).toBeGreaterThan(0)
  })

  it('cảnh báo ngoặc vuông không phải thẻ, không chặn gửi', () => {
    expect(checkTags('Xin chào [nhan manh].').map((issue) => issue.severity)).toEqual(['warning'])
  })
})

describe('tách câu, bỏ thẻ', () => {
  it('tách theo dòng và dấu kết câu như split_text', () => {
    expect(splitSentences('Câu một. Câu hai!\nĐoạn mới… hết')).toEqual(['Câu một.', 'Câu hai!', 'Đoạn mới…', 'hết'])
  })

  it('bỏ thẻ, giữ chữ và dấu câu', () => {
    expect(stripTags('Có [nhanh]2 người[/nhanh] đến[ngắt].')).toBe('Có 2 người đến.')
    expect(stripTags('Mẹ ơi, [nhấn]con[/nhấn] về [ngắt] rồi đây.')).toBe('Mẹ ơi, con về rồi đây.')
  })

  it('nhận ra có thẻ hay không', () => {
    expect(hasTags('Mẹ [ngắt 0,6] ơi.')).toBe(true)
    expect(hasTags('Mẹ [ơi].')).toBe(false)
  })
})

describe('parseTaggedWords', () => {
  it('gắn hệ số độ dài, nhấn và chỗ ngừng vào từng từ', () => {
    const words = parseTaggedWords('Mẹ ơi, [nhấn]con[/nhấn] về [ngắt 0,6] rồi [chậm 1,5]đây[/chậm] [ngắt] nhé.')
    expect(words.map((w) => [w.text, w.rate, w.emphasis, w.pauseAfter])).toEqual([
      ['Mẹ', 1, false, undefined],
      ['ơi,', 1, false, undefined],
      ['con', 1.2, true, undefined],
      ['về', 1, false, 0.6],
      ['rồi', 1, false, undefined],
      ['đây', 1.5, false, null],
      ['nhé.', 1, false, undefined],
    ])
  })
})

describe('insertTag', () => {
  it('bao quanh phần đang chọn và giữ phần đó được chọn', () => {
    expect(insertTag('Mẹ ơi con về', 6, 9, 'nhan')).toEqual({
      value: 'Mẹ ơi [nhấn]con[/nhấn] về',
      selectionStart: 12,
      selectionEnd: 15,
    })
  })

  it('để khoảng trắng hai đầu vùng chọn ra ngoài thẻ', () => {
    expect(insertTag('Mẹ ơi con về', 5, 10, 'nhan').value).toBe('Mẹ ơi [nhấn]con[/nhấn] về')
  })

  it('chưa chọn gì: đặt con trỏ giữa hai thẻ', () => {
    expect(insertTag('ab', 1, 1, 'cham')).toEqual({ value: 'a[chậm][/chậm]b', selectionStart: 7, selectionEnd: 7 })
  })

  it('[ngắt] chèn tại con trỏ, thêm khoảng trắng khi cần', () => {
    expect(insertTag('anh em sống', 6, 6, 'ngat')).toEqual({
      value: 'anh em [ngắt] sống',
      selectionStart: 13,
      selectionEnd: 13,
    })
  })
})
