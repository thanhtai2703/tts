import type { SynthesisMode } from '../api/index.ts'

/** Hai chế độ của sản phẩm; chế độ "chỉ ID" chỉ dùng ở tab So sánh */
export type MainMode = Extract<SynthesisMode, 'id_audio' | 'audio'>

const OPTIONS: { value: MainMode; title: string; description: string }[] = [
  { value: 'id_audio', title: 'Chọn giọng có sẵn', description: 'Chọn phong cách, rồi chọn giọng đã học' },
  { value: 'audio', title: 'Giọng mới từ audio mẫu', description: 'Tải lên hoặc thu 5–10 s giọng cần bắt chước' },
]

interface Props {
  value: MainMode
  onChange: (mode: MainMode) => void
  /** checkpoint có nhánh audio mẫu */
  audioAvailable: boolean
}

export function ModeSwitch({ value, onChange, audioAvailable }: Props) {
  return (
    <fieldset>
      <legend className="label">Chế độ</legend>
      <div className="segmented">
        {OPTIONS.map((option) => {
          const disabled = option.value === 'audio' && !audioAvailable
          const classes = ['option-card', value === option.value && 'is-active', disabled && 'is-disabled']
          return (
            <label key={option.value} className={classes.filter(Boolean).join(' ')}>
              <input
                type="radio"
                name="mode"
                className="visually-hidden"
                checked={value === option.value}
                disabled={disabled}
                onChange={() => onChange(option.value)}
              />
              <span className="option-card__title">{option.title}</span>
              <span className="option-card__desc">
                {disabled ? 'Mô hình đang nạp không có nhánh audio mẫu' : option.description}
              </span>
            </label>
          )
        })}
      </div>
    </fieldset>
  )
}
