import type { SynthesisMode } from '../api/index.ts'

/** Hai chế độ của sản phẩm; chế độ "chỉ ID" chỉ dùng ở tab So sánh */
export type MainMode = Extract<SynthesisMode, 'id_audio' | 'audio'>

const OPTIONS: { value: MainMode; title: string }[] = [
  { value: 'id_audio', title: 'Chọn giọng có sẵn' },
  { value: 'audio', title: 'Giọng mới từ audio mẫu' },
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
              {disabled && <span className="option-card__desc">Mô hình chưa hỗ trợ audio mẫu</span>}
            </label>
          )
        })}
      </div>
    </fieldset>
  )
}
