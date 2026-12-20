import { useId } from 'react'
import type { ModelDefaults, SynthesisSettings } from '../api/index.ts'
import { SLIDERS } from '../config.ts'
import { formatNumber } from '../lib/format.ts'

const MAX_SEED = 2 ** 31 - 1

interface Props {
  value: SynthesisSettings
  defaults: ModelDefaults
  onChange: (value: SynthesisSettings) => void
}

/** Tốc độ; phần Nâng cao: temperature, số bước ODE, seed */
export function SettingsPanel({ value, defaults, onChange }: Props) {
  const seedId = useId()
  const set = <K extends keyof SynthesisSettings>(key: K, v: SynthesisSettings[K]) => onChange({ ...value, [key]: v })
  const isDefault =
    value.speed === defaults.speed &&
    value.temperature === defaults.temperature &&
    value.steps === defaults.steps &&
    value.seed === null

  return (
    <div className="settings">
      <Slider
        label="Tốc độ"
        display={`×${formatNumber(value.speed, 2)}`}
        hint="1,00 là tốc độ tự nhiên của giọng; lớn hơn là nhanh hơn."
        {...SLIDERS.speed}
        value={value.speed}
        onChange={(v) => set('speed', v)}
      />
      <details className="advanced">
        <summary>Nâng cao</summary>
        <Slider
          label="Temperature"
          display={formatNumber(value.temperature, 2)}
          hint="Thấp: rõ chữ hơn. Cao: biến thiên hơn, dễ rè."
          {...SLIDERS.temperature}
          value={value.temperature}
          onChange={(v) => set('temperature', v)}
        />
        <Slider
          label="Số bước ODE"
          display={String(value.steps)}
          hint="Nhiều bước hơn: mịn hơn nhưng chậm hơn."
          {...SLIDERS.steps}
          value={value.steps}
          onChange={(v) => set('steps', v)}
        />
        <div className="field">
          <label className="label" htmlFor={seedId}>
            Seed
          </label>
          <div className="seed-row">
            <input
              id={seedId}
              type="number"
              inputMode="numeric"
              min={0}
              max={MAX_SEED}
              step={1}
              placeholder="Ngẫu nhiên"
              value={value.seed ?? ''}
              onChange={(event) => {
                const raw = event.target.value
                set('seed', raw === '' ? null : Math.min(MAX_SEED, Math.max(0, Math.trunc(Number(raw)) || 0)))
              }}
            />
            <button
              type="button"
              className="btn btn--small btn--ghost"
              disabled={value.seed === null}
              onClick={() => set('seed', null)}
            >
              Ngẫu nhiên
            </button>
          </div>
          <p className="hint">Cố định seed thì cùng văn bản, cùng cài đặt cho cùng kết quả.</p>
        </div>
        <button
          type="button"
          className="btn btn--small btn--ghost"
          disabled={isDefault}
          onClick={() => onChange({ ...defaults, seed: null })}
        >
          Khôi phục mặc định
        </button>
      </details>
    </div>
  )
}

interface SliderProps {
  label: string
  display: string
  hint?: string
  min: number
  max: number
  step: number
  value: number
  onChange: (value: number) => void
}

function Slider({ label, display, hint, min, max, step, value, onChange }: SliderProps) {
  const id = useId()
  return (
    <div className="field">
      <div className="field__row">
        <label className="label" htmlFor={id}>
          {label}
        </label>
        <output className="value" htmlFor={id}>
          {display}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      {hint && <p className="hint">{hint}</p>}
    </div>
  )
}
