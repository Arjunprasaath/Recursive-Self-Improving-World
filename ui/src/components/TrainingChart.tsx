import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine } from 'recharts'
import type { TrainingProgressData } from '../types/events'

interface Props {
  data: TrainingProgressData[]
  totalTimesteps: number
}

interface TooltipPayload {
  value: number
  payload?: { timestep: number }
}

function PixelTooltip({ active, payload }: { active?: boolean; payload?: TooltipPayload[] }) {
  if (!active || !payload?.length) return null
  const p = payload[0]
  return (
    <div className="border-2 border-px-ink bg-px-paper px-3 py-2 shadow-pixel-sm font-mono text-[10px]">
      <div className="text-px-muted">STEP <span className="text-px-ink">{p.payload?.timestep?.toLocaleString()}</span></div>
      <div className="text-px-muted">REWARD <span className="text-px-green font-pixel text-[9px]">{p.value?.toFixed(1)}</span></div>
    </div>
  )
}

export function TrainingChart({ data, totalTimesteps }: Props) {
  if (data.length === 0) {
    return (
      <div className="h-20 border-2 border-px-border flex items-center justify-center">
        <span className="font-pixel text-[8px] text-px-muted animate-blink">WAITING FOR DATA_</span>
      </div>
    )
  }

  const latest = data[data.length - 1]
  const maxR = Math.max(...data.map((d) => d.mean_reward), 1)
  const minR = Math.min(...data.map((d) => d.mean_reward), 0)
  const pct = Math.min(100, Math.round(latest.progress * 100))

  // Pixel-art style progress bar
  const filledBlocks = Math.round(pct / 5)   // 20 blocks total

  return (
    <div className="space-y-2">
      {/* Stats row */}
      <div className="flex justify-between items-center">
        <span className="font-pixel text-[8px] text-px-muted">
          {latest.timestep.toLocaleString()} / {totalTimesteps.toLocaleString()} STEPS
        </span>
        <span className="font-pixel text-[9px] text-px-green">{latest.mean_reward.toFixed(1)} REWARD</span>
      </div>

      {/* Pixel progress bar */}
      <div className="flex gap-0.5 items-center">
        {Array.from({ length: 20 }, (_, i) => (
          <div
            key={i}
            className={`h-3 flex-1 border border-px-ink ${i < filledBlocks ? 'bg-px-blue' : 'bg-px-bg'}`}
            style={{ imageRendering: 'pixelated' }}
          />
        ))}
        <span className="font-pixel text-[8px] text-px-blue ml-1">{pct}%</span>
      </div>

      {/* Reward curve */}
      <div className="border-2 border-px-ink bg-px-bg p-1">
        <ResponsiveContainer width="100%" height={70}>
          <LineChart data={data} margin={{ top: 2, right: 4, bottom: 2, left: 0 }}>
            <XAxis dataKey="timestep" hide />
            <YAxis domain={[minR - 5, maxR + 5]} hide />
            <Tooltip content={<PixelTooltip />} />
            {minR < 0 && <ReferenceLine y={0} stroke="#c8bfa0" strokeDasharray="4 2" />}
            <Line
              type="stepAfter"
              dataKey="mean_reward"
              stroke="#1a5cff"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
