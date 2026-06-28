import type { GenerationState } from '../types/events'

interface Props {
  gen: GenerationState
  isActive: boolean
}

const DIFFICULTY_LABELS: Record<number, string> = {
  0: 'FLAT', 1: 'STONES', 2: 'SLOPES', 3: 'COMPLEX', 4: 'EXPERT',
}

const ACTION_CFG: Record<string, { icon: string; border: string; text: string; shadow: string }> = {
  promote_complexity:          { icon: '▲', border: 'border-px-green',  text: 'text-px-green',  shadow: 'shadow-pixel-green' },
  retry_reward_or_more_training:{ icon: '↺', border: 'border-px-yellow', text: 'text-px-yellow', shadow: 'shadow-pixel-yellow' },
  rollback_or_simplify:        { icon: '▼', border: 'border-px-red',    text: 'text-px-red',    shadow: 'shadow-pixel-red' },
  repair_world:                { icon: '⚒', border: 'border-px-purple', text: 'text-px-purple', shadow: 'shadow-pixel' },
}

export function GenerationHeader({ gen, isActive }: Props) {
  const diffLabel = DIFFICULTY_LABELS[gen.difficulty] ?? `D${gen.difficulty}`
  const action = gen.decision ? ACTION_CFG[gen.decision.action] : null
  const borderClass = isActive
    ? 'border-px-blue shadow-pixel-blue'
    : action
    ? `${action.border} ${action.shadow}`
    : 'border-px-ink shadow-pixel'

  return (
    <div id={`gen-${gen.genNum}`}
         className={`border-3 ${borderClass} bg-px-paper px-5 py-4 mb-4 animate-slide-in`}>
      <div className="flex items-center justify-between gap-3 flex-wrap">
        {/* Left */}
        <div className="flex items-center gap-3">
          {/* Pixel generation badge */}
          <div className="border-3 border-px-ink bg-px-blue text-white font-pixel text-base w-10 h-10 flex items-center justify-center shadow-pixel-sm flex-shrink-0">
            G{gen.genNum}
          </div>

          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <span className="font-pixel text-px-ink text-base">
                GEN {gen.genNum}<span className="text-px-muted">/{gen.totalGens}</span>
              </span>
              {isActive && (
                <span className="font-pixel text-base text-px-blue animate-blink">● LIVE</span>
              )}
              {gen.isComplete && action && (
                <span className={`font-pixel text-base ${action.text}`}>
                  {action.icon} {gen.decision?.action.replace(/_/g, ' ').toUpperCase()}
                </span>
              )}
            </div>
            <div className="text-base text-px-muted font-mono mt-0.5">
              {gen.templateId.toUpperCase()} · D{gen.difficulty}/{gen.maxDifficulty} [{diffLabel}]
            </div>
          </div>
        </div>

        {/* Difficulty bar */}
        <div className="flex items-center gap-2 min-w-[120px]">
          <div className="flex-1 h-3 border-2 border-px-ink bg-px-bg overflow-hidden">
            {Array.from({ length: gen.maxDifficulty + 1 }, (_, i) => (
              <span
                key={i}
                className={`inline-block h-full ${i < gen.difficulty ? 'bg-px-blue' : i === gen.difficulty ? 'bg-px-cyan' : 'bg-transparent'}`}
                style={{ width: `${100 / (gen.maxDifficulty + 1)}%` }}
              />
            ))}
          </div>
          <span className="font-pixel text-base text-px-muted whitespace-nowrap">
            {gen.difficulty}/{gen.maxDifficulty}
          </span>
        </div>
      </div>

      {/* Decision */}
      {gen.isComplete && gen.decision && (
        <div className={`mt-3 pt-3 border-t-2 border-px-border text-base`}>
          <span className={`font-pixel ${action?.text ?? 'text-px-muted'}`}>
            {action?.icon} {gen.decision.action.replace(/_/g, ' ').toUpperCase()}
          </span>
          <span className="text-px-muted font-mono ml-2">→ D{gen.decision.target_difficulty}</span>
          <p className="text-base text-px-muted font-mono mt-1 italic">"{gen.decision.reason}"</p>
        </div>
      )}

      {/* Lessons */}
      {gen.isComplete && gen.lessons.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {gen.lessons.map((l, i) => (
            <span key={i} className="px-tag bg-px-yellow text-px-ink" title={l.lesson_text}>
              💡 {l.lesson_type}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
