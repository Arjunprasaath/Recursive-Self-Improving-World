import type {
  PhaseState,
  WorldSpecData,
  ValidationData,
  RewardSpecData,
  EvaluationData,
} from '../types/events'
import { VideoPanel } from './VideoPanel'

// ── Shared helpers ───────────────────────────────────────────────────────────

function PxTag({ text, color = 'ink' }: { text: string; color?: string }) {
  const palette: Record<string, string> = {
    ink:    'border-px-ink bg-px-paper text-px-ink',
    blue:   'border-px-blue bg-px-blue text-white',
    green:  'border-px-green bg-px-green text-white',
    red:    'border-px-red bg-px-red text-white',
    yellow: 'border-px-yellow bg-px-yellow text-px-ink',
    purple: 'border-px-purple bg-px-purple text-white',
    muted:  'border-px-border bg-px-bg text-px-muted',
  }
  return (
    <span className={`inline-block border-2 font-pixel text-base px-2 py-0.5 ${palette[color] ?? palette.ink}`}
          style={{ boxShadow: '1px 1px 0 0 #1a1207' }}>
      {text}
    </span>
  )
}

function Label({ children }: { children: React.ReactNode }) {
  return <div className="font-pixel text-base text-px-muted uppercase tracking-widest mb-2">{children}</div>
}

function CodeBlock({ code }: { code: string }) {
  const lines = code.split('\n')
  return (
    <div className="border-2 border-px-ink" style={{ boxShadow: '3px 3px 0 0 #1a1207' }}>
      {/* Titlebar */}
      <div className="flex items-center justify-between px-3 py-1.5 bg-px-ink">
        <span className="font-pixel text-base text-px-bg">compute_reward.py</span>
        <button
          className="font-pixel text-base text-px-green hover:text-white"
          onClick={() => navigator.clipboard.writeText(code)}
        >
          [COPY]
        </button>
      </div>
      {/* Code */}
      <div className="overflow-auto max-h-56 bg-px-paper p-3">
        <pre className="text-base font-mono text-px-ink leading-relaxed">
          {lines.map((line, i) => (
            <div key={i} className="flex gap-3">
              <span className="text-px-muted select-none text-right w-6 flex-shrink-0">{i + 1}</span>
              <span>{colorLine(line)}</span>
            </div>
          ))}
        </pre>
      </div>
    </div>
  )
}

function colorLine(line: string): React.ReactNode {
  // Strip comment
  const commentIdx = line.indexOf('#')
  if (commentIdx !== -1) {
    return (
      <>
        <span>{line.slice(0, commentIdx)}</span>
        <span className="text-px-muted italic">{line.slice(commentIdx)}</span>
      </>
    )
  }
  // Highlight keywords
  const KW = /\b(def|return|if|else|elif|for|in|not|and|or|import|from|True|False|None|float|int|str|lambda|obs|info)\b/g
  const parts: React.ReactNode[] = []
  let last = 0, key = 0
  let m: RegExpExecArray | null
  while ((m = KW.exec(line)) !== null) {
    if (m.index > last) parts.push(<span key={key++}>{line.slice(last, m.index)}</span>)
    parts.push(<span key={key++} className="text-px-blue font-semibold">{m[0]}</span>)
    last = m.index + m[0].length
  }
  if (last < line.length) parts.push(<span key={key++}>{line.slice(last)}</span>)
  return parts.length ? <>{parts}</> : <>{line}</>
}

function MetricsGrid({ metrics }: { metrics: Record<string, number | boolean | string> }) {
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
      {Object.entries(metrics).map(([k, v]) => {
        const numVal = typeof v === 'number' ? v : null
        const color = typeof v === 'boolean'
          ? (v ? 'text-px-red' : 'text-px-green')
          : numVal !== null && numVal >= 0.7 ? 'text-px-green'
          : numVal !== null && numVal >= 0.4 ? 'text-px-yellow'
          : 'text-px-ink'
        return (
          <div key={k} className="border-2 border-px-border bg-px-bg p-2">
            <div className="font-pixel text-base text-px-muted mb-1">{k.replace(/_/g, ' ').toUpperCase()}</div>
            <div className={`font-pixel text-base ${color}`}>
              {typeof v === 'boolean' ? (v ? 'YES' : 'NO') : typeof v === 'number' ? v.toFixed(3) : String(v)}
            </div>
          </div>
        )
      })}
    </div>
  )
}

// ── Phase renderers ───────────────────────────────────────────────────────────

function WorldDesignContent({ phase }: { phase: PhaseState }) {
  const ws = phase.worldSpec as WorldSpecData | undefined
  if (!ws) return <p className="font-pixel text-base text-px-muted animate-blink">ASKING GEMINI_</p>
  return (
    <div className="space-y-4">
      <div>
        <Label>Curriculum Goal</Label>
        <p className="font-mono text-base text-px-ink italic border-l-3 border-px-blue pl-2">"{ws.curriculum_goal}"</p>
      </div>
      {ws.rationale && (
        <div>
          <Label>Gemini Rationale</Label>
          <p className="text-base text-px-muted font-mono">{ws.rationale}</p>
        </div>
      )}
      <div>
        <Label>Artifacts</Label>
        <div className="space-y-1.5">
          {ws.artifacts.map((a, i) => (
            <div key={i} className="flex items-start gap-2 text-base">
              <PxTag text={a.type} color="blue" />
              <span className="text-px-muted font-mono flex-1">{a.purpose}</span>
              <span className="text-px-muted font-mono text-base">{JSON.stringify(a.params)}</span>
            </div>
          ))}
        </div>
      </div>
      {ws.success_criteria && Object.keys(ws.success_criteria).length > 0 && (
        <div>
          <Label>Success Criteria</Label>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(ws.success_criteria).map(([k, v]) => (
              <PxTag key={k} text={`${k}:${v}`} color="muted" />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function ValidationContent({ phase }: { phase: PhaseState }) {
  const v = phase.validation as ValidationData | undefined
  if (!v) return <p className="font-pixel text-base text-px-muted animate-blink">VALIDATING_</p>
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <PxTag text={v.is_valid ? '■ VALID' : '✖ INVALID'} color={v.is_valid ? 'green' : 'red'} />
        <span className="font-mono text-base text-px-muted">STAGE: {v.stage.toUpperCase()}</span>
      </div>
      {v.errors.length > 0 && (
        <div>
          <Label>Errors</Label>
          <ul className="space-y-1">
            {v.errors.map((e, i) => (
              <li key={i} className="font-mono text-base text-px-red flex gap-2"><span>✖</span>{e}</li>
            ))}
          </ul>
        </div>
      )}
      {v.warnings.length > 0 && (
        <div>
          <Label>Warnings</Label>
          <ul className="space-y-1">
            {v.warnings.map((w, i) => (
              <li key={i} className="font-mono text-base text-px-yellow flex gap-2"><span>▲</span>{w}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

function RewardDesignContent({ phase }: { phase: PhaseState }) {
  const rs = phase.rewardSpec as RewardSpecData | undefined
  if (!rs) return <p className="font-pixel text-base text-px-muted animate-blink">DESIGNING REWARD_</p>
  return (
    <div className="space-y-4">
      <div>
        <Label>Rationale</Label>
        <p className="font-mono text-base text-px-muted italic border-l-3 border-px-purple pl-2">"{rs.rationale}"</p>
      </div>
      <div>
        <Label>Reward Function · v{rs.reward_version}</Label>
        <CodeBlock code={rs.code} />
      </div>
      {rs.allowed_inputs?.length > 0 && (
        <div>
          <Label>Allowed Inputs</Label>
          <div className="flex flex-wrap gap-1.5">
            {rs.allowed_inputs.map((inp) => <PxTag key={inp} text={inp} color="purple" />)}
          </div>
        </div>
      )}
    </div>
  )
}

function SACTrainingContent({ phase }: { phase: PhaseState; generation: number; difficulty: number }) {
  const latest = phase.trainingProgress[phase.trainingProgress.length - 1]
  const totalTs = latest?.total_timesteps ?? 30000
  const pct = latest ? Math.min(100, Math.round(latest.progress * 100)) : 0
  const filledBlocks = Math.round(pct / 5) // 20 blocks

  let device = 'GPU'
  let ckptLabel = 'FRESH MODEL'
  let isResume = false
  for (const ev of phase.outputs) {
    if (ev.data.device) { device = String(ev.data.device).toUpperCase(); break }
  }
  for (const ev of phase.outputs) {
    if (ev.data.checkpoint_label) {
      const raw = String(ev.data.checkpoint_label)
      isResume = raw.toLowerCase().startsWith('resuming')
      ckptLabel = isResume ? 'RESUMED' : 'FRESH MODEL'
      break
    }
  }

  return (
    <div className="space-y-4">
      {/* Config badges */}
      <div className="flex gap-2 flex-wrap">
        <PxTag text={`DEVICE:${device}`} color="blue" />
        <PxTag text="BATCH:4096" color="muted" />
        <PxTag text="30K STEPS" color="muted" />
        <PxTag text={ckptLabel} color={isResume ? 'purple' : 'muted'} />
      </div>

      {/* Progress only — no reward chart */}
      <div>
        <Label>Training Progress</Label>
        <div className="space-y-2">
          <div className="flex justify-between items-center">
            <span className="font-pixel text-base text-px-muted">
              {(latest?.timestep ?? 0).toLocaleString()} / {totalTs.toLocaleString()} STEPS
            </span>
            <span className="font-pixel text-base text-px-blue">{pct}%</span>
          </div>
          {/* Pixel block progress bar */}
          <div className="flex gap-0.5 items-center">
            {Array.from({ length: 20 }, (_, i) => (
              <div
                key={i}
                className={`h-4 flex-1 border border-px-ink ${i < filledBlocks ? 'bg-px-blue' : 'bg-px-bg'}`}
                style={{ imageRendering: 'pixelated' }}
              />
            ))}
          </div>
          {pct === 0 && (
            <p className="font-pixel text-base text-px-muted animate-blink">TRAINING_</p>
          )}
        </div>
      </div>
    </div>
  )
}

function EvaluationContent({ phase, generation, difficulty }: { phase: PhaseState; generation: number; difficulty: number }) {
  const ev = phase.evaluation as EvaluationData | undefined
  return (
    <div className="space-y-4">
      {/* Episode table */}
      {phase.episodes.length > 0 && (
        <div>
          <Label>Episodes ({phase.episodes.length})</Label>
          <div className="border-2 border-px-ink overflow-x-auto">
            <table className="w-full font-mono text-base">
              <thead>
                <tr className="bg-px-ink text-px-bg">
                  <th className="text-left px-2 py-1.5 font-pixel text-base">#</th>
                  <th className="text-right px-2 py-1.5 font-pixel text-base">REWARD</th>
                  {'distance' in (phase.episodes[0] ?? {}) && <th className="text-right px-2 py-1.5 font-pixel text-base">DIST</th>}
                  {'fell' in (phase.episodes[0] ?? {}) && <th className="text-center px-2 py-1.5 font-pixel text-base">FELL</th>}
                  {'success' in (phase.episodes[0] ?? {}) && <th className="text-center px-2 py-1.5 font-pixel text-base">SUCCESS</th>}
                  <th className="text-right px-2 py-1.5 font-pixel text-base">STEPS</th>
                </tr>
              </thead>
              <tbody>
                {phase.episodes.map((ep) => (
                  <tr key={ep.episode} className="border-t border-px-border even:bg-px-bg hover:bg-px-yellow/20 transition-colors">
                    <td className="px-2 py-1 text-px-muted">{ep.episode}</td>
                    <td className={`px-2 py-1 text-right font-pixel text-base ${ep.reward > 0 ? 'text-px-green' : 'text-px-red'}`}>
                      {ep.reward.toFixed(1)}
                    </td>
                    {'distance' in ep && <td className="px-2 py-1 text-right text-px-muted">{(ep.distance ?? 0).toFixed(2)}m</td>}
                    {'fell' in ep && (
                      <td className="px-2 py-1 text-center font-pixel text-base">
                        {ep.fell ? <span className="text-px-red">✖</span> : <span className="text-px-green">■</span>}
                      </td>
                    )}
                    {'success' in ep && (
                      <td className="px-2 py-1 text-center font-pixel text-base">
                        {ep.success ? <span className="text-px-green">YES</span> : <span className="text-px-muted">no</span>}
                      </td>
                    )}
                    <td className="px-2 py-1 text-right text-px-muted">{ep.steps}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Aggregate metrics */}
      {ev && (
        <div>
          <Label>Aggregate Metrics</Label>
          <MetricsGrid metrics={{ success_rate: ev.success_rate, ...ev.metrics } as Record<string, number>} />
        </div>
      )}

      {/* Gemini summary */}
      {ev?.gemini_visual_summary && (
        <div>
          <Label>Gemini Visual Summary</Label>
          <div className="border-2 border-px-ink bg-px-bg p-3" style={{ boxShadow: '2px 2px 0 0 #1a1207' }}>
            <p className="font-mono text-base text-px-ink italic leading-relaxed">"{ev.gemini_visual_summary}"</p>
            <div className="mt-2 flex items-center gap-2">
              <PxTag
                text={ev.promotion_recommendation.toUpperCase()}
                color={ev.promotion_recommendation === 'promote' ? 'green' : ev.promotion_recommendation === 'rollback' ? 'red' : 'yellow'}
              />
              <span className="font-pixel text-base text-px-muted">CONF:{(ev.confidence * 100).toFixed(0)}%</span>
            </div>
          </div>
        </div>
      )}

      {/* Videos */}
      {phase.videosPaths.length > 0 && (
        <VideoPanel videoPaths={phase.videosPaths} episodeRewards={phase.episodeRewards} generation={generation} difficulty={difficulty} />
      )}
    </div>
  )
}

function LessonsContent({ phase }: { phase: PhaseState }) {
  const ACTION_CFG: Record<string, { icon: string; color: string }> = {
    promote_complexity:           { icon: '▲', color: 'text-px-green' },
    retry_reward_or_more_training:{ icon: '↺', color: 'text-px-yellow' },
    rollback_or_simplify:         { icon: '▼', color: 'text-px-red' },
    repair_world:                 { icon: '⚒', color: 'text-px-purple' },
  }
  const decision = phase.outputs.find(ev => ev.data.decision)?.data.decision as
    | { action: string; reason: string; target_difficulty: number } | undefined

  return (
    <div className="space-y-4">
      {decision && (
        <div>
          <Label>Curriculum Decision</Label>
          <div className="border-2 border-px-ink bg-px-bg p-3" style={{ boxShadow: '3px 3px 0 0 #1a1207' }}>
            <div className={`font-pixel text-base ${ACTION_CFG[decision.action]?.color ?? 'text-px-muted'}`}>
              {ACTION_CFG[decision.action]?.icon} {decision.action.replace(/_/g, ' ').toUpperCase()}
              <span className="text-px-muted font-mono font-normal ml-2">→ D{decision.target_difficulty}</span>
            </div>
            <p className="font-mono text-base text-px-muted mt-1 italic">"{decision.reason}"</p>
          </div>
        </div>
      )}

      {phase.lessons.length > 0 && (
        <div>
          <Label>Extracted Lessons ({phase.lessons.length})</Label>
          <div className="space-y-2">
            {phase.lessons.map((l, i) => (
              <div key={i} className="border-2 border-px-border bg-px-bg p-3">
                <div className="flex items-center gap-2 mb-1">
                  <PxTag text={l.lesson_type} color="blue" />
                  <span className="font-pixel text-base text-px-muted ml-auto">CONF:{(l.confidence*100).toFixed(0)}%</span>
                </div>
                <p className="font-mono text-base text-px-ink leading-relaxed">{l.lesson_text}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {phase.outputs.length === 0 && phase.lessons.length === 0 && (
        <p className="font-pixel text-base text-px-muted animate-blink">EXTRACTING LESSONS_</p>
      )}
    </div>
  )
}

// ── Dispatcher ────────────────────────────────────────────────────────────────

export function PhaseContent({ phase, generation, difficulty }: { phase: PhaseState; generation: number; difficulty: number }) {
  switch (phase.phaseNum) {
    case 1: return <WorldDesignContent phase={phase} />
    case 2: return <ValidationContent phase={phase} />
    case 3: return <RewardDesignContent phase={phase} />
    case 4: return <ValidationContent phase={phase} />
    case 5: return <SACTrainingContent phase={phase} generation={generation} difficulty={difficulty} />
    case 6: return <EvaluationContent phase={phase} generation={generation} difficulty={difficulty} />
    case 7: return <LessonsContent phase={phase} />
    default: return null
  }
}
