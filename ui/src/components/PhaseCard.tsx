import { useState, useEffect } from 'react'
import type { PhaseState } from '../types/events'
import { PhaseContent } from './PhaseContent'

interface Props {
  phase: PhaseState
  generation: number
  difficulty: number
  defaultExpanded?: boolean
}

const STATUS_CFG = {
  pending: {
    dot: 'bg-px-border border-px-border',
    box: 'border-px-border',
    shadow: 'shadow-none',
    label: '···',
    labelColor: 'text-px-muted',
  },
  running: {
    dot: 'bg-px-blue border-px-blue animate-blink',
    box: 'border-px-blue',
    shadow: 'shadow-pixel-blue',
    label: 'RUN',
    labelColor: 'text-px-blue',
  },
  success: {
    dot: 'bg-px-green border-px-green',
    box: 'border-px-green',
    shadow: 'shadow-pixel-green',
    label: 'OK',
    labelColor: 'text-px-green',
  },
  error: {
    dot: 'bg-px-red border-px-red',
    box: 'border-px-red',
    shadow: 'shadow-pixel-red',
    label: 'ERR',
    labelColor: 'text-px-red',
  },
  skipped: {
    dot: 'bg-px-muted border-px-muted',
    box: 'border-px-border',
    shadow: 'shadow-none',
    label: 'SKIP',
    labelColor: 'text-px-muted',
  },
}

export function PhaseCard({ phase, generation, difficulty, defaultExpanded = false }: Props) {
  const [expanded, setExpanded] = useState(defaultExpanded || phase.status === 'running')
  const cfg = STATUS_CFG[phase.status]

  useEffect(() => {
    if (phase.status === 'running') setExpanded(true)
  }, [phase.status])

  const hasContent =
    phase.worldSpec || phase.validation || phase.rewardSpec ||
    phase.trainingProgress.length > 0 || phase.episodes.length > 0 ||
    phase.evaluation || phase.videosPaths.length > 0 || phase.outputs.length > 0

  return (
    <div className={`border-3 ${cfg.box} ${cfg.shadow} bg-px-paper ${phase.status !== 'pending' ? 'animate-slide-in' : 'opacity-60'}`}>
      {/* Header row */}
      <button
        className="w-full flex items-center gap-3 px-3 py-2.5 text-left hover:bg-px-bg/50 transition-colors"
        onClick={() => hasContent && setExpanded((e) => !e)}
        disabled={!hasContent && phase.status === 'pending'}
      >
        {/* Status square (pixel art style) */}
        <span className={`w-3 h-3 border-2 border-px-ink ${cfg.dot} flex-shrink-0`} />

        {/* Phase number */}
        <span className="font-pixel text-base text-px-muted w-5 flex-shrink-0 text-right">{phase.phaseNum}</span>

        {/* Icon */}
        <span className="text-base flex-shrink-0">{phase.icon}</span>

        {/* Name */}
        <span className="font-pixel text-base text-px-ink flex-1 tracking-tight">{phase.name.toUpperCase()}</span>

        {/* Status badge */}
        <span className={`font-pixel text-base ${cfg.labelColor} flex-shrink-0`}>{cfg.label}</span>

        {/* Chevron */}
        {hasContent && (
          <span className={`text-px-muted text-base flex-shrink-0 transition-transform duration-150 ${expanded ? 'rotate-90' : ''}`}>›</span>
        )}
      </button>

      {/* Collapsed summary */}
      {!expanded && phase.summary && (
        <div className="px-4 pb-2 text-base text-px-muted font-mono italic truncate border-t border-px-border">{phase.summary}</div>
      )}

      {/* Expanded body */}
      {expanded && hasContent && (
        <div className="px-4 pb-4 pt-3 border-t-2 border-px-border">
          <PhaseContent phase={phase} generation={generation} difficulty={difficulty} />
        </div>
      )}
    </div>
  )
}
