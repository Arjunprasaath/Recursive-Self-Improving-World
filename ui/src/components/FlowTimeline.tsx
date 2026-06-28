import { useEffect, useRef } from 'react'
import type { GenerationState } from '../types/events'
import { GenerationHeader } from './GenerationHeader'
import { PhaseCard } from './PhaseCard'

interface Props {
  generations: GenerationState[]
  activeGenNum: number | null
}

export function FlowTimeline({ generations, activeGenNum }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null)
  const prevCount = useRef(0)

  useEffect(() => {
    if (generations.length > prevCount.current) {
      prevCount.current = generations.length
      bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }, [generations.length])

  if (generations.length === 0) return null

  return (
    <div className="space-y-10">
      {generations.map((gen) => {
        const isActive = gen.genNum === activeGenNum && !gen.isComplete
        return (
          <section key={gen.genNum} className="animate-fade-in">
            <GenerationHeader gen={gen} isActive={isActive} />

            {/* Vertical timeline rail */}
            <div className="relative ml-6 pl-5 border-l-3 border-px-border space-y-2">
              {gen.phases.map((ph) => (
                <div key={ph.phaseNum} className="relative">
                  {/* Rail dot */}
                  <div className={`absolute -left-[22px] top-3.5 w-3.5 h-3.5 border-2 border-px-ink z-10
                    ${ph.status === 'running' ? 'bg-px-blue animate-blink'
                      : ph.status === 'success' ? 'bg-px-green'
                      : ph.status === 'error' ? 'bg-px-red'
                      : 'bg-px-bg'}`}
                    style={{ imageRendering: 'pixelated' }}
                  />
                  <PhaseCard
                    phase={ph}
                    generation={gen.genNum}
                    difficulty={gen.difficulty}
                    defaultExpanded={ph.phaseNum === 1 && isActive}
                  />
                </div>
              ))}
            </div>
          </section>
        )
      })}
      <div ref={bottomRef} className="h-4" />
    </div>
  )
}
