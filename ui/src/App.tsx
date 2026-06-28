import { useState, useCallback } from 'react'
import { usePipeline } from './hooks/usePipeline'
import { FlowTimeline } from './components/FlowTimeline'
import type { GenerationState } from './types/events'

// ── Generation dot nav ───────────────────────────────────────────────────────

function GenDot({ gen, isActive, onClick }: { gen: GenerationState; isActive: boolean; onClick: () => void }) {
  const bg =
    isActive ? 'bg-px-blue border-px-blue animate-blink'
    : gen.isComplete && gen.decision?.action === 'promote_complexity' ? 'bg-px-green border-px-green'
    : gen.isComplete && gen.decision?.action === 'rollback_or_simplify' ? 'bg-px-red border-px-red'
    : gen.isComplete ? 'bg-px-yellow border-px-yellow'
    : 'bg-px-border border-px-border'

  return (
    <button
      onClick={onClick}
      title={`Gen ${gen.genNum} · D${gen.difficulty}`}
      className={`w-4 h-4 border-2 border-px-ink ${bg} hover:scale-110 transition-transform`}
      style={{ imageRendering: 'pixelated' }}
    />
  )
}

// ── Status ticker ────────────────────────────────────────────────────────────

function StatusTicker({ status, runId, llmMode, wsConnected, error }: {
  status: string; runId: string | null; llmMode: string; wsConnected: boolean; error: string | null
}) {
  return (
    <div className="flex items-center gap-4 text-base font-mono text-px-muted overflow-hidden">
      <span className={`inline-flex items-center gap-1 ${wsConnected ? 'text-px-green' : 'text-px-red'}`}>
        <span className={`w-2 h-2 border border-current inline-block ${wsConnected ? 'bg-px-green' : 'bg-px-red animate-blink'}`} />
        {wsConnected ? 'WS:OK' : 'WS:RECONNECTING'}
      </span>
      {llmMode !== 'unknown' && <span>LLM:{llmMode.toUpperCase()}</span>}
      {runId && <span className="text-px-ink font-pixel text-base">ID:{runId.slice(0, 10)}</span>}
      {status === 'running' && <span className="text-px-blue font-pixel text-base animate-blink">● RUNNING</span>}
      {status === 'complete' && <span className="text-px-green font-pixel text-base">■ DONE</span>}
      {status === 'error' && <span className="text-px-red font-pixel text-base">✖ ERR:{error}</span>}
    </div>
  )
}

// ── Main App ─────────────────────────────────────────────────────────────────

export default function App() {
  const { runState, startRun, wsConnected } = usePipeline()
  const [starting, setStarting] = useState(false)
  const [startError, setStartError] = useState<string | null>(null)

  const activeGen = runState.generations.find((g) => !g.isComplete) ?? null

  const handleStart = useCallback(async () => {
    setStarting(true)
    setStartError(null)
    try {
      await startRun()
    } catch (e) {
      setStartError(e instanceof Error ? e.message : 'Failed to start')
    } finally {
      setStarting(false)
    }
  }, [startRun])

  const scrollToGen = useCallback((genNum: number) => {
    document.getElementById(`gen-${genNum}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [])

  return (
    <div className="min-h-screen flex flex-col font-mono">
      {/* ── Header ─────────────────────────────────────────────────────── */}
      <header className="sticky top-0 z-20 bg-px-bg border-b-3 border-px-ink px-4 py-3"
              style={{ backgroundImage: 'repeating-linear-gradient(0deg, transparent, transparent 3px, rgba(200,191,160,0.15) 3px, rgba(200,191,160,0.15) 4px)' }}>
        <div className="max-w-4xl mx-auto flex items-center gap-4 flex-wrap">
          {/* Logo */}
          <div className="flex items-center gap-3 flex-shrink-0">
            <div className="w-10 h-10 border-3 border-px-ink bg-px-blue flex items-center justify-center shadow-pixel"
                 style={{ imageRendering: 'pixelated' }}>
              <span className="text-white font-pixel text-base leading-none">RL</span>
            </div>
            <div>
              <h1 className="font-pixel text-px-ink text-base leading-tight tracking-tight">RSIW</h1>
              <p className="text-base text-px-muted font-mono mt-0.5 hidden sm:block">build a walking agent</p>
            </div>
          </div>

          {/* Spacer */}
          <div className="flex-1" />

          {/* Gen dots */}
          {runState.generations.length > 0 && (
            <div className="flex items-center gap-1.5 px-3 py-1.5 border-2 border-px-ink bg-px-paper shadow-pixel-sm">
              <span className="text-base text-px-muted font-pixel mr-1">GEN</span>
              {runState.generations.map((g) => (
                <GenDot key={g.genNum} gen={g} isActive={g.genNum === activeGen?.genNum} onClick={() => scrollToGen(g.genNum)} />
              ))}
            </div>
          )}

          {/* Params badge */}
          <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 border-2 border-px-ink bg-px-paper shadow-pixel-sm text-base font-mono text-px-muted">
            <span>30k STEPS</span>
            <span className="text-px-border">|</span>
            <span>BATCH 4096</span>
            <span className="text-px-border">|</span>
            <span className="text-px-green">GPU</span>
          </div>

          {/* Start button */}
          <button
            onClick={handleStart}
            disabled={starting || runState.status === 'running'}
            className="px-btn"
          >
            {starting ? '...' : runState.status === 'running' ? '▶ LIVE' : '▶ START'}
          </button>
        </div>

        {/* Status ticker */}
        <div className="max-w-4xl mx-auto mt-2">
          <StatusTicker status={runState.status} runId={runState.runId} llmMode={runState.llmMode}
                        wsConnected={wsConnected} error={runState.error} />
          {startError && <p className="text-base text-px-red mt-1 font-pixel">{startError}</p>}
        </div>
      </header>

      {/* ── Content ────────────────────────────────────────────────────── */}
      <main className="flex-1 max-w-4xl mx-auto w-full px-4 py-6">
        {/* Idle intro */}
        {runState.status === 'idle' && runState.generations.length === 0 && (
          <div className="px-box p-8 text-center animate-fade-in mb-8">
            {/* Pixel robot */}
            <div className="font-pixel text-px-ink text-base leading-relaxed mb-6 inline-block text-left mx-auto">
              <div>┌──────────────┐</div>
              <div>│  ◉  RSIW  ◉  │</div>
              <div>│   WALKING    │</div>
              <div>│    AGENT     │</div>
              <div>└──────────────┘</div>
            </div>

            <h2 className="font-pixel text-px-ink text-base mb-3">READY TO TRAIN</h2>
            <p className="text-base text-px-muted max-w-sm mx-auto leading-relaxed mb-6">
              Gemini designs MuJoCo worlds + rewards.
              SAC agent trains (30k steps, GPU).
              Pipeline loops with curriculum difficulty.
            </p>

            {/* Pipeline steps preview */}
            <div className="grid grid-cols-4 gap-3 max-w-lg mx-auto mb-8">
              {[
                { icon: '🌍', label: 'WORLD\nDESIGN', color: 'border-px-blue' },
                { icon: '🎯', label: 'REWARD\nDESIGN', color: 'border-px-purple' },
                { icon: '🏋', label: 'SAC\nTRAIN', color: 'border-px-green' },
                { icon: '📊', label: 'EVAL\n+VIDEO', color: 'border-px-orange' },
              ].map((s) => (
                <div key={s.label} className={`border-3 ${s.color} border-px-ink bg-px-paper p-2 text-center shadow-pixel-sm`}>
                  <div className="text-2xl mb-1">{s.icon}</div>
                  <div className="font-pixel text-base text-px-ink leading-relaxed whitespace-pre-line">{s.label}</div>
                </div>
              ))}
            </div>

            <button onClick={handleStart} disabled={starting} className="px-btn">
              {starting ? 'LOADING...' : '▶ START RUN'}
            </button>
          </div>
        )}

        {/* Timeline */}
        <FlowTimeline generations={runState.generations} activeGenNum={activeGen?.genNum ?? null} />

        {/* Complete */}
        {runState.status === 'complete' && (
          <div className="mt-8 px-box-green p-6 text-center animate-fade-in">
            <div className="font-pixel text-px-green text-base mb-2">■ PIPELINE COMPLETE</div>
            <p className="text-base text-px-muted">
              {runState.generations.length} generation(s) &nbsp;·&nbsp;
              run: <span className="font-mono text-px-ink">{runState.runId}</span>
            </p>
            <button onClick={handleStart} className="px-btn mt-4">▶ RUN AGAIN</button>
          </div>
        )}

        {/* Error */}
        {runState.status === 'error' && (
          <div className="mt-8 px-box-red p-6 text-center animate-fade-in">
            <div className="font-pixel text-px-red text-base mb-2">✖ PIPELINE ERROR</div>
            <p className="text-base text-px-muted font-mono">{runState.error}</p>
            <button onClick={handleStart} className="px-btn mt-4">▶ RETRY</button>
          </div>
        )}
      </main>
    </div>
  )
}
