import { useState } from 'react'

interface Props {
  videoPaths: string[]
  episodeRewards: number[]
  generation: number
  difficulty: number
}

export function VideoPanel({ videoPaths, episodeRewards, generation, difficulty }: Props) {
  const [activeIdx, setActiveIdx] = useState(0)

  if (videoPaths.length === 0) return null

  const toSrc = (path: string) => {
    const clean = path.replace(/^\.?\/?\.rsiw_data\//, '')
    return `/api/artifacts/${clean}`
  }

  return (
    <div className="mt-4 animate-fade-in">
      {/* Header */}
      <div className="border-2 border-px-ink bg-px-blue px-3 py-1.5 flex items-center gap-2 shadow-pixel-sm">
        <span className="font-pixel text-white text-base">▶ TOP EPISODES</span>
        <span className="font-mono text-base text-blue-200">GEN{generation} · D{difficulty}</span>
      </div>

      {/* Tab selector */}
      {videoPaths.length > 1 && (
        <div className="flex border-2 border-t-0 border-px-ink">
          {videoPaths.map((_, i) => (
            <button
              key={i}
              onClick={() => setActiveIdx(i)}
              className={`flex-1 py-1.5 font-pixel text-base border-r-2 border-px-ink last:border-r-0 transition-colors
                ${i === activeIdx ? 'bg-px-green text-px-ink' : 'bg-px-bg text-px-muted hover:bg-px-paper'}`}
            >
              #{i + 1} · {episodeRewards[i] !== undefined ? Math.round(episodeRewards[i]) : '?'} RWD
            </button>
          ))}
        </div>
      )}

      {/* Player */}
      <div className="border-2 border-t-0 border-px-ink bg-black">
        <video
          key={videoPaths[activeIdx]}
          src={toSrc(videoPaths[activeIdx])}
          controls
          autoPlay
          loop
          muted
          playsInline
          className="w-full max-h-56 object-contain"
          style={{ imageRendering: 'pixelated' }}
        />
      </div>

      {/* Reward label */}
      {episodeRewards[activeIdx] !== undefined && (
        <div className="border-2 border-t-0 border-px-ink bg-px-paper px-3 py-1 flex justify-between items-center">
          <span className="font-pixel text-base text-px-muted">EPISODE REWARD</span>
          <span className="font-pixel text-base text-px-green">{episodeRewards[activeIdx].toFixed(1)}</span>
        </div>
      )}
    </div>
  )
}
