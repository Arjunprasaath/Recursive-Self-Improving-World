import { useCallback, useEffect, useReducer, useRef } from 'react'
import {
  type GenerationState,
  type PhaseState,
  type PipelineEvent,
  type RunState,
  type TrainingProgressData,
  type EvaluationEpisodeData,
} from '../types/events'

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const PHASE_ICONS: Record<number, string> = {
  1: '🌍',
  2: '🔍',
  3: '🎯',
  4: '🔍',
  5: '🏋',
  6: '📊',
  7: '📚',
}

const PHASE_NAMES: Record<number, string> = {
  1: 'World Design',
  2: 'World Validation',
  3: 'Reward Design',
  4: 'Reward Validation',
  5: 'SAC Training',
  6: 'Evaluation',
  7: 'Lessons & Curriculum',
}

function makePhase(num: number, name?: string, icon?: string): PhaseState {
  return {
    phaseNum: num,
    name: name ?? PHASE_NAMES[num] ?? `Phase ${num}`,
    icon: icon ?? PHASE_ICONS[num] ?? '⚙',
    status: 'pending',
    outputs: [],
    trainingProgress: [],
    episodes: [],
    videosPaths: [],
    episodeRewards: [],
    lessons: [],
  }
}

function makeGeneration(
  genNum: number,
  totalGens: number,
  difficulty: number,
  maxDifficulty: number,
  templateId: string,
): GenerationState {
  return {
    genNum,
    totalGens,
    difficulty,
    maxDifficulty,
    templateId,
    phases: Array.from({ length: 7 }, (_, i) => makePhase(i + 1)),
    isComplete: false,
    lessons: [],
    videosPaths: [],
    episodeRewards: [],
  }
}

const INITIAL_STATE: RunState = {
  status: 'idle',
  runId: null,
  task: 'build a walking agent',
  templateId: 'walking',
  llmMode: 'unknown',
  maxGenerations: 5,
  maxDifficulty: 2,
  generations: [],
  error: null,
}

// ---------------------------------------------------------------------------
// Reducer
// ---------------------------------------------------------------------------

type Action = { type: 'EVENT'; event: PipelineEvent } | { type: 'RESET' }

function applyEvent(state: RunState, event: PipelineEvent): RunState {
  const { event_type, generation, difficulty, data } = event

  switch (event_type) {
    case 'ping':
    case 'connection_ack':
      return state

    case 'run_start': {
      return {
        ...INITIAL_STATE,
        status: 'running',
        task: (data.task as string) ?? state.task,
        templateId: (data.template_id as string) ?? state.templateId,
        llmMode: (data.llm_mode as string) ?? state.llmMode,
        maxGenerations: (data.max_generations as number) ?? state.maxGenerations,
        maxDifficulty: (data.max_difficulty as number) ?? state.maxDifficulty,
        generations: [],
        error: null,
        runId: state.runId,
      }
    }

    case 'generation_start': {
      const existing = state.generations.find((g) => g.genNum === generation)
      if (existing) return state
      const gen = makeGeneration(
        generation,
        (data.total_generations as number) ?? state.maxGenerations,
        difficulty,
        (data.max_difficulty as number) ?? state.maxDifficulty,
        (data.template_id as string) ?? state.templateId,
      )
      return { ...state, generations: [...state.generations, gen] }
    }

    case 'phase_start': {
      return updateGen(state, generation, (gen) => ({
        ...gen,
        phases: gen.phases.map((p) =>
          p.phaseNum === event.phase
            ? {
                ...p,
                status: 'running' as const,
                name: event.phase_name ?? p.name,
                icon: (event.data.icon as string) ?? p.icon,
              }
            : p,
        ),
      }))
    }

    case 'phase_output': {
      const phaseNum = event.phase ?? 0
      return updateGen(state, generation, (gen) => ({
        ...gen,
        phases: gen.phases.map((p) => {
          if (p.phaseNum !== phaseNum) return p
          const updated: PhaseState = { ...p, outputs: [...p.outputs, event] }

          // Attach structured data based on what's in `data`
          if (data.world_spec) {
            updated.worldSpec = data.world_spec as PhaseState['worldSpec']
          }
          if (data.validation) {
            updated.validation = data.validation as PhaseState['validation']
          }
          if (data.reward_spec) {
            updated.rewardSpec = data.reward_spec as PhaseState['rewardSpec']
          }
          if (data.evaluation) {
            updated.evaluation = data.evaluation as PhaseState['evaluation']
          }
          return updated
        }),
      }))
    }

    case 'training_progress': {
      const tp = data as unknown as TrainingProgressData
      return updateGen(state, generation, (gen) => ({
        ...gen,
        phases: gen.phases.map((p) =>
          p.phaseNum === 5
            ? { ...p, trainingProgress: [...p.trainingProgress, tp] }
            : p,
        ),
      }))
    }

    case 'evaluation_episode': {
      const ep = data as unknown as EvaluationEpisodeData
      return updateGen(state, generation, (gen) => ({
        ...gen,
        phases: gen.phases.map((p) =>
          p.phaseNum === 6
            ? { ...p, episodes: [...p.episodes, ep] }
            : p,
        ),
      }))
    }

    case 'videos_ready': {
      const paths = (data.video_paths as string[]) ?? []
      const rewards = (data.episode_rewards as number[]) ?? []
      return updateGen(state, generation, (gen) => ({
        ...gen,
        videosPaths: paths,
        episodeRewards: rewards,
        phases: gen.phases.map((p) =>
          p.phaseNum === 6
            ? { ...p, videosPaths: paths, episodeRewards: rewards }
            : p,
        ),
      }))
    }

    case 'phase_complete': {
      const phaseNum = event.phase ?? 0
      const success = (data.success as boolean) ?? true
      const summary = (data.summary as string) ?? ''
      return updateGen(state, generation, (gen) => ({
        ...gen,
        phases: gen.phases.map((p) =>
          p.phaseNum === phaseNum
            ? { ...p, status: success ? 'success' : 'error', summary }
            : p,
        ),
      }))
    }

    case 'generation_complete': {
      const decision = data.decision as GenerationState['decision']
      const lessons = (data.lessons as GenerationState['lessons']) ?? []
      return updateGen(state, generation, (gen) => ({
        ...gen,
        isComplete: true,
        decision,
        lessons,
        // Mark any still-running phases as success
        phases: gen.phases.map((p) =>
          p.status === 'running' ? { ...p, status: 'success' } : p,
        ),
      }))
    }

    case 'run_complete':
      return { ...state, status: 'complete' }

    case 'run_error':
      return { ...state, status: 'error', error: (data.error as string) ?? 'Unknown error' }

    default:
      return state
  }
}

function updateGen(
  state: RunState,
  genNum: number,
  updater: (g: GenerationState) => GenerationState,
): RunState {
  // If the generation doesn't exist yet, create it
  const exists = state.generations.some((g) => g.genNum === genNum)
  const generations = exists
    ? state.generations.map((g) => (g.genNum === genNum ? updater(g) : g))
    : [...state.generations, updater(makeGeneration(genNum, state.maxGenerations, 0, state.maxDifficulty, state.templateId))]
  return { ...state, generations }
}

function reducer(state: RunState, action: Action): RunState {
  if (action.type === 'RESET') return INITIAL_STATE
  return applyEvent(state, action.event)
}

// ---------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------

export function usePipeline() {
  const [runState, dispatch] = useReducer(reducer, INITIAL_STATE)
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return

    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${window.location.host}/ws`)
    wsRef.current = ws

    ws.onmessage = (e) => {
      try {
        const event = JSON.parse(e.data) as PipelineEvent
        dispatch({ type: 'EVENT', event })
      } catch {
        // ignore malformed messages
      }
    }

    ws.onclose = () => {
      reconnectTimer.current = setTimeout(connect, 3000)
    }

    ws.onerror = () => {
      ws.close()
    }
  }, [])

  useEffect(() => {
    connect()
    return () => {
      reconnectTimer.current && clearTimeout(reconnectTimer.current)
      wsRef.current?.close()
    }
  }, [connect])

  const startRun = useCallback(async () => {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task: 'build a walking agent' }),
    })
    const json = await res.json()
    if (!res.ok) throw new Error(json.error ?? 'Failed to start run')
    return json as { run_id: string; task: string }
  }, [])

  const wsConnected = wsRef.current?.readyState === WebSocket.OPEN

  return { runState, startRun, wsConnected }
}
