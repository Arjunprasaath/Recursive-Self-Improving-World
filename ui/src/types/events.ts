export type EventType =
  | 'connection_ack'
  | 'run_start'
  | 'generation_start'
  | 'phase_start'
  | 'phase_output'
  | 'phase_complete'
  | 'training_progress'
  | 'evaluation_episode'
  | 'videos_ready'
  | 'generation_complete'
  | 'run_complete'
  | 'run_error'
  | 'ping'

export interface PipelineEvent {
  event_type: EventType
  generation: number
  difficulty: number
  phase: number | null
  phase_name: string | null
  data: Record<string, unknown>
  timestamp: string
}

// ── Phase-specific data shapes ──────────────────────────────────────────────

export interface WorldSpecData {
  template_id: string
  world_version: number
  difficulty_level: number
  curriculum_goal: string
  artifacts: Array<{ type: string; params: Record<string, unknown>; purpose: string }>
  rationale: string
  success_criteria: Record<string, number>
}

export interface ValidationData {
  is_valid: boolean
  stage: string
  errors: string[]
  warnings: string[]
  repair_suggestions: string[]
}

export interface RewardSpecData {
  reward_version: number
  code: string
  rationale: string
  allowed_inputs: string[]
}

export interface TrainingProgressData {
  timestep: number
  total_timesteps: number
  mean_reward: number
  progress: number
}

export interface EvaluationEpisodeData {
  episode: number
  total_episodes: number
  reward: number
  distance?: number
  fell?: boolean
  success?: boolean
  grasped?: boolean
  steps: number
}

export interface EvaluationData {
  success_rate: number
  metrics: Record<string, number>
  failure_modes: string[]
  gemini_visual_summary: string
  promotion_recommendation: string
  confidence: number
}

export interface VideosReadyData {
  video_paths: string[]
  episode_rewards: number[]
}

export interface LessonData {
  lesson_type: string
  lesson_text: string
  confidence: number
}

export interface CurriculumDecisionData {
  action: string
  reason: string
  target_difficulty: number
}

export interface GenerationCompleteData {
  decision: CurriculumDecisionData
  lessons: LessonData[]
}

// ── App state ───────────────────────────────────────────────────────────────

export type PhaseStatus = 'pending' | 'running' | 'success' | 'error' | 'skipped'

export interface PhaseState {
  phaseNum: number
  name: string
  icon: string
  status: PhaseStatus
  outputs: PipelineEvent[]
  worldSpec?: WorldSpecData
  validation?: ValidationData
  rewardSpec?: RewardSpecData
  trainingProgress: TrainingProgressData[]
  episodes: EvaluationEpisodeData[]
  evaluation?: EvaluationData
  videosPaths: string[]
  episodeRewards: number[]
  decision?: CurriculumDecisionData
  lessons: LessonData[]
  summary?: string
}

export interface GenerationState {
  genNum: number
  totalGens: number
  difficulty: number
  maxDifficulty: number
  templateId: string
  phases: PhaseState[]
  isComplete: boolean
  decision?: CurriculumDecisionData
  lessons: LessonData[]
  videosPaths: string[]
  episodeRewards: number[]
}

export type RunStatus = 'idle' | 'running' | 'complete' | 'error'

export interface RunState {
  status: RunStatus
  runId: string | null
  task: string
  templateId: string
  llmMode: string
  maxGenerations: number
  maxDifficulty: number
  generations: GenerationState[]
  error: string | null
}
