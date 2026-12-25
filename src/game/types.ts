export type Difficulty = 'easy' | 'normal' | 'hard'
export type Immunity = 'susceptible' | 'resistant'
export const INFECTED = 'infected'
export const CELL_STYLES = ['orbit', 'petal', 'lattice', 'crystal', 'spore', 'star', 'pentagon', 'hexagon', 'heptagon', 'octagon', 'pathogen'] as const
export type CellStyle = typeof CELL_STYLES[number]
export const TRAINING_BATCH_SIZES = [256, 512, 1024] as const
export type TrainingBatchSize = 0 | typeof TRAINING_BATCH_SIZES[number]

export interface CellDefinition {
  id: string
  name: string
  color: string
  style: CellStyle
  radius: number
  vision: number
  visionDirections: number
  speedMin: number
  speedMax: number
  lifespan: number
  nutrientInitial: number
  nutrientCapacity: number
  nutrientRate: number
  productionRate: number
  splitCost: number
  cooldown: number
  killCost: number
  antibodyCost: number
  antibodyLifespan: number
  canProduce: boolean
  canKill: boolean
  canAntibody: boolean
  canCarry: boolean
  canSplit: boolean
  immunity: Immunity
  hiddenLayers: number[]
}

type Point = { x: number; y: number }
export type Effect = Point & { time: number } & (
  | { kind: 'death'; color: string; radius: number; style: CellStyle; angle: number }
  | { kind: 'strike'; radius: number }
  | { kind: 'supply'; dx: number; dy: number }
)

export interface Antibody {
  id: number
  x: number
  y: number
  vx: number
  vy: number
  life: number
  flight: number
  targetId?: number
  sourceTypeId: string
  sourceCellId: number
  sourceSample: Sample | null
  sourceAction: number
}

export interface DenseLayer {
  weights: number[][]
  biases: number[]
}

export interface TrainingPoint {
  generation: number
  before?: number | null
  active?: number
  loss: number | null
  samples: number
}

export interface Network {
  shape: number[]
  layers: DenseLayer[]
  generation: number
  history: TrainingPoint[]
}

export interface Sample {
  /** 样本归属的策略模型键，感染宿主统一使用 INFECTED。 */
  typeId: string
  inputs: number[]
  actions: number[]
  /** 按输出神经元记录的能力结果，避免多个同时动作共享同一份能力奖励。 */
  actionRewards?: number[]
  reward: number
}

export interface Cell {
  id: number
  typeId: string
  x: number
  y: number
  vx: number
  vy: number
  life: number
  nutrient: number
  age: number
  infected: boolean
  infectedTime: number
  cooldown: number
  abilityCooldown: number
  strikeCooldown: number
  dashCooldown: number
  dashTrial?: {
    targetId: number
    targetRole: string
    fleeing: boolean
    used: boolean
    dx: number
    dy: number
    cost: number
  }
  decisionTime: number
  inputs: number[]
  outputs: number[]
  actions: number[]
  pending: Sample | null
  deferredReward: number
  lifetimeReward: number
  cargo: number
  antibodyBound: number
}

export interface World {
  definitions: CellDefinition[]
  pathogenDefinition: CellDefinition
  infectedDefinition: CellDefinition
  difficulty: Difficulty
  trainingBatchSize: TrainingBatchSize
  models: Record<string, Network>
  cells: Cell[]
  effects: Effect[]
  metrics: { since: number; roles: Record<string, Record<string, number>> }
  antibodies: Antibody[]
  safeZone: { x: number; y: number; radius: number }
  time: number
  round: number
  roundTime: number
  nextId: number
  nextAntibodyId: number
  samples: Sample[]
  trainingSamples: Sample[]
  training: boolean
  stats: { born: number; infected: number; killed: number; deaths: number; reward: number }
  events: { time: number; text: string }[]
}

export interface Experiment {
  version: 3
  definitions: CellDefinition[]
  pathogenDefinition: CellDefinition
  infectedDefinition: CellDefinition
  difficulty: Difficulty
  trainingBatchSize: TrainingBatchSize
  models: Record<string, Network>
  progress: ExperimentProgress
}

export interface ExperimentProgress {
  round: number
  roundTime: number
  time: number
  stats: World['stats']
  samples: Sample[]
}
