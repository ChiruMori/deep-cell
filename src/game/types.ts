export type Difficulty = 'easy' | 'normal' | 'hard'
export type Immunity = 'susceptible' | 'resistant' | 'killer'
export type CellStyle = 'orbit' | 'petal' | 'lattice'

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
  transferRate: number
  splitCost: number
  cooldown: number
  canProduce: boolean
  canTransfer: boolean
  canSplit: boolean
  canDifferentiate: boolean
  differentiationTargets: string[]
  immunity: Immunity
  hiddenLayers: number[]
}

export interface DenseLayer {
  weights: number[][]
  biases: number[]
}

export interface TrainingPoint {
  generation: number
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
  typeId: string
  inputs: number[]
  actions: number[]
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
  decisionTime: number
  inputs: number[]
  outputs: number[]
  actions: number[]
  pending: Sample | null
}

export interface World {
  definitions: CellDefinition[]
  difficulty: Difficulty
  models: Record<string, Network>
  cells: Cell[]
  safeZone: { x: number; y: number; radius: number }
  time: number
  round: number
  roundTime: number
  nextId: number
  samples: Sample[]
  training: boolean
  stats: { born: number; infected: number; killed: number; deaths: number; reward: number }
  events: { time: number; text: string }[]
}

export interface Experiment {
  version: 1
  definitions: CellDefinition[]
  difficulty: Difficulty
  models: Record<string, Network>
}
