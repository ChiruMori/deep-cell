import { z } from 'zod'
import { CELL_STYLES, INFECTED, TRAINING_BATCH_SIZES, type CellDefinition, type CellStyle, type TrainingBatchSize } from './types'

export const LIMITS = {
  types: 6, neurons: 128, population: 240, initialCells: 12,
  initialPathogens: 14, batch: 512, dt: 0.05, tickMs: 50, decisionInterval: 0.5,
  pathogenInterval: 9, infectionInterval: 7, width: 1000, height: 720,
  broadcastRadius: 160, broadcastCount: 3, lineageCredit: 0.25, rewardLimit: 10,
} as const

const numberIn = (min: number, max: number) => z.number().finite().min(min).max(max)
export const definitionSchema = z.object({
  id: z.string().min(1).max(60), name: z.string().trim().min(1).max(20),
  color: z.string().regex(/^#[0-9a-f]{6}$/i), style: z.enum(CELL_STYLES),
  radius: numberIn(4, 18), vision: numberIn(30, 240),
  visionDirections: numberIn(4, 24).int(), speedMin: numberIn(0, 60), speedMax: numberIn(0, 90),
  lifespan: numberIn(10, 600), nutrientInitial: numberIn(1, 200), nutrientCapacity: numberIn(10, 300),
  nutrientRate: numberIn(-10, 10), productionRate: numberIn(0, 15), transferRate: numberIn(1, 40),
  splitCost: numberIn(5, 100), cooldown: numberIn(1, 30),
  canProduce: z.boolean(), canTransfer: z.boolean(), canSplit: z.boolean(), canDifferentiate: z.boolean(),
  differentiationTargets: z.array(z.string()).max(6), immunity: z.enum(['susceptible', 'resistant', 'killer']),
  hiddenLayers: z.array(numberIn(1, 32).int()).min(1).max(4),
})
export const pathogenSettingsSchema = definitionSchema.pick({
  name: true, color: true, style: true, radius: true, vision: true,
  visionDirections: true, speedMin: true, speedMax: true, lifespan: true,
})
export const infectedSettingsSchema = definitionSchema.pick({
  name: true, color: true, style: true, radius: true, vision: true,
  visionDirections: true, speedMin: true, speedMax: true, lifespan: true,
})

export function createDefinition(id: string = crypto.randomUUID()): CellDefinition {
  return {
    id, name: '新生细胞', color: '#b7ee74', style: 'orbit', radius: 8, vision: 110,
    visionDirections: 8, speedMin: 5, speedMax: 25, lifespan: 110,
    nutrientInitial: 70, nutrientCapacity: 120, nutrientRate: 1,
    productionRate: 3, transferRate: 18, splitCost: 24, cooldown: 6,
    canProduce: false, canTransfer: true, canSplit: true, canDifferentiate: false,
    differentiationTargets: [], immunity: 'susceptible', hiddenLayers: [12, 8],
  }
}

export const PATHOGEN: CellDefinition = {
  ...createDefinition('pathogen'), name: '病原体', color: '#ee9bb4', style: 'petal',
  radius: 7, speedMin: 8, speedMax: 30, vision: 160, hiddenLayers: [12, 8],
  canTransfer: false, canSplit: false, lifespan: 120, immunity: 'resistant', nutrientRate: 0,
}

export const INFECTED_DEFINITION: CellDefinition = {
  ...PATHOGEN, id: INFECTED, name: '感染宿主', color: '#ef788e', style: 'spore',
  lifespan: 100, canSplit: true, immunity: 'resistant',
}

export function defaultDefinitions(): CellDefinition[] {
  return [
    { ...createDefinition('stem'), name: '原初干细胞', canDifferentiate: true, differentiationTargets: ['producer', 'guardian'] },
    { ...createDefinition('producer'), name: '光合生产者', color: '#71d9bf', style: 'lattice',
      nutrientRate: -1.5, canProduce: true, speedMax: 14, speedMin: 2, canSplit: false },
    { ...createDefinition('guardian'), name: '免疫守卫', color: '#a7b2fb', style: 'petal',
      immunity: 'killer', speedMax: 35, canSplit: false, canTransfer: false },
  ]
}

export function inputNames(definition: CellDefinition): string[] {
  return ['剩余生命', '养料比例', '横向速度', '纵向速度', '感染邻居',
    ...Array.from({ length: definition.visionDirections }, (_, i) => `感知 ${i + 1}`)]
}

export function outputNames(definition: CellDefinition): string[] {
  if (definition.id === INFECTED) return ['横向移动', '纵向移动', '加速', '释放病原体']
  return ['横向移动', '纵向移动', '加速',
    ...(definition.canProduce ? ['生产'] : []), ...(definition.canTransfer ? ['传递'] : []),
    ...(definition.canSplit ? ['分裂'] : []),
    ...(definition.canDifferentiate ? definition.differentiationTargets.map(id => `分化·${id}`) : []),
    ...(definition.immunity === 'killer' ? ['清除'] : []),
  ]
}

export function strategyId(cell: { typeId: string; infected: boolean }): string {
  return cell.infected ? INFECTED : cell.typeId
}

export function networkShape(definition: CellDefinition): number[] {
  return [inputNames(definition).length, ...definition.hiddenLayers, outputNames(definition).length]
}

export function nextCellStyle(definitions: CellDefinition[]): CellStyle {
  return CELL_STYLES.find(style => definitions.every(definition => definition.style !== style)) ?? CELL_STYLES[0]
}

export function isTrainingBatchSize(value: number): value is TrainingBatchSize {
  return TRAINING_BATCH_SIZES.some(size => size === value)
}

export function pathogenDefinitionErrors(definition: CellDefinition): string[] {
  const errors: string[] = []
  if (!pathogenSettingsSchema.safeParse(definition).success) errors.push('病原体基础参数超出允许范围')
  if (definition.speedMin > definition.speedMax) errors.push('病原体最低速度不能超过最高速度')
  return errors
}

export function infectedDefinitionErrors(definition: CellDefinition): string[] {
  const errors: string[] = []
  if (!infectedSettingsSchema.safeParse(definition).success) errors.push('感染宿主参数超出允许范围')
  if (definition.speedMin > definition.speedMax) errors.push('感染宿主最低速度不能超过最高速度')
  return errors
}

export function normalizeInfectedDefinition(settings: CellDefinition): CellDefinition {
  const allowed = infectedSettingsSchema.parse(settings)
  return { ...INFECTED_DEFINITION, ...allowed, id: INFECTED }
}

export function definitionErrors(definitions: CellDefinition[]): string[] {
  if (!definitions.length || definitions.length > LIMITS.types) return ['请创建 1 至 6 类有效细胞']
  const errors: string[] = []
  const ids = definitions.map(item => item.id)
  const names = definitions.map(item => item.name.trim())
  if (new Set(ids).size !== ids.length || ids.includes(PATHOGEN.id) || ids.includes(INFECTED)) errors.push('细胞标识重复或使用了保留标识')
  if (new Set(names).size !== names.length) errors.push('细胞名称不能重复')
  if (new Set(definitions.map(item => item.style)).size !== definitions.length) errors.push('每类细胞必须使用不同贴图')
  for (const d of definitions) {
    if (!definitionSchema.safeParse(d).success) errors.push(`${d.name || '未命名细胞'} 的参数超出允许范围`)
    if (d.speedMin > d.speedMax) errors.push(`${d.name} 的最低速度不能超过最高速度`)
    if (d.nutrientInitial > d.nutrientCapacity) errors.push(`${d.name} 的初始养料超过容量`)
    if (networkShape(d).reduce((a, b) => a + b, 0) > LIMITS.neurons) errors.push(`${d.name} 超过 128 个神经元预算`)
    if (d.differentiationTargets.some(id => !ids.includes(id) || id === d.id)) errors.push(`${d.name} 包含无效分化目标`)
    if (d.canDifferentiate && !d.differentiationTargets.length) errors.push(`${d.name} 需要至少一个分化目标`)
  }
  return errors
}
