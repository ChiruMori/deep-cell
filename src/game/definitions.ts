import { z } from 'zod'
import { CELL_STYLES, INFECTED, TRAINING_BATCH_SIZES, type CellDefinition, type CellStyle, type TrainingBatchSize } from './types'

export const DIFFICULTIES = {
  easy: { name: '简单', interval: 9, edgeCount: 0, hostSpawn: false },
  normal: { name: '普通', interval: 9, edgeCount: 4, hostSpawn: true },
  hard: { name: '困难', interval: 6, edgeCount: 6, hostSpawn: true },
} as const

export const LIMITS = {
  types: 6, neurons: 128, population: 240, initialCells: 10,
  initialPathogens: 12, batch: 512, dt: 0.05, tickMs: 50, decisionInterval: 0.5,
  hostIncubation: 1.5, hostSpawnInterval: 8, hostSpawnCost: 20, width: 1000, height: 720,
  cargoCapacity: 40, loadingRange: 65, directRange: 42, deliveryRange: 65, rewardLimit: 10,
  dashMultiplier: 1.8, dashCost: 1, dashCooldown: 3,
  strikeDamage: 0.55, markedDamage: 0.75, strikeCooldown: 1,
  killRange: 42, markedRange: 100, infectionRange: 50, antibodyRange: 68, antibodySpeed: 110,
  antibodyRadius: 3, antibodyLock: 1.5, antibodyCooldown: 2, effectDuration: 0.75,
} as const

const numberIn = (min: number, max: number) => z.number().finite().min(min).max(max)
export const definitionSchema = z.object({
  id: z.string().min(1).max(60), name: z.string().trim().min(1).max(20),
  color: z.string().regex(/^#[0-9a-f]{6}$/i), style: z.enum(CELL_STYLES),
  radius: numberIn(4, 18), vision: numberIn(30, 240), visionDirections: numberIn(3, 24).int(),
  speedMin: numberIn(0, 60), speedMax: numberIn(0, 90), lifespan: numberIn(10, 600),
  nutrientInitial: numberIn(1, 200), nutrientCapacity: numberIn(10, 300), nutrientRate: numberIn(0, 20),
  productionRate: numberIn(1, 20), splitCost: numberIn(5, 100), cooldown: numberIn(1, 30),
  killCost: numberIn(1, 30), antibodyCost: numberIn(1, 30), antibodyLifespan: numberIn(1, 30),
  canProduce: z.boolean(), canKill: z.boolean(), canAntibody: z.boolean(), canCarry: z.boolean(), canSplit: z.boolean(),
  immunity: z.enum(['susceptible', 'resistant']), hiddenLayers: z.array(numberIn(1, 32).int()).min(1).max(4),
})
export const pathogenSettingsSchema = definitionSchema.pick({
  name: true, color: true, style: true, radius: true, vision: true,
  visionDirections: true, speedMin: true, speedMax: true, lifespan: true,
})
export const infectedSettingsSchema = pathogenSettingsSchema

export function createDefinition(id: string = crypto.randomUUID()): CellDefinition {
  return {
    id, name: '新生细胞', color: '#b7ee74', style: 'orbit', radius: 8, vision: 110,
    visionDirections: 8, speedMin: 5, speedMax: 25, lifespan: 110,
    nutrientInitial: 70, nutrientCapacity: 120, nutrientRate: 1,
    productionRate: 1, splitCost: 40, cooldown: 6, killCost: 5, antibodyCost: 4, antibodyLifespan: 3,
    canProduce: false, canKill: false, canAntibody: false, canCarry: false, canSplit: true,
    immunity: 'susceptible', hiddenLayers: [12, 8],
  }
}

export const PATHOGEN: CellDefinition = {
  ...createDefinition('pathogen'), name: '病菌', color: '#ff3b30', style: 'pathogen',
  radius: 7, speedMin: 12, speedMax: 40, vision: 210, hiddenLayers: [12, 8],
  canProduce: false, canKill: false, canAntibody: false, canCarry: false, canSplit: false,
  lifespan: 120, nutrientInitial: 65, nutrientCapacity: 80, nutrientRate: 2, immunity: 'resistant',
}

export const INFECTED_DEFINITION: CellDefinition = {
  ...PATHOGEN, id: INFECTED, name: '宿主', color: '#ef788e', style: 'spore',
  lifespan: 100, speedMin: 6, speedMax: 24, nutrientInitial: 45, nutrientCapacity: 90, nutrientRate: 1.2,
}

export function defaultDefinitions(): CellDefinition[] {
  return [
    { ...createDefinition('producer'), name: '生产者', color: '#71d9bf', style: 'pentagon',
      lifespan: 180, speedMin: 2, speedMax: 12, nutrientInitial: 100, nutrientCapacity: 150,
      nutrientRate: 0, productionRate: 8.5, splitCost: 24, vision: 160, canProduce: true, canSplit: true, visionDirections: 6, hiddenLayers: [8, 6] },
    { ...createDefinition('immune-t'), name: '免疫T', color: '#f08d78', style: 'hexagon',
      speedMin: 8, speedMax: 36, vision: 170, splitCost: 24, nutrientRate: 1.5, canKill: true, immunity: 'resistant', killCost: 4, canSplit: true },
    { ...createDefinition('immune-b'), name: '免疫B', color: '#a7b2fb', style: 'heptagon',
      speedMin: 7, speedMax: 32, vision: 170, splitCost: 24, nutrientRate: 1.4, canAntibody: true, immunity: 'resistant', antibodyCost: 4, canSplit: true },
    { ...createDefinition('transporter'), name: '运输者', color: '#f1c36d', style: 'octagon',
      lifespan: 125, vision: 210, speedMin: 10, speedMax: 48, nutrientInitial: 90, nutrientCapacity: 130,
      nutrientRate: 0.5, splitCost: 20, cooldown: 12, canCarry: true, canSplit: true, visionDirections: 8 },
  ]
}

export function inputNames(definition: CellDefinition): string[] {
  return ['剩余生命', '养料比例', '横向速度', '纵向速度', '携带养料',
    ...Array.from({ length: definition.visionDirections }, (_, i) => `感知 ${i + 1}`),
    '目标横向', '目标纵向', '避险横向', '避险纵向',
    '目标距离', '目标径向速度', '危险距离', '危险径向速度', '冲刺冷却',
    ...abilityNames(definition).map(name => `${name}条件`)]
}

export function outputNames(definition: CellDefinition): string[] {
  return ['横向移动', '纵向移动', ...abilityNames(definition), '冲刺']
}

function abilityNames(definition: CellDefinition): string[] {
  if (definition.id === PATHOGEN.id) return ['感染']
  if (definition.id === INFECTED) return ['释放病菌']
  return [
    ...(definition.canProduce ? ['分配养料'] : []), ...(definition.canCarry ? ['配送养料'] : []),
    ...(definition.canSplit ? ['分裂'] : []), ...(definition.canKill ? ['攻击'] : []),
    ...(definition.canAntibody ? ['释放抗体'] : []),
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
  return value === 0 || TRAINING_BATCH_SIZES.some(size => size === value)
}

export function pathogenDefinitionErrors(definition: CellDefinition): string[] {
  const errors: string[] = []
  if (!pathogenSettingsSchema.safeParse(definition).success) errors.push('病原体基础参数超出允许范围')
  if (definition.speedMin > definition.speedMax) errors.push('病原体最低速度不能超过最高速度')
  return errors
}

export function infectedDefinitionErrors(definition: CellDefinition): string[] {
  const errors: string[] = []
  if (!infectedSettingsSchema.safeParse(definition).success) errors.push('宿主基础参数超出允许范围')
  if (definition.speedMin > definition.speedMax) errors.push('宿主最低速度不能超过最高速度')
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
  }
  return errors
}
