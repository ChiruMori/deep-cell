import { LIMITS, PATHOGEN, strategyId } from './definitions'
import { count } from './diagnostics'
import { INFECTED, type Antibody, type Cell, type CellDefinition, type Sample, type World } from './types'

export const wrapCoordinate = (value: number, size: number) => ((value % size) + size) % size
export function shortestDelta(from: number, to: number, size: number): number {
  const direct = to - from
  return direct > size / 2 ? direct - size : direct < -size / 2 ? direct + size : direct
}
export function displacement(a: { x: number; y: number }, b: { x: number; y: number }) {
  return { x: shortestDelta(a.x, b.x, LIMITS.width), y: shortestDelta(a.y, b.y, LIMITS.height) }
}
export function distance(a: { x: number; y: number }, b: { x: number; y: number }): number {
  const delta = displacement(a, b)
  return Math.hypot(delta.x, delta.y)
}
export const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value))

export function definitionOf(world: World, cell: Cell | string): CellDefinition {
  if (typeof cell === 'string') {
    if (cell === PATHOGEN.id) return world.pathogenDefinition
    if (cell === INFECTED) return world.infectedDefinition
    return world.definitions.find(definition => definition.id === cell)!
  }
  if (cell.infected) return world.infectedDefinition
  return definitionOf(world, cell.typeId)
}

export function addEvent(world: World, text: string): void {
  world.events.unshift({ time: world.time, text })
  world.events = world.events.slice(0, 12)
}
function boundedReward(value: number): number { return clamp(value, -LIMITS.rewardLimit, LIMITS.rewardLimit) }

export function reward(world: World, cell: Cell, amount: number): void {
  if (!amount) return
  world.stats.reward += amount
  cell.lifetimeReward += amount
  if (world.trainingBatchSize === 0 || world.training) return
  if (cell.pending) cell.pending.reward = boundedReward(cell.pending.reward + amount)
  else cell.deferredReward = boundedReward(cell.deferredReward + amount)
}
export function rewardSampleAction(sample: Sample, actionIndex: number, amount: number): void {
  const rewards = sample.actionRewards ?? Array(sample.actions.length).fill(0) as number[]
  rewards[actionIndex] = boundedReward((rewards[actionIndex] ?? 0) + amount)
  sample.actionRewards = rewards
}

export function rewardAction(world: World, cell: Cell, actionIndex: number, amount: number): void {
  if (!amount) return
  world.stats.reward += amount
  cell.lifetimeReward += amount
  if (world.trainingBatchSize === 0) return
  if (cell.pending) rewardSampleAction(cell.pending, actionIndex, amount)
}

export function makeSample(cell: Cell, inputs: number[], actions: number[]): Sample {
  const sample = { typeId: strategyId(cell), inputs: [...inputs], actions: [...actions], actionRewards: Array(actions.length).fill(0) as number[], reward: cell.deferredReward }
  cell.deferredReward = 0
  return sample
}
export function enqueue(world: World, sample: Sample): void {
  if (!world.trainingBatchSize || !sample.actionRewards?.some(Boolean)) return
  // 在途样本预留回滚空间。运行中切换到更小的阈值时，至少允许一批新样本。
  const limit = Math.max(world.trainingBatchSize, world.trainingBatchSize * 2 - world.trainingSamples.length)
  if (world.samples.length >= limit) {
    // 后台更新较慢时从积压最多的角色淘汰旧样本，避免稀有反馈被挤出。
    const sizes = new Map<string, number>()
    for (const item of world.samples) sizes.set(item.typeId, (sizes.get(item.typeId) ?? 0) + 1)
    const largest = Math.max(...sizes.values())
    const oldest = world.samples.findIndex(item => sizes.get(item.typeId) === largest)
    const [dropped] = world.samples.splice(oldest, 1)
    count(world, dropped.typeId, 'dropped')
  }
  world.samples.push(sample)
  count(world, sample.typeId, 'collected')
}

export function collect(world: World, cell: Cell): void {
  const sample = cell.pending
  cell.pending = null
  // 飞行中的抗体暂时独占来源样本，结算前不交给 Worker。
  if (!sample || world.antibodies.some(a => a.sourceSample === sample)) return
  enqueue(world, sample)
}

export function makeCell(world: World, definition: CellDefinition, x: number, y: number, random = Math.random): Cell {
  const lifespan = definition.lifespan * (0.9 + random() * 0.2)
  return {
    id: world.nextId++, typeId: definition.id, x: wrapCoordinate(x, LIMITS.width), y: wrapCoordinate(y, LIMITS.height),
    vx: 0, vy: 0, life: lifespan, nutrient: definition.nutrientInitial, age: 0,
    infected: false, infectedTime: 0, cooldown: definition.id === PATHOGEN.id ? 0 : definition.cooldown,
    abilityCooldown: 0, strikeCooldown: 0, dashCooldown: 0, decisionTime: 0,
    inputs: [], outputs: [], actions: [],
    pending: null, deferredReward: 0, lifetimeReward: 0, cargo: 0, antibodyBound: 0,
  }
}

export function makeAntibody(world: World, source: Cell, sample: Sample | null, target?: Cell, sourceAction = -1): Antibody {
  const delta = target ? displacement(source, target) : { x: source.vx, y: source.vy }
  const definition = definitionOf(world, source)
  const offset = definition.radius + LIMITS.antibodyRadius + 0.01
  // 只在释放瞬间预判，最多外推半个决策周期。弹道固定，目标转向仍可躲开。
  if (target) {
    const travel = (Math.hypot(delta.x, delta.y) - offset) / LIMITS.antibodySpeed
    const lead = clamp(travel, 0, LIMITS.decisionInterval / 2)
    delta.x += target.vx * lead
    delta.y += target.vy * lead
  }
  const heading = Math.atan2(delta.y, delta.x)
  const speed = target ? LIMITS.antibodySpeed : 0
  return { id: world.nextAntibodyId++,
    x: wrapCoordinate(source.x + Math.cos(heading) * offset, LIMITS.width),
    y: wrapCoordinate(source.y + Math.sin(heading) * offset, LIMITS.height),
    vx: Math.cos(heading) * speed, vy: Math.sin(heading) * speed,
    targetId: target?.id, flight: target ? LIMITS.antibodyRange / speed : 0,
    life: definition.antibodyLifespan, sourceTypeId: source.typeId, sourceCellId: source.id, sourceSample: sample, sourceAction }
}

export function isEnemy(cell: Cell): boolean {
  return cell.infected || cell.typeId === PATHOGEN.id
}

export function kill(world: World, cell: Cell, reason: 'starved' | 'old' | 'killed' | 'expired' = 'old'): void {
  if (cell.life <= 0 && reason === 'killed') return
  if (reason === 'starved') {
    count(world, strategyId(cell), 'starved')
    reward(world, cell, -4)
  }
  if (reason === 'killed' && isEnemy(cell)) {
    const { radius, color, style } = definitionOf(world, cell)
    world.effects.push({ kind: 'death', time: world.time, x: cell.x, y: cell.y,
      angle: Math.atan2(cell.vy, cell.vx), radius, color, style })
    world.stats.killed++
    reward(world, cell, -2)
  }
  if (reason === 'expired') reward(world, cell, -2)
  collect(world, cell)
  cell.life = 0
  world.stats.deaths++
}
