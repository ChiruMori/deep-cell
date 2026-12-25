import { LIMITS, PATHOGEN, strategyId } from './definitions'
import { INFECTED, type Antibody, type Cell, type CellDefinition, type Nutrient, type Sample, type World } from './types'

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
export function rewardSample(sample: Sample | null, amount: number): void {
  if (sample) sample.reward = boundedReward(sample.reward + amount)
}
export function rewardSampleAction(sample: Sample, actionIndex: number, amount: number): void {
  const rewards = sample.actionRewards ?? Array(sample.actions.length).fill(0) as number[]
  rewards[actionIndex] = boundedReward((rewards[actionIndex] ?? 0) + amount)
  sample.actionRewards = rewards
}

export function nutrientGap(world: World, cell: Cell): number {
  const definition = definitionOf(world, cell)
  return Math.max(0, definition.nutrientCapacity - cell.nutrient)
}

export function needsNutrient(world: World, cell: Cell): boolean {
  return nutrientGap(world, cell) > 50
}
function toward(from: { x: number; y: number }, to: { x: number; y: number }): { x: number; y: number } {
  const delta = displacement(from, to)
  const length = Math.hypot(delta.x, delta.y) || 1
  return { x: delta.x / length, y: delta.y / length }
}

function nearest<T extends { x: number; y: number }>(origin: { x: number; y: number }, targets: T[]): T | undefined {
  return targets.sort((a, b) => distance(origin, a) - distance(origin, b))[0]
}

export function movementGuidance(world: World, cell: Cell): { x: number; y: number } {
  const definition = definitionOf(world, cell)
  const inVision = <T extends { x: number; y: number }>(targets: T[]) =>
    targets.filter(target => distance(cell, target) <= definition.vision)
  const threats = world.cells.filter(other => other !== cell && other.life > 0
    && (other.typeId === PATHOGEN.id || other.infected) && distance(cell, other) <= definition.vision)
  const infectedRole = cell.typeId === PATHOGEN.id || cell.infected
  const immuneRole = definition.canKill || definition.canAntibody
  let goal: { x: number; y: number } | undefined

  if (infectedRole) {
    const target = nearest(cell, inVision(world.cells.filter(other => other !== cell && other.life > 0 && !other.infected
      && other.typeId !== PATHOGEN.id && definitionOf(world, other).immunity === 'susceptible')))
    if (target) goal = toward(cell, target)
  } else if (immuneRole) {
    const target = nearest(cell, threats)
    if (target) goal = toward(cell, target)
  } else if (definition.canCarry && cell.carriedNutrient) {
    const target = nearest(cell, inVision(world.cells.filter(other => other !== cell && other.life > 0 && !other.infected
      && other.typeId !== PATHOGEN.id && needsNutrient(world, other))))
    if (target) goal = toward(cell, target)
  } else if (definition.canProduce) {
    const target = nearest(cell, inVision(world.cells.filter(other => other !== cell && other.life > 0 && !other.infected
      && other.typeId !== PATHOGEN.id && needsNutrient(world, other))))
    if (target) goal = toward(cell, target)
  } else if (needsNutrient(world, cell)) {
    const target = nearest(cell, inVision(world.nutrients.filter(item => item.carriedBy === null && item.life > 0)))
    if (target) goal = toward(cell, target)
  }

  let x = goal?.x ?? 0
  let y = goal?.y ?? 0
  if (!infectedRole && !immuneRole) {
    const nearbyThreat = nearest(cell, threats.filter(threat => distance(cell, threat) < definition.vision * 0.65))
    if (nearbyThreat) {
      const away = toward(nearbyThreat, cell)
      const weight = 1 - distance(cell, nearbyThreat) / (definition.vision * 0.65)
      x += away.x * weight * 1.4
      y += away.y * weight * 1.4
    }
  }
  const length = Math.hypot(x, y) || 1
  return { x: x / length, y: y / length }
}

export function movementActionRewards(guidance: { x: number; y: number }, actions: number[]): [number, number] {
  return [guidance.x, guidance.y].map((component, index) => {
    if (Math.abs(component) < 0.2) return 0
    const actionDirection = actions[index] ? 1 : -1
    // 方向匹配只是提前塑形，真正的结果由吸收、合作、清除或生存反馈决定。
    return Math.sign(component) === actionDirection ? 0.04 : -0.04
  }) as [number, number]
}

export function rewardAction(world: World, cell: Cell, actionIndex: number, amount: number): void {
  if (!amount) return
  world.stats.reward += amount
  cell.lifetimeReward += amount
  if (world.trainingBatchSize === 0 || world.training) return
  if (cell.pending) {
    const rewards = cell.pending.actionRewards ?? Array(cell.pending.actions.length).fill(0) as number[]
    rewards[actionIndex] = boundedReward((rewards[actionIndex] ?? 0) + amount)
    cell.pending.actionRewards = rewards
  } else cell.deferredReward = boundedReward(cell.deferredReward + amount)
}
export function rewardNearby(world: World, center: Cell, amount: number, qualifies: (cell: Cell) => boolean): Cell[] {
  const recipients = world.cells.filter(cell => cell !== center && cell.life > 0 && qualifies(cell)
    && distance(cell, center) <= LIMITS.broadcastRadius).sort((a, b) => distance(a, center) - distance(b, center))
    .slice(0, LIMITS.broadcastCount)
  recipients.forEach(cell => reward(world, cell, amount))
  return recipients
}
export function makeSample(cell: Cell, inputs: number[], actions: number[]): Sample {
  const sample = { typeId: strategyId(cell), inputs: [...inputs], actions: [...actions], actionRewards: Array(actions.length).fill(0) as number[], reward: cell.deferredReward }
  cell.deferredReward = 0
  return sample
}
export function collect(world: World, cell: Cell): void {
  if (!cell.pending) return
  if (world.trainingBatchSize === 0) { cell.pending = null; return }
  const roleSamples = world.samples.filter(sample => sample.typeId === cell.pending?.typeId).length
  if (roleSamples < world.trainingBatchSize * 4) world.samples.push(cell.pending)
  cell.pending = null
}

export function makeCell(world: World, definition: CellDefinition, x: number, y: number, random = Math.random): Cell {
  const lifespan = definition.lifespan * (0.9 + random() * 0.2)
  return {
    id: world.nextId++, typeId: definition.id, x: wrapCoordinate(x, LIMITS.width), y: wrapCoordinate(y, LIMITS.height),
    vx: 0, vy: 0, life: lifespan, nutrient: definition.nutrientInitial, age: 0,
    infected: false, infectedTime: 0, cooldown: definition.cooldown, abilityCooldown: 0, decisionTime: 0, inputs: [], outputs: [], actions: [],
    pending: null, deferredReward: 0, lifetimeReward: 0, carriedNutrient: false, antibodyBound: 0,
  }
}
export function makeNutrient(world: World, x: number, y: number, sourceSample: Sample | null = null): Nutrient {
  return { id: world.nextNutrientId++, x: wrapCoordinate(x, LIMITS.width), y: wrapCoordinate(y, LIMITS.height), vx: 0, vy: 0, life: LIMITS.nutrientLife, carriedBy: null, sourceSample }
}
export function makeAntibody(world: World, source: Cell, sample: Sample | null): Antibody {
  const heading = Math.atan2(source.vy, source.vx)
  const offset = definitionOf(world, source).radius + LIMITS.antibodyRadius + 0.01
  return { id: world.nextAntibodyId++,
    x: wrapCoordinate(source.x + Math.cos(heading) * offset, LIMITS.width),
    y: wrapCoordinate(source.y + Math.sin(heading) * offset, LIMITS.height), vx: 0, vy: 0,
    life: source.typeId === INFECTED ? LIMITS.antibodyLife : definitionOf(world, source).antibodyLifespan,
    sourceCellId: source.id, sourceSample: sample }
}

function typeCode(world: World, cell: Cell): number {
  if (cell.typeId === PATHOGEN.id) return -1
  if (cell.infected) return -0.75
  const index = world.definitions.findIndex(definition => definition.id === cell.typeId)
  return index < 0 ? 0 : 0.25 + index / Math.max(1, world.definitions.length - 1) * 0.5
}
export function sense(world: World, cell: Cell, d: CellDefinition): number[] {
  const bins = Array(d.visionDirections).fill(0) as number[]
  const heading = Math.atan2(cell.vy, cell.vx)
  const nearest = Array<number>(d.visionDirections).fill(Infinity)
  const consider = (target: { x: number; y: number }, code: number) => {
    const delta = displacement(cell, target)
    const length = Math.hypot(delta.x, delta.y)
    if (length > d.vision) return
    const angle = Math.atan2(delta.y, delta.x) - heading
    const normalized = (angle + Math.PI * 2) % (Math.PI * 2)
    const index = Math.floor(normalized / (Math.PI * 2) * d.visionDirections) % d.visionDirections
    if (length < nearest[index]) { nearest[index] = length; bins[index] = code * (1 - length / d.vision) }
  }
  for (const other of world.cells) {
    if (cell !== other && other.life > 0) consider(other, typeCode(world, other))
  }
  for (const nutrient of world.nutrients) {
    // 携带中的养料属于运输者状态，不作为独立目标遮挡方向感知。
    if (nutrient.carriedBy === null && nutrient.life > 0) consider(nutrient, 0.125)
  }
  return [cell.life / d.lifespan, cell.nutrient / d.nutrientCapacity,
    cell.vx / Math.max(1, d.speedMax), cell.vy / Math.max(1, d.speedMax), cell.carriedNutrient ? 1 : 0, ...bins]
}

export function kill(world: World, cell: Cell, reason: 'starved' | 'old' | 'killed' | 'expired' = 'old'): void {
  // 生命周期在 advanceCell 中先递减到零，旧的提前返回会跳过死亡惩罚和样本收集。
  if (cell.life <= 0 && reason === 'killed') return
  if (cell.carriedNutrient) {
    const carriedNutrient = world.nutrients.find(item => item.carriedBy === cell.id)
    world.nutrients.push(makeNutrient(world, cell.x, cell.y, carriedNutrient?.sourceSample ?? null))
    world.nutrients = world.nutrients.filter(item => item.carriedBy !== cell.id)
    cell.carriedNutrient = false
  }
  if (reason === 'starved') {
    reward(world, cell, -4)
    if (!definitionOf(world, cell).canCarry) rewardNearby(world, cell, -0.5, ally => definitionOf(world, ally).canCarry)
  }
  if (reason === 'killed' && (cell.typeId === PATHOGEN.id || !cell.infected)) reward(world, cell, -2)
  if (reason === 'expired' && cell.typeId === PATHOGEN.id) reward(world, cell, -2)
  collect(world, cell)
  cell.life = 0
  world.stats.deaths++
}

export function absorbNearestNutrient(world: World, cell: Cell): boolean {
  const definition = definitionOf(world, cell)
  // 生产者的储备来自自身合成，不通过吸收外部养料维持生产循环。
  if (definition.canProduce) return false
  // 只有缺口严格大于一个养料颗粒的补充量时才自动吸收，避免为微小缺口浪费实体。
  if (definition.nutrientCapacity - cell.nutrient <= 50) return false
  const nutrient = world.nutrients.filter(item => item.carriedBy === null && item.life > 0
    && distance(item, cell) <= definition.radius + LIMITS.nutrientRadius)
    .sort((a, b) => distance(a, cell) - distance(b, cell))[0]
  if (!nutrient) return false
  cell.nutrient = Math.min(definition.nutrientCapacity, cell.nutrient + 50)
  world.nutrients = world.nutrients.filter(item => item !== nutrient)
  reward(world, cell, 0.12)
  creditNutrientSource(world, nutrient.sourceSample, 0.35)
  return true
}

export function creditNutrientSource(world: World, sample: Sample | null | undefined, amount: number): void {
  if (!sample || world.training || world.trainingBatchSize === 0) return
  const isPending = world.cells.some(cell => cell.pending === sample)
  if (world.samples.includes(sample) || isPending) rewardSampleAction(sample, 2, amount)
}

export function contact(world: World, random = Math.random): void {
  const pathogens = world.cells.filter(cell => cell.typeId === PATHOGEN.id && cell.life > 0 && cell.antibodyBound <= 0)
  for (const host of world.cells) {
    if (host.typeId === PATHOGEN.id || host.infected || host.life <= 0) continue
    const definition = definitionOf(world, host)
    for (const pathogen of pathogens) {
      if (pathogen.life <= 0 || distance(host, pathogen) > definition.radius + world.pathogenDefinition.radius) continue
      if (definition.immunity === 'susceptible') {
        reward(world, host, -2)
        reward(world, pathogen, 2)
        collect(world, host); collect(world, pathogen)
        pathogen.life = 0; host.infected = true
        host.life = world.infectedDefinition.lifespan * (0.9 + random() * 0.2)
        host.nutrient = Math.min(world.infectedDefinition.nutrientCapacity, host.nutrient)
        host.infectedTime = 0; host.vx = 0; host.vy = 0; host.outputs = []; host.actions = []; host.pending = null; host.decisionTime = 0
        world.stats.infected++; addEvent(world, `${definition.name} 被感染`); break
      }
    }
  }
}
