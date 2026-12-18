import { LIMITS, PATHOGEN, strategyId } from './definitions'
import { INFECTED, type Cell, type CellDefinition, type Sample, type World } from './types'

export const distance = (a: { x: number; y: number }, b: { x: number; y: number }) => Math.hypot(a.x - b.x, a.y - b.y)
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

function boundedReward(value: number): number {
  return clamp(value, -LIMITS.rewardLimit, LIMITS.rewardLimit)
}

export function reward(world: World, cell: Cell, amount: number): void {
  if (!amount) return
  world.stats.reward += amount
  cell.lifetimeReward += amount
  if (cell.pending) cell.pending.reward = boundedReward(cell.pending.reward + amount)
  else cell.deferredReward = boundedReward(cell.deferredReward + amount)
}

export function rewardAction(world: World, cell: Cell, actionIndex: number, amount: number): void {
  if (!amount) return
  world.stats.reward += amount
  cell.lifetimeReward += amount
  if (cell.pending) {
    const rewards = cell.pending.actionRewards ?? Array(cell.pending.actions.length).fill(0) as number[]
    rewards[actionIndex] = boundedReward((rewards[actionIndex] ?? 0) + amount)
    cell.pending.actionRewards = rewards
  } else {
    cell.deferredReward = boundedReward(cell.deferredReward + amount)
  }
}

export function rewardNearby(
  world: World,
  center: Cell,
  amount: number,
  qualifies: (cell: Cell) => boolean,
): Cell[] {
  const recipients = world.cells.filter(cell => cell !== center && cell.life > 0 && qualifies(cell)
    && distance(cell, center) <= LIMITS.broadcastRadius)
    .sort((a, b) => distance(a, center) - distance(b, center))
    .slice(0, LIMITS.broadcastCount)
  recipients.forEach(cell => reward(world, cell, amount))
  return recipients
}

export function makeSample(cell: Cell, inputs: number[], actions: number[]): Sample {
  // The sample records this exact decision. Its reward accumulates until the next decision,
  // so immediate ability outcomes and short-term consequences train the action that caused them.
  const sample = { typeId: strategyId(cell), inputs: [...inputs], actions: [...actions], actionRewards: Array(actions.length).fill(0) as number[], reward: cell.deferredReward }
  cell.deferredReward = 0
  return sample
}

export function collect(world: World, cell: Cell): void {
  if (!cell.pending) return
  const limit = world.training ? world.trainingBatchSize * 2 : world.trainingBatchSize
  if (world.samples.length < limit) {
    cell.pending.reward = boundedReward(cell.pending.reward)
    world.samples.push(cell.pending)
  }
  cell.pending = null
}

function settleLineage(world: World, cell: Cell): void {
  for (const credit of cell.lineageCredits) {
    const descendantReward = cell.lifetimeReward - credit.rewardAtDifferentiation
    credit.sample.reward = boundedReward(credit.sample.reward + descendantReward * LIMITS.lineageCredit)
    // 延迟信用是每次分化的唯一归因样本，不能因普通采样缓冲满载而丢弃。
    world.samples.push(credit.sample)
  }
  cell.lineageCredits = []
}

export function rememberDifferentiation(cell: Cell): void {
  const sample = cell.pending
  if (sample) cell.lineageCredits.push({ sample, rewardAtDifferentiation: cell.lifetimeReward })
  cell.pending = null
}

export function makeCell(world: World, definition: CellDefinition, x: number, y: number, random = Math.random): Cell {
  const lifespan = definition.lifespan * (0.9 + random() * 0.2)
  return {
    id: world.nextId++, typeId: definition.id, x: clamp(x, definition.radius, LIMITS.width - definition.radius),
    y: clamp(y, definition.radius, LIMITS.height - definition.radius), vx: 0, vy: 0,
    life: lifespan, nutrient: definition.nutrientInitial, age: 0,
    infected: false, infectedTime: 0, cooldown: definition.cooldown,
    decisionTime: 0, inputs: [], outputs: [], actions: [], pending: null,
    deferredReward: 0, lifetimeReward: 0, lineageCredits: [],
  }
}

export function sense(world: World, cell: Cell, d: CellDefinition): number[] {
  const bins = Array(d.visionDirections).fill(0) as number[]
  let infected = 0
  for (const other of world.cells) {
    if (cell === other) continue
    const length = distance(cell, other)
    if (length > d.vision) continue
    const angle = (Math.atan2(other.y - cell.y, other.x - cell.x) + Math.PI * 2) % (Math.PI * 2)
    const index = Math.floor(angle / (Math.PI * 2) * bins.length)
    const value = (1 - length / d.vision) * (other.typeId === PATHOGEN.id || other.infected ? -1 : 1)
    if (Math.abs(value) > Math.abs(bins[index])) bins[index] = value
    if (other.infected) infected++
  }
  return [cell.life / d.lifespan, cell.nutrient / d.nutrientCapacity,
    cell.vx / Math.max(1, d.speedMax), cell.vy / Math.max(1, d.speedMax), Math.min(1, infected / 5), ...bins]
}

export function kill(world: World, cell: Cell, reason: 'starved' | 'old' | 'killed' | 'expired'): void {
  if (cell.life === 0) return
  if (reason === 'starved') reward(world, cell, -3)
  if (reason === 'killed') reward(world, cell, -2)
  if (reason === 'old' && cell.infected) reward(world, cell, -2)
  if (reason === 'expired' && cell.typeId === PATHOGEN.id) reward(world, cell, -2)
  collect(world, cell)
  settleLineage(world, cell)
  cell.life = 0
  world.stats.deaths++
}

export function contact(world: World, random = Math.random): void {
  const pathogens = world.cells.filter(cell => cell.typeId === PATHOGEN.id && cell.life > 0)
  for (const host of world.cells) {
    if (host.typeId === PATHOGEN.id || host.infected || host.life <= 0) continue
    const definition = definitionOf(world, host)
    for (const pathogen of pathogens) {
      if (pathogen.life <= 0 || distance(host, pathogen) > definition.radius + world.pathogenDefinition.radius) continue
      if (definition.immunity === 'killer') {
        kill(world, pathogen, 'killed')
        reward(world, host, 2)
        rewardNearby(world, host, 0.5, cell => cell.typeId !== PATHOGEN.id && !cell.infected
          && definitionOf(world, cell).immunity === 'resistant')
        world.stats.killed++
      } else if (definition.immunity === 'susceptible') {
        reward(world, host, -3)
        reward(world, pathogen, 3)
        rewardNearby(world, host, -0.5, cell => cell.typeId !== PATHOGEN.id && !cell.infected
          && definitionOf(world, cell).immunity !== 'susceptible')
        collect(world, host)
        collect(world, pathogen)
        pathogen.life = 0
        host.infected = true
        host.life = world.infectedDefinition.lifespan * (0.9 + random() * 0.2)
        host.infectedTime = 0
        host.vx = 0
        host.vy = 0
        host.outputs = []
        host.actions = []
        host.pending = null
        host.decisionTime = 0
        world.stats.infected++
        addEvent(world, `${definition.name} 被感染`)
        break
      } else {
        const angle = Math.atan2(pathogen.y - host.y, pathogen.x - host.x)
        pathogen.x = clamp(host.x + Math.cos(angle) * (definition.radius + world.pathogenDefinition.radius + 1), 8, LIMITS.width - 8)
        pathogen.y = clamp(host.y + Math.sin(angle) * (definition.radius + world.pathogenDefinition.radius + 1), 8, LIMITS.height - 8)
        pathogen.vx *= -1
        pathogen.vy *= -1
        reward(world, host, 0.1)
        reward(world, pathogen, -0.1)
      }
    }
  }
}
