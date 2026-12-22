import { LIMITS, PATHOGEN, strategyId } from './definitions'
import { creditNutrientSource, definitionOf, distance, displacement, kill, makeAntibody, makeNutrient, needsNutrient, reward, rewardAction, rewardNearby, rewardSample } from './mechanics'
import { INFECTED, type Cell, type CellDefinition, type World } from './types'

function actionIndex(definition: CellDefinition, name: 'produce' | 'carry' | 'split' | 'kill' | 'antibody'): number {
  let index = 2
  if (name === 'produce') return index
  if (definition.canProduce) index++
  if (name === 'carry') return index
  if (definition.canCarry) index++
  if (name === 'split') return index
  if (definition.canSplit) index++
  if (name === 'kill') return index
  if (definition.canKill) index++
  return index
}

function produce(world: World, cell: Cell, definition: CellDefinition): void {
  const index = actionIndex(definition, 'produce')
  if (cell.nutrient < 50 || world.nutrients.length >= LIMITS.population * 2) return rewardAction(world, cell, index, -0.1)
  cell.nutrient -= 50
  const sourceSample = cell.pending
  world.nutrients.push(makeNutrient(world, cell.x, cell.y, sourceSample))
  const demand = nearbyHungryFriends(world, cell).length
  const resultReward = demand ? 0.15 : -0.12
  rewardAction(world, cell, index, resultReward)
}

function nearbyHungryFriends(world: World, source: Cell): Cell[] {
  return world.cells.filter(cell => cell !== source && cell.life > 0 && !cell.infected && cell.typeId !== PATHOGEN.id
    && !definitionOf(world, cell).canProduce && needsNutrient(world, cell) && distance(cell, source) <= LIMITS.broadcastRadius)
}

function transport(world: World, cell: Cell, definition: CellDefinition): void {
  const index = actionIndex(definition, 'carry')
  if (cell.carriedNutrient) {
    const nutrient = world.nutrients.find(item => item.carriedBy === cell.id)
    if (!nutrient) cell.carriedNutrient = false
    else {
      nutrient.x = cell.x; nutrient.y = cell.y
      const receiver = nearbyHungryFriends(world, cell).sort((a, b) => distance(a, cell) - distance(b, cell))[0]
      if (!receiver || !cell.actions[index]) return
      const amount = Math.min(50, definitionOf(world, receiver).nutrientCapacity - receiver.nutrient)
      if (amount <= 0) return rewardAction(world, cell, index, -0.08)
      receiver.nutrient += amount
      creditNutrientSource(world, nutrient.sourceSample, 0.35)
      world.nutrients = world.nutrients.filter(item => item !== nutrient)
      cell.carriedNutrient = false
      rewardAction(world, cell, index, 0.85)
      reward(world, receiver, 0.2)
      return
    }
  }
  if (!cell.actions[index]) return
  const nutrient = world.nutrients.filter(item => item.carriedBy === null && distance(item, cell) <= definition.radius + LIMITS.nutrientRadius)
    .sort((a, b) => distance(a, cell) - distance(b, cell))[0]
  if (!nutrient) return rewardAction(world, cell, index, -0.1)
  nutrient.carriedBy = cell.id; cell.carriedNutrient = true; rewardAction(world, cell, index, 0.04)
}

function split(world: World, cell: Cell, definition: CellDefinition, random: () => number): void {
  const index = actionIndex(definition, 'split')
  if (cell.cooldown > 0 || cell.nutrient < definition.splitCost + 20 || world.cells.length >= LIMITS.population) return rewardAction(world, cell, index, -0.16)
  const angle = random() * Math.PI * 2
  const child = { ...cell, id: world.nextId++, x: cell.x + Math.cos(angle) * definition.radius * 2.2,
    y: cell.y + Math.sin(angle) * definition.radius * 2.2, age: 0, life: definition.lifespan * (0.9 + random() * 0.2),
    nutrient: (cell.nutrient - definition.splitCost) / 2, pending: null, deferredReward: 0, lifetimeReward: 0,
    carriedNutrient: false, antibodyBound: 0, inputs: [], outputs: [], actions: [], decisionTime: 0 }
  cell.nutrient = child.nutrient
  cell.cooldown = definition.cooldown; world.cells.push(child); world.stats.born++
  rewardAction(world, cell, index, 0.35 + Math.min(0.35, child.nutrient / 50 * 0.35))
}

function directionTarget(world: World, cell: Cell, maxDistance: number): Cell | null {
  const length = Math.hypot(cell.vx, cell.vy) || 1; const dx = cell.vx / length, dy = cell.vy / length
  return world.cells.filter(other => other !== cell && other.life > 0 && distance(cell, other) <= maxDistance)
    .map(other => ({ other, delta: displacement(cell, other) }))
    .filter(item => (item.delta.x * dx + item.delta.y * dy) / Math.max(1, Math.hypot(item.delta.x, item.delta.y)) > 0.55)
    .sort((a, b) => distance(cell, a.other) - distance(cell, b.other))[0]?.other ?? null
}

function killTarget(world: World, cell: Cell, definition: CellDefinition): void {
  const index = actionIndex(definition, 'kill')
  if (cell.nutrient < definition.killCost) return rewardAction(world, cell, index, -0.15)
  const target = directionTarget(world, cell, definition.vision * 0.7)
  if (!target) return rewardAction(world, cell, index, -0.12)
  cell.nutrient -= definition.killCost; const threat = target.typeId === PATHOGEN.id; const host = target.infected
  kill(world, target, 'killed'); world.stats.killed++
  if (threat) { rewardAction(world, cell, index, 1.8); rewardNearby(world, cell, 0.3, ally => ally !== cell && definitionOf(world, ally).canAntibody) }
  else if (host) rewardAction(world, cell, index, 0)
  else rewardAction(world, cell, index, -1.5)
}

function releaseAntibody(world: World, cell: Cell, definition: CellDefinition): void {
  const index = actionIndex(definition, 'antibody')
  if (cell.abilityCooldown > 0) return rewardAction(world, cell, index, -0.08)
  if (cell.nutrient < definition.antibodyCost) return rewardAction(world, cell, index, -0.12)
  const heading = Math.atan2(cell.vy, cell.vx)
  const position = {
    x: (cell.x + Math.cos(heading) * (definition.radius + LIMITS.antibodyRadius + 0.01) + LIMITS.width) % LIMITS.width,
    y: (cell.y + Math.sin(heading) * (definition.radius + LIMITS.antibodyRadius + 0.01) + LIMITS.height) % LIMITS.height,
  }
  const target = world.cells.filter(other => other !== cell && other.life > 0 && (other.typeId === PATHOGEN.id || other.infected))
    .map(other => ({ other, delta: displacement(cell, other) }))
    .filter(item => (item.delta.x * cell.vx + item.delta.y * cell.vy) > 0
      && distance(position, item.other) <= definitionOf(world, item.other).radius + LIMITS.antibodyRadius + 4)
    .sort((a, b) => distance(cell, a.other) - distance(cell, b.other))[0]?.other
  if (!target) return rewardAction(world, cell, index, -0.12)
  cell.nutrient -= definition.antibodyCost
  const decision = cell.pending ?? { typeId: strategyId(cell), inputs: [...cell.inputs], actions: [...cell.actions], reward: 0 }
  world.antibodies.push(makeAntibody(world, cell, decision))
  cell.abilityCooldown = LIMITS.antibodyCooldown
  rewardAction(world, cell, index, -0.04)
}

function releasePathogen(world: World, cell: Cell, random: () => number, spawn: (source: Cell, random: () => number) => boolean | null): void {
  if (!cell.actions[2] || cell.cooldown > 0) return
  const result = spawn(cell, random)
  if (result === null) return
  rewardAction(world, cell, 2, result ? 2 : -0.15); if (result) cell.cooldown = LIMITS.infectionInterval
}

export function performAbilities(world: World, cell: Cell, definition: CellDefinition, random: () => number,
  spawnInfection: (source: Cell, random: () => number) => boolean | null): void {
  if (cell.antibodyBound > 0) return
  if (definition.id === INFECTED || definition.id === PATHOGEN.id) return releasePathogen(world, cell, random, spawnInfection)
  let index = 2
  if (definition.canProduce) { if (cell.actions[index]) produce(world, cell, definition); index++ }
  if (definition.canCarry) { transport(world, cell, definition); index++ }
  if (definition.canSplit) { if (cell.actions[index]) split(world, cell, definition, random); index++ }
  if (definition.canKill) { if (cell.actions[index]) killTarget(world, cell, definition); index++ }
  if (definition.canAntibody && cell.actions[index]) releaseAntibody(world, cell, definition)
}

export function resolveAntibodies(world: World): void {
  for (const antibody of world.antibodies) antibody.life -= LIMITS.dt
  resolveAntibodyContacts(world)
}

export function resolveAntibodyContacts(world: World): void {
  for (const antibody of world.antibodies) {
    if (antibody.life <= 0) {
      rewardAntibodySource(world, antibody, -0.3)
      continue
    }
    const target = world.cells.find(cell => cell.life > 0 && (cell.typeId === PATHOGEN.id || cell.infected) && distance(cell, antibody) <= definitionOf(world, cell).radius + LIMITS.antibodyRadius)
    if (target) {
      target.antibodyBound = Math.max(target.antibodyBound, LIMITS.antibodyLock)
      rewardAntibodySource(world, antibody, 1.2)
      reward(world, target, -0.8)
      antibody.life = 0
    }
  }
  world.antibodies = world.antibodies.filter(antibody => antibody.life > 0)
}

function rewardAntibodySource(world: World, antibody: NonNullable<World['antibodies'][number]>, amount: number): void {
  if (world.training || world.trainingBatchSize === 0) return
  const source = world.cells.find(cell => cell.id === antibody.sourceCellId)
  const sampleIsActive = antibody.sourceSample && (world.samples.includes(antibody.sourceSample)
    || source?.pending === antibody.sourceSample)
  if (sampleIsActive) rewardSample(antibody.sourceSample, amount)
  else if (source) reward(world, source, amount)
  else if (antibody.sourceSample) {
    // 来源个体已经死亡且样本可能正在训练中，保留结果供下一批训练使用。
    rewardSample(antibody.sourceSample, amount)
    if (!world.samples.includes(antibody.sourceSample)) world.samples.push(antibody.sourceSample)
  }
}
