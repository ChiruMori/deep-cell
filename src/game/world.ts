import { definitionErrors, infectedDefinitionErrors, isTrainingBatchSize, INFECTED_DEFINITION, LIMITS, normalizeInfectedDefinition, PATHOGEN, pathogenDefinitionErrors, strategyId } from './definitions'
import { createNetwork, forward } from './network'
import { addEvent, clamp, collect, contact, definitionOf, distance, kill, makeCell, makeSample, reward, rewardAction, rewardNearby, sense } from './mechanics'
import { performAbilities } from './abilities'
import type { Cell, CellDefinition, Difficulty, Network, World } from './types'

export const spawnCell = makeCell

export function createWorld(
  definitions: CellDefinition[], difficulty: Difficulty, models?: Record<string, Network>, random = Math.random,
  pathogenDefinition: CellDefinition = PATHOGEN, trainingBatchSize: World['trainingBatchSize'] = LIMITS.batch,
  infectedDefinition: CellDefinition = INFECTED_DEFINITION,
): World {
  const errors = definitionErrors(definitions)
  errors.push(...pathogenDefinitionErrors(pathogenDefinition), ...infectedDefinitionErrors(infectedDefinition))
  if (!isTrainingBatchSize(trainingBatchSize)) errors.push('训练批次选项无效')
  if (errors.length) throw new Error(errors.join('，'))
  const normalizedInfectedDefinition = normalizeInfectedDefinition(infectedDefinition)
  const strategyDefinitions = [...definitions, pathogenDefinition, normalizedInfectedDefinition]
  const networks = models ? structuredClone(models) : {}
  for (const definition of strategyDefinitions) {
    if (!networks[definition.id]) networks[definition.id] = createNetwork(definition, random)
  }
  const world: World = {
    definitions: structuredClone(definitions), pathogenDefinition: structuredClone(pathogenDefinition),
    infectedDefinition: normalizedInfectedDefinition, difficulty, trainingBatchSize, models: networks,
    cells: [], safeZone: { x: 500, y: 360, radius: 205 }, time: 0, round: 1,
    roundTime: 0, nextId: 1, samples: [], training: false,
    stats: { born: 0, infected: 0, killed: 0, deaths: 0, reward: 0 }, events: [],
  }
  startRound(world, random)
  return world
}

function spawnPathogen(world: World, random: () => number, near?: Cell): boolean {
  if (world.cells.filter(cell => cell.life > 0).length >= LIMITS.population) return false
  if (near) {
    const angle = random() * Math.PI * 2
    world.cells.push(makeCell(world, world.pathogenDefinition,
      near.x + Math.cos(angle) * 26, near.y + Math.sin(angle) * 26, random))
    return true
  }
  for (let attempt = 0; attempt < 40; attempt++) {
    const point = { x: 12 + random() * (LIMITS.width - 24), y: 12 + random() * (LIMITS.height - 24) }
    if (distance(point, world.safeZone) > world.safeZone.radius + 15 && world.cells.every(cell => distance(point, cell) > 28)) {
      world.cells.push(makeCell(world, world.pathogenDefinition, point.x, point.y, random))
      return true
    }
  }
  // 满载或固定随机源令尝试点重合时，仍在无菌区外有限次生成。
  const angle = (world.nextId * 2.4) % (Math.PI * 2)
  world.cells.push(makeCell(world, world.pathogenDefinition,
    world.safeZone.x + Math.cos(angle) * 310, world.safeZone.y + Math.sin(angle) * 310, random))
  return true
}

function startRound(world: World, random: () => number): void {
  world.cells = []
  world.roundTime = 0
  world.safeZone = { x: 360 + random() * 280, y: 280 + random() * 160, radius: 205 }
  for (const definition of world.definitions) {
    for (let index = 0; index < LIMITS.initialCells; index++) {
      const angle = random() * Math.PI * 2
      const radius = Math.sqrt(random()) * (world.safeZone.radius - 25)
      world.cells.push(makeCell(world, definition, world.safeZone.x + Math.cos(angle) * radius,
        world.safeZone.y + Math.sin(angle) * radius, random))
    }
  }
  for (let index = 0; index < LIMITS.initialPathogens; index++) spawnPathogen(world, random)
  addEvent(world, `第 ${world.round} 轮开始 · 无菌区已建立`)
}

function decide(world: World, cell: Cell, definition: CellDefinition, random: () => number): void {
  if (!world.training) collect(world, cell)
  cell.inputs = sense(world, cell, definition)
  const model = world.models[strategyId(cell)]
  const activations = forward(model, cell.inputs)
  cell.outputs = activations[activations.length - 1]
  cell.actions = cell.outputs.map(probability => random() < probability ? 1 : 0)
  cell.pending = world.training ? null : makeSample(cell, cell.inputs, cell.actions)
  const speed = cell.actions[2] ? definition.speedMax : definition.speedMin
  cell.vx = (cell.actions[0] * 2 - 1) * speed / Math.SQRT2
  cell.vy = (cell.actions[1] * 2 - 1) * speed / Math.SQRT2
  cell.decisionTime = LIMITS.decisionInterval
  performAbilities(world, cell, definition, random, (source, sourceRandom) =>
    world.difficulty === 'hard' ? spawnPathogen(world, sourceRandom, source) : null)
}

function nearestGoal(world: World, cell: Cell, definition: CellDefinition): Cell | null {
  let candidates: Cell[] = []
  if (cell.typeId === PATHOGEN.id || cell.infected) {
    candidates = world.cells.filter(other => other !== cell && !other.infected && other.typeId !== PATHOGEN.id
      && other.life > 0 && definitionOf(world, other).immunity === 'susceptible')
  } else if (definition.immunity === 'killer') {
    candidates = world.cells.filter(other => other !== cell && other.life > 0
      && (other.typeId === PATHOGEN.id || other.infected))
  } else if (definition.canTransfer) {
    candidates = world.cells.filter(other => other !== cell && !other.infected && other.typeId !== PATHOGEN.id
      && other.life > 0 && other.nutrient / definitionOf(world, other).nutrientCapacity < 0.65)
  } else if (definition.immunity === 'susceptible') {
    candidates = world.cells.filter(other => other.life > 0 && (other.typeId === PATHOGEN.id || other.infected))
  }
  const goal = candidates.filter(other => distance(cell, other) <= definition.vision)
    .sort((a, b) => distance(cell, a) - distance(cell, b))[0]
  return goal ?? null
}

function advanceCell(world: World, cell: Cell, random: () => number): void {
  const definition = definitionOf(world, cell)
  cell.age += LIMITS.dt
  cell.cooldown = Math.max(0, cell.cooldown - LIMITS.dt)
  cell.life -= LIMITS.dt
  if (!cell.infected && cell.typeId !== PATHOGEN.id) {
    cell.nutrient = clamp(cell.nutrient - definition.nutrientRate * LIMITS.dt, 0, definition.nutrientCapacity)
  }
  if (cell.infected) cell.infectedTime += LIMITS.dt
  if (cell.life > 0 && (cell.infected || cell.typeId === PATHOGEN.id || cell.nutrient > 0)) {
    cell.decisionTime -= LIMITS.dt
    if (cell.decisionTime <= 0) decide(world, cell, definition, random)
    const goal = nearestGoal(world, cell, definition)
    const beforeDistance = goal ? distance(cell, goal) : 0
    cell.x = clamp(cell.x + cell.vx * LIMITS.dt, definition.radius, LIMITS.width - definition.radius)
    cell.y = clamp(cell.y + cell.vy * LIMITS.dt, definition.radius, LIMITS.height - definition.radius)
    if (goal) {
      const movedCloser = beforeDistance - distance(cell, goal)
      const isFleeing = definition.immunity === 'susceptible' && !cell.infected
      const movementReward = clamp((isFleeing ? -movedCloser : movedCloser) * 0.002 / 3, -0.02, 0.02)
      for (const actionIndex of [0, 1, 2]) rewardAction(world, cell, actionIndex, movementReward)
    }
    reward(world, cell, 0.0005)
  }
  if (cell.nutrient <= 0 && !cell.infected && cell.typeId !== PATHOGEN.id) {
    if (!definition.canTransfer) rewardNearby(world, cell, -0.5, ally => !ally.infected && ally.typeId !== PATHOGEN.id
      && definitionOf(world, ally).canTransfer)
    kill(world, cell, 'starved')
  } else if (cell.life <= 0) {
    kill(world, cell, cell.typeId === PATHOGEN.id ? 'expired' : 'old')
  }
}

export function stepWorld(world: World, random = Math.random): void {
  const previous = Math.floor(world.roundTime / LIMITS.pathogenInterval)
  world.time += LIMITS.dt
  world.roundTime += LIMITS.dt
  contact(world, random)
  for (const cell of [...world.cells]) if (cell.life > 0) advanceCell(world, cell, random)
  contact(world, random)
  world.cells = world.cells.filter(cell => cell.life > 0)
  if (world.difficulty !== 'easy' && Math.floor(world.roundTime / LIMITS.pathogenInterval) > previous) spawnPathogen(world, random)
  if (!world.cells.some(cell => cell.typeId !== PATHOGEN.id)) {
    world.round++
    startRound(world, random)
  }
}
