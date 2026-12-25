import { definitionErrors, infectedDefinitionErrors, isTrainingBatchSize, INFECTED_DEFINITION, LIMITS, normalizeInfectedDefinition, PATHOGEN, pathogenDefinitionErrors, strategyId } from './definitions'
import { guidedActionProbability, createNetwork, forward } from './network'
import { addEvent, clamp, collect, definitionOf, displacement, distance, kill, makeCell, makeSample, rewardAction, wrapCoordinate } from './mechanics'
import { movementActionRewards, observe } from './perception'
import { count } from './diagnostics'
import { performAbilities, resolveAntibodies, resolveAntibodyContacts } from './abilities'
import type { Cell, CellDefinition, Difficulty, Network, World } from './types'

export const spawnCell = makeCell

export function createWorld(definitions: CellDefinition[], difficulty: Difficulty, models?: Record<string, Network>, random = Math.random,
  pathogenDefinition: CellDefinition = PATHOGEN, trainingBatchSize: World['trainingBatchSize'] = LIMITS.batch,
  infectedDefinition: CellDefinition = INFECTED_DEFINITION): World {
  const errors = definitionErrors(definitions)
  errors.push(...pathogenDefinitionErrors(pathogenDefinition), ...infectedDefinitionErrors(infectedDefinition))
  if (!isTrainingBatchSize(trainingBatchSize)) errors.push('训练批次选项无效')
  if (errors.length) throw new Error(errors.join('，'))
  const normalizedInfectedDefinition = normalizeInfectedDefinition(infectedDefinition)
  const strategyDefinitions = [...definitions, pathogenDefinition, normalizedInfectedDefinition]
  const networks = models ? structuredClone(models) : {}
  for (const definition of strategyDefinitions) if (!networks[definition.id]) networks[definition.id] = createNetwork(definition, random)
  const world: World = {
    definitions: structuredClone(definitions), pathogenDefinition: structuredClone(pathogenDefinition), infectedDefinition: normalizedInfectedDefinition,
    difficulty, trainingBatchSize, models: networks, cells: [], effects: [], metrics: { since: 0, roles: {} }, antibodies: [], safeZone: { x: 500, y: 360, radius: 205 },
    time: 0, round: 1, roundTime: 0, nextId: 1, nextAntibodyId: 1,
    samples: [], trainingSamples: [], training: false,
    stats: { born: 0, infected: 0, killed: 0, deaths: 0, reward: 0 }, events: [],
  }
  startRound(world, random)
  return world
}

function spawnPathogen(world: World, random: () => number): boolean {
  if (world.cells.filter(cell => cell.life > 0).length >= LIMITS.population) return false
  for (let attempt = 0; attempt < 40; attempt++) {
    const point = { x: 12 + random() * (LIMITS.width - 24), y: 12 + random() * (LIMITS.height - 24) }
    if (distance(point, world.safeZone) > world.safeZone.radius + 15 && world.cells.every(cell => distance(point, cell) > 28)) {
      world.cells.push(makeCell(world, world.pathogenDefinition, point.x, point.y, random)); return true
    }
  }
  world.cells.push(makeCell(world, world.pathogenDefinition, world.safeZone.x + 310, world.safeZone.y, random)); return true
}

function startRound(world: World, random: () => number): void {
  world.cells = []; world.effects = []; world.antibodies = []; world.roundTime = 0
  world.safeZone = { x: 360 + random() * 280, y: 280 + random() * 160, radius: 205 }
  for (const definition of world.definitions) {
    for (let index = 0; index < LIMITS.initialCells; index++) {
      const angle = random() * Math.PI * 2
      const radius = Math.sqrt(random()) * (world.safeZone.radius - 25)
      world.cells.push(makeCell(world, definition, world.safeZone.x + Math.cos(angle) * radius, world.safeZone.y + Math.sin(angle) * radius, random))
    }
  }
  // 困难模式让部分病菌从靠近易感者的无菌区外缘发起进攻，仍需策略主动感染。
  const exposed = world.difficulty === 'hard' ? world.cells
    .filter(c => definitionOf(world, c).immunity === 'susceptible')
    .sort((a, b) => distance(b, world.safeZone) - distance(a, world.safeZone)).slice(0, 4) : []
  for (const cell of exposed) {
    const angle = Math.atan2(cell.y - world.safeZone.y, cell.x - world.safeZone.x)
    const radius = world.safeZone.radius + 16
    const x = world.safeZone.x + Math.cos(angle) * radius
    const y = world.safeZone.y + Math.sin(angle) * radius
    if (world.cells.some(other => distance({ x, y }, other) < 28)) spawnPathogen(world, random)
    else world.cells.push(makeCell(world, world.pathogenDefinition, x, y, random))
  }
  for (let index = exposed.length; index < LIMITS.initialPathogens; index++) spawnPathogen(world, random)
  resolveCollisions(world); addEvent(world, `第 ${world.round} 轮开始 · 无菌区已建立`)
}

export function resolveCollisions(world: World): void {
  const cells = world.cells.filter(cell => cell.life > 0)
  const radii = cells.map(cell => definitionOf(world, cell).radius)
  for (let pass = 0; pass < 3; pass++) for (let i = 0; i < cells.length; i++) {
    const first = cells[i]; const firstRadius = radii[i]
    for (let j = i + 1; j < cells.length; j++) {
      const second = cells[j]; const secondRadius = radii[j]
      const delta = displacement(first, second)
      const minimum = firstRadius + secondRadius
      const squared = delta.x * delta.x + delta.y * delta.y
      if (squared >= minimum * minimum) continue
      let length = Math.sqrt(squared)
      if (length < 1e-6) { const angle = ((first.id * 31 + second.id * 17) % 360) * Math.PI / 180; delta.x = Math.cos(angle); delta.y = Math.sin(angle); length = 1 }
      const nx = delta.x / length, ny = delta.y / length; const firstMass = firstRadius ** 2, secondMass = secondRadius ** 2
      const inverseMassSum = 1 / firstMass + 1 / secondMass; const overlap = minimum - length + 0.01
      first.x = wrapCoordinate(first.x - nx * overlap / firstMass / inverseMassSum, LIMITS.width)
      first.y = wrapCoordinate(first.y - ny * overlap / firstMass / inverseMassSum, LIMITS.height)
      second.x = wrapCoordinate(second.x + nx * overlap / secondMass / inverseMassSum, LIMITS.width)
      second.y = wrapCoordinate(second.y + ny * overlap / secondMass / inverseMassSum, LIMITS.height)
      const closingSpeed = (second.vx - first.vx) * nx + (second.vy - first.vy) * ny
      if (closingSpeed < 0) { const impulse = -closingSpeed * 0.5 / inverseMassSum; first.vx -= impulse * nx / firstMass; first.vy -= impulse * ny / firstMass; second.vx += impulse * nx / secondMass; second.vy += impulse * ny / secondMass }
    }
  }
  for (const antibody of world.antibodies) pushEntity(world, cells, antibody, LIMITS.antibodyRadius)
}

function pushEntity(world: World, cells: Cell[], entity: { x: number; y: number }, radius: number): void {
  for (const cell of cells) {
    const delta = displacement(cell, entity)
    const length = Math.hypot(delta.x, delta.y)
    const minimum = definitionOf(world, cell).radius + radius
    if (length >= minimum) continue
    // 直接解除重叠，不给实体施加持续速度。完全重合时沿细胞运动方向推出。
    const heading = length > 1e-6 ? Math.atan2(delta.y, delta.x) : Math.atan2(cell.vy, cell.vx)
    entity.x = wrapCoordinate(cell.x + Math.cos(heading) * (minimum + 0.01), LIMITS.width)
    entity.y = wrapCoordinate(cell.y + Math.sin(heading) * (minimum + 0.01), LIMITS.height)
  }
}

function decide(world: World, cell: Cell, definition: CellDefinition, random: () => number): void {
  if (!world.training && world.trainingBatchSize > 0) collect(world, cell)
  const { inputs, direction, fleeing, options } = observe(world, cell, definition)
  cell.inputs = inputs
  const model = world.models[strategyId(cell)]
  const activations = forward(model, cell.inputs); cell.outputs = activations[activations.length - 1]
  const trainingEnabled = world.trainingBatchSize > 0
  cell.actions = cell.outputs.map((probability, index) => {
    const component = index === 0 ? direction.x : index === 1 ? direction.y : 0
    return random() < guidedActionProbability(probability, component, trainingEnabled) ? 1 : 0
  })
  const horizontal = cell.actions[0] ? 1 : -1, vertical = cell.actions[1] ? 1 : -1
  const certainty = (Math.abs(cell.outputs[0] - 0.5) + Math.abs(cell.outputs[1] - 0.5)) * 2
  const magnitude = 0.35 + Math.min(1, certainty) * 0.65
  const length = Math.SQRT2
  const speed = definition.speedMin + (definition.speedMax - definition.speedMin) * magnitude
  cell.vx = horizontal / length * speed; cell.vy = vertical / length * speed
  cell.decisionTime = LIMITS.decisionInterval
  cell.pending = world.training || world.trainingBatchSize === 0 ? null : makeSample(cell, cell.inputs, cell.actions)
  movementActionRewards(direction, cell.actions).forEach((amount, index) => rewardAction(world, cell, index, amount))
  count(world, definition.id, 'decisions')
  if (cell.nutrient < definition.nutrientCapacity * 0.25) count(world, definition.id, 'low')
  if (fleeing) {
    count(world, definition.id, 'danger')
    if (cell.vx * direction.x + cell.vy * direction.y > 0) count(world, definition.id, 'away')
  }
  performAbilities(world, cell, definition, random, options)
}

function advanceCell(world: World, cell: Cell, random: () => number): void {
  const definition = definitionOf(world, cell)
  cell.age += LIMITS.dt
  cell.cooldown = Math.max(0, cell.cooldown - LIMITS.dt)
  cell.abilityCooldown = Math.max(0, cell.abilityCooldown - LIMITS.dt)
  cell.life -= LIMITS.dt
  if (definition.canProduce) {
    const generated = Math.min(definition.nutrientCapacity - cell.nutrient, definition.productionRate * LIMITS.dt)
    cell.nutrient += generated
    count(world, definition.id, 'produced', generated)
  } else cell.nutrient = clamp(cell.nutrient - definition.nutrientRate * LIMITS.dt, 0, definition.nutrientCapacity)
  if (cell.nutrient <= 0) return kill(world, cell, 'starved')
  if (cell.life <= 0) return kill(world, cell, cell.typeId === PATHOGEN.id ? 'expired' : 'old')
  if (cell.infected) cell.infectedTime += LIMITS.dt
  if (cell.antibodyBound > 0) {
    cell.antibodyBound = Math.max(0, cell.antibodyBound - LIMITS.dt)
    return
  }
  cell.decisionTime -= LIMITS.dt
  if (cell.decisionTime < 1e-8) decide(world, cell, definition, random)
  if (cell.life <= 0) return
  cell.x = wrapCoordinate(cell.x + cell.vx * LIMITS.dt, LIMITS.width)
  cell.y = wrapCoordinate(cell.y + cell.vy * LIMITS.dt, LIMITS.height)
}

export function stepWorld(world: World, random = Math.random): void {
  const previous = Math.floor(world.roundTime / LIMITS.pathogenInterval)
  world.time += LIMITS.dt; world.roundTime += LIMITS.dt
  world.effects = world.effects.filter(effect => world.time - effect.time < LIMITS.effectDuration)
  resolveAntibodies(world)
  for (const cell of [...world.cells]) if (cell.life > 0) advanceCell(world, cell, random)
  // 移动后先结算抗体命中，避免目标把抗体推出接触范围而绕过限制。
  resolveAntibodyContacts(world); resolveCollisions(world)
  world.cells = world.cells.filter(cell => cell.life > 0)
  if (world.difficulty !== 'easy' && Math.floor(world.roundTime / LIMITS.pathogenInterval) > previous) spawnPathogen(world, random)
  if (shouldStartNextRound(world)) { world.round++; startRound(world, random) }
}

function shouldStartNextRound(world: World): boolean {
  if (world.trainingBatchSize === 0) return false
  const alive = world.cells.filter(cell => cell.life > 0)
  const strategyKinds = new Set(alive.map(strategyId))
  const hasOrdinaryCell = alive.some(cell => cell.typeId !== PATHOGEN.id && !cell.infected)
  // 自定义场景可能只有一两类玩家，不能刚开始就因种类数不足而反复重置。
  return alive.length < 10 || (world.definitions.length >= 4 && strategyKinds.size <= 3) || !hasOrdinaryCell
}
