import { definitionErrors, infectedDefinitionErrors, isTrainingBatchSize, INFECTED_DEFINITION, LIMITS, normalizeInfectedDefinition, PATHOGEN, pathogenDefinitionErrors, strategyId } from './definitions'
import { guidedActionProbability, createNetwork, forward } from './network'
import { addEvent, absorbNearestNutrient, clamp, collect, contact, definitionOf, displacement, distance, kill, makeCell, makeNutrient, makeSample, movementActionRewards, movementGuidance, reward, rewardAction, sense, wrapCoordinate } from './mechanics'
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
    difficulty, trainingBatchSize, models: networks, cells: [], nutrients: [], antibodies: [], safeZone: { x: 500, y: 360, radius: 205 },
    time: 0, round: 1, roundTime: 0, nextId: 1, nextNutrientId: 1, nextAntibodyId: 1,
    samples: [], trainingSamples: [], training: false,
    stats: { born: 0, infected: 0, killed: 0, deaths: 0, reward: 0 }, events: [],
  }
  startRound(world, random)
  return world
}

function spawnPathogen(world: World, random: () => number, near?: Cell): boolean {
  if (world.cells.filter(cell => cell.life > 0).length >= LIMITS.population) return false
  if (near) {
    const angle = random() * Math.PI * 2
    world.cells.push(makeCell(world, world.pathogenDefinition, near.x + Math.cos(angle) * 26, near.y + Math.sin(angle) * 26, random))
    return true
  }
  for (let attempt = 0; attempt < 40; attempt++) {
    const point = { x: 12 + random() * (LIMITS.width - 24), y: 12 + random() * (LIMITS.height - 24) }
    if (distance(point, world.safeZone) > world.safeZone.radius + 15 && world.cells.every(cell => distance(point, cell) > 28)) {
      world.cells.push(makeCell(world, world.pathogenDefinition, point.x, point.y, random)); return true
    }
  }
  world.cells.push(makeCell(world, world.pathogenDefinition, world.safeZone.x + 310, world.safeZone.y, random)); return true
}

function startRound(world: World, random: () => number): void {
  world.cells = []; world.nutrients = []; world.antibodies = []; world.roundTime = 0
  world.safeZone = { x: 360 + random() * 280, y: 280 + random() * 160, radius: 205 }
  for (const definition of world.definitions) {
    for (let index = 0; index < LIMITS.initialCells; index++) {
      const angle = random() * Math.PI * 2
      const radius = Math.sqrt(random()) * (world.safeZone.radius - 25)
      world.cells.push(makeCell(world, definition, world.safeZone.x + Math.cos(angle) * radius, world.safeZone.y + Math.sin(angle) * radius, random))
    }
  }
  for (let index = 0; index < LIMITS.initialPathogens; index++) spawnPathogen(world, random)
  for (let index = 0; index < LIMITS.initialCells * 2; index++) {
    const angle = random() * Math.PI * 2; const radius = Math.sqrt(random()) * (world.safeZone.radius - 20)
    world.nutrients.push(makeNutrient(world, world.safeZone.x + Math.cos(angle) * radius, world.safeZone.y + Math.sin(angle) * radius))
  }
  resolveCollisions(world); addEvent(world, `第 ${world.round} 轮开始 · 无菌区已建立`)
}

export function resolveCollisions(world: World): void {
  const cells = world.cells.filter(cell => cell.life > 0)
  for (let pass = 0; pass < 3; pass++) for (let i = 0; i < cells.length; i++) {
    const first = cells[i]; const firstRadius = definitionOf(world, first).radius
    for (let j = i + 1; j < cells.length; j++) {
      const second = cells[j]; const secondRadius = definitionOf(world, second).radius
      const delta = displacement(first, second); let length = Math.hypot(delta.x, delta.y); const minimum = firstRadius + secondRadius
      if (length >= minimum) continue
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
  for (const nutrient of world.nutrients) if (nutrient.carriedBy === null) pushEntity(world, cells, nutrient, LIMITS.nutrientRadius)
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
  cell.inputs = sense(world, cell, definition)
  const model = world.models[strategyId(cell)]
  const activations = forward(model, cell.inputs); cell.outputs = activations[activations.length - 1]
  const guidance = movementGuidance(world, cell)
  const trainingEnabled = world.trainingBatchSize > 0
  cell.actions = cell.outputs.map((probability, index) => {
    const component = index === 0 ? guidance.x : index === 1 ? guidance.y : 0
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
  movementActionRewards(guidance, cell.actions).forEach((amount, index) => rewardAction(world, cell, index, amount))
  performAbilities(world, cell, definition, random, (source, sourceRandom) => infectAhead(world, source, sourceRandom))
}

function advanceCell(world: World, cell: Cell, random: () => number): void {
  const definition = definitionOf(world, cell)
  cell.age += LIMITS.dt
  cell.cooldown = Math.max(0, cell.cooldown - LIMITS.dt)
  cell.abilityCooldown = Math.max(0, cell.abilityCooldown - LIMITS.dt)
  cell.life -= LIMITS.dt
  if (definition.canProduce) {
    // 生产者先把自身生产速度转成储备，再由“生产养料”动作支出储备。
    cell.nutrient = clamp(cell.nutrient + definition.productionRate * LIMITS.dt, 0, definition.nutrientCapacity)
  } else cell.nutrient = clamp(cell.nutrient - definition.nutrientRate * LIMITS.dt, 0, definition.nutrientCapacity)
  // 微小的生存信号让长期维持资源和躲避威胁具有可学习的因果结果。
  if (world.trainingBatchSize > 0 && !world.training) reward(world, cell, 0.004)
  const previousInfectedInterval = Math.floor(cell.infectedTime / LIMITS.hostSpawnInterval)
  if (cell.infected) {
    cell.infectedTime += LIMITS.dt
    if (Math.floor(cell.infectedTime / LIMITS.hostSpawnInterval) > previousInfectedInterval && spawnPathogen(world, random, cell)) reward(world, cell, 0.8)
  }
  if (cell.antibodyBound > 0) cell.antibodyBound = Math.max(0, cell.antibodyBound - LIMITS.dt)
  if (cell.life > 0) {
    absorbNearestNutrient(world, cell)
    if (cell.antibodyBound <= 0) {
      cell.decisionTime -= LIMITS.dt
      if (cell.decisionTime <= 0) decide(world, cell, definition, random)
      cell.x = wrapCoordinate(cell.x + cell.vx * LIMITS.dt, LIMITS.width)
      cell.y = wrapCoordinate(cell.y + cell.vy * LIMITS.dt, LIMITS.height)
      // 细胞可能是在本帧移动后才接触颗粒，此时立即吸收而不是等待下一帧。
      absorbNearestNutrient(world, cell)
    }
  }
  if (cell.nutrient <= 0) kill(world, cell, 'starved')
  else if (cell.life <= 0) kill(world, cell, cell.typeId === PATHOGEN.id ? 'expired' : 'old')
}

function infectAhead(world: World, source: Cell, random: () => number): boolean {
  if (source.infected) {
    if (world.cells.length >= LIMITS.population) return false
    spawnPathogen(world, random, source)
    return true
  }
  const length = Math.hypot(source.vx, source.vy) || 1; const dx = source.vx / length, dy = source.vy / length
  const target = world.cells.filter(cell => cell !== source && cell.life > 0 && !cell.infected && cell.typeId !== PATHOGEN.id
    && definitionOf(world, cell).immunity === 'susceptible' && distance(source, cell) <= world.pathogenDefinition.vision)
    .map(cell => ({ cell, delta: displacement(source, cell) })).filter(item => (item.delta.x * dx + item.delta.y * dy) / Math.max(1, distance(source, item.cell)) > 0.55)
    .sort((a, b) => distance(source, a.cell) - distance(source, b.cell))[0]?.cell
  if (!target) return false
  target.infected = true; target.infectedTime = 0; target.life = world.infectedDefinition.lifespan * (0.9 + random() * 0.2)
  target.nutrient = Math.min(target.nutrient, world.infectedDefinition.nutrientCapacity); target.pending = null; target.decisionTime = 0
  collect(world, source)
  source.life = 0; world.stats.infected++; addEvent(world, `${definitionOf(world, target).name} 被病菌感染`); return true
}

export function stepWorld(world: World, random = Math.random): void {
  const previous = Math.floor(world.roundTime / LIMITS.pathogenInterval)
  world.time += LIMITS.dt; world.roundTime += LIMITS.dt
  resolveAntibodies(world); contact(world, random)
  for (const cell of [...world.cells]) if (cell.life > 0) advanceCell(world, cell, random)
  contact(world, random)
  // 移动后先结算抗体命中，避免目标把抗体推出接触范围而绕过限制。
  resolveAntibodyContacts(world); resolveCollisions(world)
  world.nutrients = world.nutrients.filter(item => (item.life -= LIMITS.dt) > 0 && item.carriedBy === null || item.carriedBy !== null)
  world.cells = world.cells.filter(cell => cell.life > 0)
  if (world.difficulty !== 'easy' && Math.floor(world.roundTime / LIMITS.pathogenInterval) > previous) spawnPathogen(world, random)
  if (shouldStartNextRound(world)) { world.round++; startRound(world, random) }
}

function shouldStartNextRound(world: World): boolean {
  if (world.trainingBatchSize === 0) return false
  const alive = world.cells.filter(cell => cell.life > 0)
  const strategyKinds = new Set(alive.map(strategyId))
  const hasOrdinaryCell = alive.some(cell => cell.typeId !== PATHOGEN.id && !cell.infected)
  return alive.length < 10 || strategyKinds.size <= 3 || !hasOrdinaryCell
}
