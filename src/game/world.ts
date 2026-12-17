import { definitionErrors, isTrainingBatchSize, LIMITS, PATHOGEN, pathogenDefinitionErrors } from './definitions'
import { createNetwork, forward } from './network'
import { addEvent, clamp, collect, contact, definitionOf, distance, kill, makeCell, reward, sense } from './mechanics'
import { performAbilities } from './abilities'
import type { Cell, CellDefinition, Difficulty, Network, World } from './types'

export const spawnCell = makeCell

export function createWorld(
  definitions: CellDefinition[], difficulty: Difficulty, models?: Record<string, Network>, random = Math.random,
  pathogenDefinition: CellDefinition = PATHOGEN, trainingBatchSize: World['trainingBatchSize'] = LIMITS.batch,
): World {
  const errors = definitionErrors(definitions)
  errors.push(...pathogenDefinitionErrors(pathogenDefinition))
  if (!isTrainingBatchSize(trainingBatchSize)) errors.push('训练批次选项无效')
  if (errors.length) throw new Error(errors.join('，'))
  const world: World = {
    definitions: structuredClone(definitions), pathogenDefinition: structuredClone(pathogenDefinition), difficulty, trainingBatchSize,
    models: models ?? Object.fromEntries([...definitions, pathogenDefinition].map(d => [d.id, createNetwork(d, random)])),
    cells: [], safeZone: { x: 500, y: 360, radius: 205 }, time: 0, round: 1,
    roundTime: 0, nextId: 1, samples: [], training: false,
    stats: { born: 0, infected: 0, killed: 0, deaths: 0, reward: 0 }, events: [],
  }
  startRound(world, random)
  return world
}

function spawnPathogen(world: World, random: () => number, near?: Cell): void {
  if (world.cells.filter(cell => cell.life > 0).length >= LIMITS.population) return
  if (near) {
    const angle = random() * Math.PI * 2
    world.cells.push(makeCell(world, world.pathogenDefinition, near.x + Math.cos(angle) * 26, near.y + Math.sin(angle) * 26))
    return
  }
  for (let attempt = 0; attempt < 40; attempt++) {
    const point = { x: 12 + random() * (LIMITS.width - 24), y: 12 + random() * (LIMITS.height - 24) }
    if (distance(point, world.safeZone) > world.safeZone.radius + 15 && world.cells.every(c => distance(point, c) > 28)) {
      world.cells.push(makeCell(world, world.pathogenDefinition, point.x, point.y))
      return
    }
  }
  // 伪随机测试或空间饱和时使用有限次尝试，不阻塞模拟线程。
  const angle = (world.nextId * 2.4) % (Math.PI * 2)
  world.cells.push(makeCell(world, world.pathogenDefinition,
    world.safeZone.x + Math.cos(angle) * 310, world.safeZone.y + Math.sin(angle) * 310))
}

function startRound(world: World, random: () => number): void {
  world.cells = []
  world.roundTime = 0
  world.safeZone = { x: 360 + random() * 280, y: 280 + random() * 160, radius: 205 }
  for (const d of world.definitions) {
    for (let i = 0; i < LIMITS.initialCells; i++) {
      const angle = random() * Math.PI * 2
      const radius = Math.sqrt(random()) * (world.safeZone.radius - 25)
      world.cells.push(makeCell(world, d, world.safeZone.x + Math.cos(angle) * radius, world.safeZone.y + Math.sin(angle) * radius))
    }
  }
  for (let i = 0; i < LIMITS.initialPathogens; i++) spawnPathogen(world, random)
  addEvent(world, `第 ${world.round} 轮开始 · 无菌区已建立`)
}

function decide(world: World, cell: Cell, d: CellDefinition, random: () => number): void {
  collect(world, cell)
  cell.inputs = sense(world, cell, d)
  const activations = forward(world.models[d.id], cell.inputs)
  cell.outputs = activations[activations.length - 1]
  cell.actions = cell.outputs.map(p => random() < p ? 1 : 0)
  if (!world.training) cell.pending = { typeId: d.id, inputs: [...cell.inputs], actions: [...cell.actions], reward: 0.01 }
  const speed = cell.actions[2] ? d.speedMax : d.speedMin
  cell.vx = (cell.actions[0] * 2 - 1) * speed / Math.SQRT2
  cell.vy = (cell.actions[1] * 2 - 1) * speed / Math.SQRT2
  cell.decisionTime = LIMITS.decisionInterval
  performAbilities(world, cell, d, random)
}

function advanceCell(world: World, cell: Cell, random: () => number): void {
  const d = definitionOf(world, cell.typeId)
  cell.age += LIMITS.dt
  cell.cooldown = Math.max(0, cell.cooldown - LIMITS.dt)
  if (cell.typeId !== PATHOGEN.id) cell.life -= LIMITS.dt
  if (cell.infected) {
    const previous = Math.floor(cell.infectedTime / LIMITS.infectionInterval)
    cell.infectedTime += LIMITS.dt
    if (world.difficulty === 'hard' && Math.floor(cell.infectedTime / LIMITS.infectionInterval) > previous) spawnPathogen(world, random, cell)
  } else {
    if (cell.typeId !== PATHOGEN.id) cell.nutrient = clamp(cell.nutrient - d.nutrientRate * LIMITS.dt, 0, d.nutrientCapacity)
    if (cell.nutrient > 0 && cell.life > 0) {
      cell.decisionTime -= LIMITS.dt
      if (cell.decisionTime <= 0) decide(world, cell, d, random)
      cell.x = clamp(cell.x + cell.vx * LIMITS.dt, d.radius, LIMITS.width - d.radius)
      cell.y = clamp(cell.y + cell.vy * LIMITS.dt, d.radius, LIMITS.height - d.radius)
      reward(world, cell, 0.001)
    }
  }
  if (cell.life <= 0 || cell.nutrient <= 0) kill(world, cell, cell.nutrient <= 0 ? 'starved' : 'old')
}

export function stepWorld(world: World, random = Math.random): void {
  const previous = Math.floor(world.roundTime / LIMITS.pathogenInterval)
  world.time += LIMITS.dt
  world.roundTime += LIMITS.dt
  contact(world)
  for (const cell of [...world.cells]) if (cell.life > 0) advanceCell(world, cell, random)
  contact(world)
  world.cells = world.cells.filter(cell => cell.life > 0)
  if (world.difficulty !== 'easy' && Math.floor(world.roundTime / LIMITS.pathogenInterval) > previous) spawnPathogen(world, random)
  if (!world.cells.some(cell => cell.typeId !== PATHOGEN.id)) {
    world.round++
    startRound(world, random)
  }
}
