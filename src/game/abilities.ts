import { LIMITS, PATHOGEN } from './definitions'
import { clamp, definitionOf, distance, kill, makeCell, rememberDifferentiation, reward, rewardAction, rewardNearby } from './mechanics'
import { INFECTED, type Cell, type CellDefinition, type World } from './types'

function produce(world: World, cell: Cell, definition: CellDefinition, actionIndex: number): void {
  const amount = Math.min(definition.productionRate, definition.nutrientCapacity - cell.nutrient)
  cell.nutrient += amount
  rewardAction(world, cell, actionIndex, amount > 0 ? Math.min(1, amount * 0.08) : -0.1)
}

function transfer(world: World, cell: Cell, definition: CellDefinition, actionIndex: number): void {
  const target = world.cells.filter(other => other !== cell && other.typeId !== PATHOGEN.id && !other.infected && other.life > 0)
    .filter(other => distance(cell, other) < definition.vision * 0.55)
    .sort((a, b) => a.nutrient / definitionOf(world, a).nutrientCapacity - b.nutrient / definitionOf(world, b).nutrientCapacity)[0]
  if (!target || cell.nutrient < definition.nutrientCapacity * 0.4) return rewardAction(world, cell, actionIndex, -0.15)
  const targetDefinition = definitionOf(world, target)
  const amount = Math.max(0, Math.min(definition.transferRate, cell.nutrient - definition.nutrientCapacity * 0.35, targetDefinition.nutrientCapacity - target.nutrient))
  if (!amount) return rewardAction(world, cell, actionIndex, -0.15)
  cell.nutrient -= amount
  target.nutrient += amount
  rewardAction(world, cell, actionIndex, Math.min(2, amount * 0.04))
  reward(world, target, 0.1)
}

function split(world: World, cell: Cell, definition: CellDefinition, random: () => number, actionIndex: number): void {
  if (cell.cooldown > 0 || world.cells.length >= LIMITS.population || cell.nutrient < definition.splitCost + 20) {
    return rewardAction(world, cell, actionIndex, -0.15)
  }
  const angle = random() * Math.PI * 2
  const child = makeCell(world, definition, cell.x + Math.cos(angle) * definition.radius * 2.2,
    cell.y + Math.sin(angle) * definition.radius * 2.2, random)
  const remaining = (cell.nutrient - definition.splitCost) / 2
  cell.nutrient = remaining
  child.nutrient = remaining
  cell.cooldown = definition.cooldown
  world.cells.push(child)
  world.stats.born++
  rewardAction(world, cell, actionIndex, 1.2)
}

function differentiate(world: World, cell: Cell, targetId: string, actionIndex: number): void {
  if (cell.cooldown > 0 || cell.nutrient < 15) return rewardAction(world, cell, actionIndex, -0.15)
  const target = definitionOf(world, targetId)
  rewardAction(world, cell, actionIndex, 0.7)
  rememberDifferentiation(cell)
  cell.typeId = targetId
  cell.nutrient = clamp(cell.nutrient - 5, 0, target.nutrientCapacity)
  cell.life = Math.min(cell.life, target.lifespan)
  cell.cooldown = target.cooldown
  cell.decisionTime = 0
  cell.inputs = []
  cell.outputs = []
  cell.actions = []
}

function clearTarget(world: World, cell: Cell, definition: CellDefinition, actionIndex: number): void {
  const target = world.cells.filter(other => other !== cell && other.life > 0
    && distance(cell, other) <= definition.radius * 2 + 20)
    .sort((a, b) => distance(cell, a) - distance(cell, b))[0]
  if (!target) return rewardAction(world, cell, actionIndex, -0.15)
  const isThreat = target.typeId === PATHOGEN.id || target.infected
  kill(world, target, 'killed')
  world.stats.killed++
  if (isThreat) {
    rewardAction(world, cell, actionIndex, 3)
    rewardNearby(world, target, 0.5, ally => ally.typeId !== PATHOGEN.id && !ally.infected
      && definitionOf(world, ally).immunity === 'resistant')
  } else {
    rewardAction(world, cell, actionIndex, -2)
  }
}

function releasePathogen(world: World, cell: Cell, random: () => number, spawn: (source: Cell, random: () => number) => boolean | null): void {
  if (!cell.actions[3] || cell.cooldown > 0) return
  const result = spawn(cell, random)
  if (result === null) return
  rewardAction(world, cell, 3, result ? 2 : -0.2)
  if (result) cell.cooldown = LIMITS.infectionInterval
}

export function performAbilities(
  world: World,
  cell: Cell,
  definition: CellDefinition,
  random: () => number,
  spawnInfection: (source: Cell, random: () => number) => boolean | null,
): void {
  if (definition.id === INFECTED) return releasePathogen(world, cell, random, spawnInfection)
  let index = 3
  if (definition.canProduce) { if (cell.actions[index]) produce(world, cell, definition, index); index++ }
  if (definition.canTransfer) { if (cell.actions[index]) transfer(world, cell, definition, index); index++ }
  if (definition.canSplit) { if (cell.actions[index]) split(world, cell, definition, random, index); index++ }
  if (definition.canDifferentiate) {
    const selectedOffsets = definition.differentiationTargets
      .map((_, offset) => cell.actions[index + offset] ? offset : -1).filter(offset => offset >= 0)
    const selectedOffset = selectedOffsets.reduce((best, offset) =>
      cell.outputs[index + offset] > cell.outputs[index + best] ? offset : best, selectedOffsets[0] ?? -1)
    index += definition.differentiationTargets.length
    if (selectedOffset >= 0) {
      selectedOffsets.filter(offset => offset !== selectedOffset)
        .forEach(offset => rewardAction(world, cell, index - definition.differentiationTargets.length + offset, -0.15))
      if (definition.immunity === 'killer' && cell.actions[index]) rewardAction(world, cell, index, -0.15)
      differentiate(world, cell, definition.differentiationTargets[selectedOffset], index - definition.differentiationTargets.length + selectedOffset)
      return
    }
  }
  if (definition.immunity === 'killer' && cell.actions[index]) clearTarget(world, cell, definition, index)
}
