import { LIMITS, PATHOGEN } from './definitions'
import { clamp, collect, definitionOf, distance, kill, makeCell, reward } from './mechanics'
import type { Cell, CellDefinition, World } from './types'

function produce(world: World, cell: Cell, d: CellDefinition): void {
  const amount = Math.min(d.productionRate, d.nutrientCapacity - cell.nutrient)
  cell.nutrient += amount
  reward(world, cell, amount > 0 ? 0.2 : -0.05)
}

function transfer(world: World, cell: Cell, d: CellDefinition): void {
  const target = world.cells.filter(other => other !== cell && other.typeId !== PATHOGEN.id && !other.infected && other.life > 0)
    .filter(other => distance(cell, other) < d.vision * 0.55)
    .sort((a, b) => a.nutrient / definitionOf(world, a.typeId).nutrientCapacity - b.nutrient / definitionOf(world, b.typeId).nutrientCapacity)[0]
  if (!target || cell.nutrient < d.nutrientCapacity * 0.4) return reward(world, cell, -0.08)
  const targetDefinition = definitionOf(world, target.typeId)
  const amount = Math.max(0, Math.min(d.transferRate, cell.nutrient - d.nutrientCapacity * 0.35, targetDefinition.nutrientCapacity - target.nutrient))
  cell.nutrient -= amount
  target.nutrient += amount
  reward(world, cell, amount > 0 ? 0.5 : -0.08)
}

function split(world: World, cell: Cell, d: CellDefinition, random: () => number): void {
  if (cell.cooldown > 0 || world.cells.length >= LIMITS.population || cell.nutrient < d.splitCost + 20) {
    return reward(world, cell, -0.08)
  }
  const angle = random() * Math.PI * 2
  const child = makeCell(world, d, cell.x + Math.cos(angle) * d.radius * 2.2, cell.y + Math.sin(angle) * d.radius * 2.2)
  const remaining = (cell.nutrient - d.splitCost) / 2
  cell.nutrient = remaining
  child.nutrient = remaining
  cell.cooldown = d.cooldown
  world.cells.push(child)
  world.stats.born++
  reward(world, cell, 1.2)
}

function differentiate(world: World, cell: Cell, targetId: string): void {
  if (cell.cooldown > 0 || cell.nutrient < 15) return reward(world, cell, -0.08)
  const target = definitionOf(world, targetId)
  reward(world, cell, 0.7)
  collect(world, cell)
  cell.typeId = targetId
  cell.nutrient = clamp(cell.nutrient - 5, 0, target.nutrientCapacity)
  cell.life = Math.min(cell.life, target.lifespan)
  cell.cooldown = target.cooldown
  cell.decisionTime = 0
  cell.inputs = []
  cell.outputs = []
  cell.actions = []
}

function clearThreat(world: World, cell: Cell, d: CellDefinition): void {
  const target = world.cells.find(other => other !== cell && other.life > 0 && (other.typeId === PATHOGEN.id || other.infected)
    && distance(cell, other) <= d.radius * 2 + 20)
  if (!target) return reward(world, cell, -0.05)
  kill(world, target, 'killed')
  world.stats.killed++
  reward(world, cell, 2)
}

export function performAbilities(world: World, cell: Cell, d: CellDefinition, random: () => number): void {
  let index = 3
  if (d.canProduce && cell.actions[index++]) produce(world, cell, d)
  if (d.canTransfer && cell.actions[index++]) transfer(world, cell, d)
  if (d.canSplit && cell.actions[index++]) split(world, cell, d, random)
  if (d.canDifferentiate) {
    const selected = d.differentiationTargets.find((_, offset) => cell.actions[index + offset])
    index += d.differentiationTargets.length
    if (selected) {
      differentiate(world, cell, selected)
      return
    }
  }
  if (d.immunity === 'killer' && cell.actions[index]) clearThreat(world, cell, d)
}
