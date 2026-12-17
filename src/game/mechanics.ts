import { LIMITS, PATHOGEN } from './definitions'
import type { Cell, CellDefinition, World } from './types'

export const distance = (a: { x: number; y: number }, b: { x: number; y: number }) => Math.hypot(a.x - b.x, a.y - b.y)
export const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value))
export const definitionOf = (world: World, id: string) => id === PATHOGEN.id ? world.pathogenDefinition : world.definitions.find(d => d.id === id)!

export function addEvent(world: World, text: string): void {
  world.events.unshift({ time: world.time, text })
  world.events = world.events.slice(0, 12)
}

export function reward(world: World, cell: Cell, amount: number): void {
  world.stats.reward += amount
  if (cell.pending && !world.training) cell.pending.reward += amount
}

export function collect(world: World, cell: Cell): void {
  if (cell.pending && !world.training && world.samples.length < world.trainingBatchSize) world.samples.push(cell.pending)
  cell.pending = null
}

export function makeCell(world: World, definition: CellDefinition, x: number, y: number): Cell {
  return {
    id: world.nextId++, typeId: definition.id, x: clamp(x, definition.radius, LIMITS.width - definition.radius),
    y: clamp(y, definition.radius, LIMITS.height - definition.radius), vx: 0, vy: 0,
    life: definition.lifespan, nutrient: definition.nutrientInitial, age: 0,
    infected: false, infectedTime: 0, cooldown: definition.cooldown,
    decisionTime: 0, inputs: [], outputs: [], actions: [], pending: null,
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

export function kill(world: World, cell: Cell, reason: 'starved' | 'old' | 'killed'): void {
  if (cell.life <= 0 && reason === 'killed') return
  if (reason === 'starved') reward(world, cell, -3)
  if (reason === 'killed') reward(world, cell, -2)
  collect(world, cell)
  cell.life = 0
  world.stats.deaths++
}

export function contact(world: World): void {
  const pathogens = world.cells.filter(c => c.typeId === PATHOGEN.id && c.life > 0)
  for (const host of world.cells) {
    if (host.typeId === PATHOGEN.id || host.infected || host.life <= 0) continue
    const d = definitionOf(world, host.typeId)
    for (const pathogen of pathogens) {
      const pathogenDefinition = world.pathogenDefinition
      if (pathogen.life <= 0 || distance(host, pathogen) > d.radius + pathogenDefinition.radius) continue
      if (d.immunity === 'killer') {
        kill(world, pathogen, 'killed')
        reward(world, host, 2)
        world.stats.killed++
      } else if (d.immunity === 'susceptible') {
        reward(world, host, -3)
        reward(world, pathogen, 3)
        collect(world, host)
        collect(world, pathogen)
        pathogen.life = 0
        host.infected = true
        host.vx = 0
        host.vy = 0
        host.outputs = []
        host.actions = []
        world.stats.infected++
        addEvent(world, `${d.name} 被感染`)
        break
      } else {
        const angle = Math.atan2(pathogen.y - host.y, pathogen.x - host.x)
        pathogen.x = clamp(host.x + Math.cos(angle) * (d.radius + pathogenDefinition.radius + 1), 8, LIMITS.width - 8)
        pathogen.y = clamp(host.y + Math.sin(angle) * (d.radius + pathogenDefinition.radius + 1), 8, LIMITS.height - 8)
        pathogen.vx *= -1
        pathogen.vy *= -1
      }
    }
  }
}
