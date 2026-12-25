import { DIFFICULTIES, LIMITS, PATHOGEN } from './definitions'
import { definitionOf, displacement, distance, isEnemy } from './mechanics'
import { availableStock, needsRefuel, splitBudget, supplyRequest } from './supply'
import type { Cell, CellDefinition, World } from './types'

type Direction = { x: number; y: number }
type Opportunity =
  | { kind: 'supply' | 'deliver'; target: ReturnType<typeof supplyRequest> }
  | { kind: 'split'; target: boolean }
  | { kind: 'kill' | 'antibody' | 'infect' | 'spawn'; target: Cell | undefined }

function nearest(world: World, cell: Cell, range: number, accepts: (candidate: Cell) => boolean) {
  let best: Cell | undefined
  for (const other of world.cells) {
    if (other === cell || other.life <= 0 || !accepts(other)) continue
    const length = distance(cell, other)
    if (length <= range) { range = length; best = other }
  }
  return best
}

function toward(cell: Cell, target: Cell): Direction {
  const delta = displacement(cell, target)
  const length = Math.hypot(delta.x, delta.y) || 1
  return { x: delta.x / length, y: delta.y / length }
}

function prey(world: World, cell: Cell, range: number) {
  return nearest(world, cell, range, c => !isEnemy(c) && definitionOf(world, c).immunity === 'susceptible')
}

function supplyPoint(world: World, cell: Cell, d: CellDefinition) {
  return nearest(world, cell, d.vision, other => {
    if (isEnemy(other)) return false
    const ally = definitionOf(world, other)
    if (ally.canProduce && availableStock(world, other) >= 1) return true
    return (!d.canCarry || needsRefuel(cell, d.nutrientCapacity)) && ally.canCarry && other.cargo >= 1
  })
}

function objective(world: World, cell: Cell, d: CellDefinition): Cell | undefined {
  const near = (accepts: (other: Cell) => boolean) => nearest(world, cell, d.vision, accepts)
  if (isEnemy(cell)) return prey(world, cell, d.vision)
  if (d.canKill || d.canAntibody) {
    const supply = supplyPoint(world, cell, d)
    if (supply && cell.nutrient < d.nutrientCapacity * 0.25) return supply
    const marked = d.canKill && near(c => isEnemy(c) && c.antibodyBound > 0)
    const threat = marked || near(c => isEnemy(c) && (d.canKill || c.antibodyBound <= 0))
    if (threat) return threat
    if (supply && (cell.nutrient <= d.nutrientCapacity * 0.75 || distance(cell, supply) > 80)) return supply
  }
  if (d.canCarry && !d.canProduce && needsRefuel(cell, d.nutrientCapacity)) {
    const source = supplyPoint(world, cell, d)
    if (source) return source
  }
  if (d.canCarry) return cell.cargo >= 1 ? supplyRequest(world, cell, false, true)?.cell : supplyPoint(world, cell, d)
  if (d.canProduce) return supplyRequest(world, cell, true, true)?.cell
  if (cell.nutrient <= d.nutrientCapacity * 0.75) return supplyPoint(world, cell, d)
}

function navigation(world: World, cell: Cell, d: CellDefinition) {
  const enemy = isEnemy(cell)
  const target = objective(world, cell, d)
  const danger = !enemy && (d.canKill || d.canAntibody) ? undefined
    : nearest(world, cell, Math.min(d.vision, enemy ? 60 : 80), other => {
      if (!enemy) return isEnemy(other) && other.antibodyBound <= 0
      const ally = definitionOf(world, other)
      return !isEnemy(other) && (ally.canKill || ally.canAntibody)
    })
  // 把任务和危险同时交给网络。优先避险只影响移动提示和反馈。
  const approach = target ? toward(cell, target) : { x: 0, y: 0 }
  const escape = danger ? toward(danger, cell) : { x: 0, y: 0 }
  const signals = [approach.x, approach.y, escape.x, escape.y,
    ...relativeMotion(cell, d, target), ...relativeMotion(cell, d, danger)]
  return { signals, direction: danger ? escape : approach, fleeing: Boolean(danger), focus: danger ?? target }
}

function relativeMotion(cell: Cell, d: CellDefinition, other?: Cell) {
  if (!other) return [0, 0]
  const axis = toward(cell, other)
  const radial = (other.vx - cell.vx) * axis.x + (other.vy - cell.vy) * axis.y
  return [distance(cell, other) / d.vision, Math.tanh(radial / Math.max(1, d.speedMax))]
}

export function movementActionRewards(guidance: Direction, actions: number[]): [number, number] {
  const axis = (value: number, action: number) => Math.abs(value) < 0.2 ? 0 : value * (action ? 1 : -1)
  return [axis(guidance.x, actions[0]), axis(guidance.y, actions[1])]
}

export function canSplit(world: World, cell: Cell, d: CellDefinition): boolean {
  // 母子均需保留一段时间的基础代谢与防御费用。限制同类扩张，防止生产者指数增长。
  if (cell.cooldown > 0 || cell.nutrient < splitBudget(d) || world.cells.length >= LIMITS.population) return false
  const capacity = LIMITS.initialCells * (d.canProduce ? 1.2 : 1.6)
  return world.cells.filter(c => !c.infected && c.life > 0 && c.typeId === cell.typeId).length < capacity
}

// 与 outputNames 相同的顺序。感知和结算共用本次可见、可达的目标，避免不同规则给出冲突标签。
export function opportunities(world: World, cell: Cell, d: CellDefinition): Opportunity[] {
  if (cell.infected) {
    const ready = DIFFICULTIES[world.difficulty].hostSpawn && !cell.cooldown && cell.nutrient > LIMITS.hostSpawnCost
      && world.cells.length < LIMITS.population
    return [{ kind: 'spawn', target: ready ? prey(world, cell, d.vision) : undefined }]
  }
  if (cell.typeId === PATHOGEN.id) {
    return [{ kind: 'infect', target: prey(world, cell, Math.min(d.vision, LIMITS.infectionRange)) }]
  }
  const result: Opportunity[] = []
  if (d.canProduce) result.push({ kind: 'supply', target: supplyRequest(world, cell, true) })
  if (d.canCarry) result.push({ kind: 'deliver', target: supplyRequest(world, cell, false) })
  if (d.canSplit) result.push({ kind: 'split', target: canSplit(world, cell, d) })
  if (d.canKill) {
    const marked = nearest(world, cell, Math.min(d.vision, LIMITS.markedRange), c => isEnemy(c) && c.antibodyBound > 0)
    const target = marked ?? nearest(world, cell, Math.min(d.vision, LIMITS.killRange), isEnemy)
    result.push({ kind: 'kill', target: cell.strikeCooldown <= 0 && cell.nutrient > d.killCost ? target : undefined })
  }
  if (d.canAntibody) {
    const ready = cell.abilityCooldown <= 0 && cell.nutrient > d.antibodyCost
    const target = ready ? nearest(world, cell, Math.min(d.vision, LIMITS.antibodyRange),
      c => isEnemy(c) && c.antibodyBound <= 0 && !world.antibodies.some(a => a.flight > 0 && a.targetId === c.id)) : undefined
    result.push({ kind: 'antibody', target })
  }
  return result
}

function sectors(world: World, cell: Cell, d: CellDefinition) {
  const bins = Array<number>(d.visionDirections).fill(0)
  const lengths = Array<number>(d.visionDirections).fill(Infinity)
  const heading = Math.atan2(cell.vy, cell.vx)
  for (const other of world.cells) {
    if (cell === other || other.life <= 0) continue
    const delta = displacement(cell, other)
    const length = Math.hypot(delta.x, delta.y)
    if (length > d.vision) continue
    const angle = (Math.atan2(delta.y, delta.x) - heading + Math.PI * 2) % (Math.PI * 2)
    const index = Math.floor(angle / (Math.PI * 2) * d.visionDirections) % d.visionDirections
    if (length >= lengths[index]) continue
    lengths[index] = length
    const code = other.infected ? -0.75 : other.typeId === PATHOGEN.id ? -1
      : 0.25 + world.definitions.findIndex(def => def.id === other.typeId) / Math.max(1, world.definitions.length - 1) * 0.5
    bins[index] = code * (1 - length / d.vision)
  }
  return bins
}

export function observe(world: World, cell: Cell, d = definitionOf(world, cell)) {
  const { signals, direction, fleeing, focus } = navigation(world, cell, d)
  const options = opportunities(world, cell, d)
  const inputs = [cell.life / d.lifespan, cell.nutrient / d.nutrientCapacity,
    cell.vx / Math.max(1, d.speedMax), cell.vy / Math.max(1, d.speedMax), cell.cargo / LIMITS.cargoCapacity,
    ...sectors(world, cell, d), ...signals, cell.dashCooldown / LIMITS.dashCooldown,
    ...options.map(option => option.target ? 1 : -1)]
  return { inputs, direction, fleeing, focus, options }
}
