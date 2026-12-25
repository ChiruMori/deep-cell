import { LIMITS, strategyId } from './definitions'
import { count } from './diagnostics'
import { definitionOf, displacement, distance, isEnemy } from './mechanics'
import type { Cell, CellDefinition, World } from './types'

// 货舱与运输者的生存储备分开。允许小容量自定义细胞按比例保留储备。
export function availableStock(world: World, producer: Cell): number {
  const reserve = Math.min(24, definitionOf(world, producer).nutrientCapacity * 0.25)
  return Math.max(0, producer.nutrient - reserve)
}

export function needsRefuel(cell: Cell, capacity: number): boolean {
  return cell.nutrient <= capacity * 0.38
}

export function splitBudget(d: CellDefinition) {
  const seconds = d.canKill || d.canAntibody ? 25 : 20
  const reserve = Math.max(Math.min(20, d.nutrientCapacity * 0.2), d.nutrientRate * seconds)
  return d.splitCost + 2 * reserve
}

// 生产者减员时给下一次分裂留出积累时间。危急直供仍可动用这部分库存。
function needsSplitReserve(world: World, source: Cell, d: CellDefinition) {
  return d.canSplit && !source.cooldown && splitBudget(d) <= d.nutrientCapacity
    && world.cells.length < LIMITS.population
    && world.cells.filter(c => c.typeId === d.id && c.life > 0 && !c.infected).length < LIMITS.initialCells
}

type Request = { cell: Cell; loading: boolean; amount: number; priority: number }

export function supplyRequest(world: World, source: Cell, fromStock: boolean, navigating = false): Request | undefined {
  const dSource = definitionOf(world, source)
  const vision = dSource.vision
  const stock = fromStock ? availableStock(world, source) : source.cargo
  if (stock < 1) return
  const ordinary = fromStock && needsSplitReserve(world, source, dSource)
    ? Math.max(0, source.nutrient - splitBudget(dSource)) : stock
  let best: Request | undefined
  for (const cell of world.cells) {
    if (cell === source || cell.life <= 0 || isEnemy(cell)) continue
    const d = definitionOf(world, cell)
    // 空车也可能已经缺养。先给生存储备补一批，下一次才向货舱装货。
    const refuel = d.canCarry && !d.canProduce && needsRefuel(cell, d.nutrientCapacity)
    const loading = fromStock && d.canCarry && !refuel && cell.cargo < 1
    const range = fromStock ? (loading ? LIMITS.loadingRange : LIMITS.directRange) : LIMITS.deliveryRange
    const length = distance(cell, source)
    if (length > vision || (!navigating && length > range)) continue
    const ratio = cell.nutrient / d.nutrientCapacity
    // 库存不足一批时只为危急个体破例，留出积攒下一车养料的时间。
    const batch = Math.min(20, dSource.nutrientCapacity * 0.5)
    const urgent = !loading && ratio <= 0.2
    const available = urgent ? stock : ordinary
    if (fromStock && !urgent && available < batch) continue
    if (!loading && (d.canProduce || (d.canCarry ? !refuel : ratio > 0.75))) continue
    const gap = loading ? LIMITS.cargoCapacity - cell.cargo : d.nutrientCapacity - cell.nutrient
    // 先救急，再让空车取货。避免刚合成少量养料就让运输者往返一趟。
    const priority = (loading ? 0.75 : 1 - ratio + (d.canKill || d.canAntibody ? 0.1 : 0)) - length / vision * 0.15
    if (!best || priority > best.priority) {
      best = { cell, loading, amount: Math.min(available, gap, LIMITS.cargoCapacity), priority }
    }
  }
  return best
}

export function transfer(world: World, source: Cell, request: Request, fromStock: boolean): number {
  const { cell, loading } = request
  // 自定义角色可同时直供和配送，两次动作之间接收者的实际缺口可能缩小。
  const gap = loading ? LIMITS.cargoCapacity - cell.cargo : definitionOf(world, cell).nutrientCapacity - cell.nutrient
  const amount = Math.min(request.amount, gap)
  if (amount <= 0) return 0
  if (fromStock) source.nutrient -= amount
  else source.cargo -= amount
  if (loading) cell.cargo += amount
  else cell.nutrient += amount
  const delta = displacement(source, cell)
  world.effects.push({ kind: 'supply', time: world.time, x: source.x, y: source.y, dx: delta.x, dy: delta.y })
  count(world, strategyId(source), fromStock ? 'supplies' : 'deliveries')
  count(world, strategyId(source), loading ? 'loaded' : fromStock ? 'direct' : 'delivered', amount)
  if (!loading) count(world, strategyId(cell), 'received', amount)
  return (loading ? 0.45 : 1.5) * amount / LIMITS.cargoCapacity
}
