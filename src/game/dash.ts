import { LIMITS, strategyId } from './definitions'
import { count } from './diagnostics'
import { distance, rewardAction, wrapCoordinate } from './mechanics'
import type { Cell, CellDefinition, World } from './types'

// 各角色共用末位输出。能力结算后再检查资源，冲刺不能透支或借用货物。
export function startDash(world: World, cell: Cell, d: CellDefinition, focus: Cell | undefined, fleeing: boolean) {
  if (cell.life <= 0) return
  const index = cell.actions.length - 1
  const used = Boolean(cell.actions[index])
  const speed = Math.hypot(cell.vx, cell.vy)
  if (!focus || focus.life <= 0 || cell.dashCooldown > 0 || cell.nutrient <= LIMITS.dashCost || !speed) {
    if (used) rewardAction(world, cell, index, -0.08)
    return
  }

  count(world, d.id, 'dashReady')
  // 保留本次决策的额外位移。即便选择匀速，也能事后评估是否错过了机会。
  const extra = (LIMITS.dashMultiplier - 1) * LIMITS.decisionInterval
  cell.dashTrial = {
    targetId: focus.id, targetRole: strategyId(focus), fleeing, used,
    dx: cell.vx * extra, dy: cell.vy * extra,
    cost: 0.25 + Math.max(0, 0.4 - cell.nutrient / d.nutrientCapacity) * 1.5,
  }
  if (!used) return
  cell.vx *= LIMITS.dashMultiplier
  cell.vy *= LIMITS.dashMultiplier
  cell.nutrient -= LIMITS.dashCost
  cell.dashCooldown = LIMITS.dashCooldown
  count(world, d.id, 'dashes')
}

export function settleDash(world: World, cell: Cell) {
  const trial = cell.dashTrial
  cell.dashTrial = undefined
  if (!trial) return
  const target = world.cells.find(c => c.id === trial.targetId)
  if (!target || target.life <= 0 || strategyId(target) !== trial.targetRole) return

  // 固定目标此刻的位置和本步碰撞偏移，估算同方向下另一种速度的终点。
  // 进入近身范围后继续贴近不再加分，脱险后也无需继续消耗储备。
  const sign = trial.used ? 1 : -1
  const alternative = {
    x: wrapCoordinate(cell.x - sign * trial.dx, LIMITS.width),
    y: wrapCoordinate(cell.y - sign * trial.dy, LIMITS.height),
  }
  const utility = (length: number) => trial.fleeing ? Math.min(80, length) : -Math.max(36, length)
  const gain = utility(distance(cell, target)) - utility(distance(alternative, target))
  const feedback = gain / Math.hypot(trial.dx, trial.dy) - sign * trial.cost
  rewardAction(world, cell, cell.actions.length - 1, feedback)
  if (trial.used && feedback > 0) count(world, strategyId(cell), 'effectiveDashes')
}
