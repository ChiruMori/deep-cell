import { strategyId } from './definitions'
import type { World } from './types'

export function count(world: World, role: string, key: string, amount = 1): void {
  const counters = world.metrics.roles[role] ??= {}
  counters[key] = (counters[key] ?? 0) + amount
}

export function snapshot(world: World) {
  const roles = Object.fromEntries(Object.entries(world.models).map(([role, model]) => {
    const last = model.history[model.history.length - 1]
    const alive = world.cells.filter(c => c.life > 0 && strategyId(c) === role)
    return [role, {
      alive: alive.length, gen: model.generation, queue: world.samples.filter(s => s.typeId === role).length,
      before: last?.before, loss: last?.loss, active: last?.active, samples: last?.samples,
      ...world.metrics.roles[role],
    }]
  }))
  return {
    difficulty: world.difficulty, batch: world.trainingBatchSize, round: world.round,
    time: world.time, seconds: world.time - world.metrics.since, roles,
  }
}

// 用模拟时间限频，摘要一次序列化，避免 DevTools 展开对象时读到后续变化。
export function reportWindow(world: World, log: (message: string) => void = console.info,
  event: 'tick' | 'pause' | 'change' = 'tick'): void {
  const interval = event === 'tick' ? (world.metrics.since === 0 ? 30 : 120) : 10
  if (world.time - world.metrics.since + 1e-6 >= interval) {
    const json = JSON.stringify(snapshot(world), (key, value) => {
      if (typeof value !== 'number') return value
      if (key === 'loss' || key === 'before') return Number(value.toPrecision(4))
      return Math.round(value * 100) / 100
    })
    log('[deep-cell] ' + json)
  } else if (event !== 'change') return
  // 切换训练频率时分开统计，尤其不能把带引导的行为混入仅观察窗口。
  world.metrics = { since: world.time, roles: {} }
}
