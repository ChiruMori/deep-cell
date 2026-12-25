import { addEvent } from './mechanics'
import { modelMatches, networkSchema } from './archive'
import { strategyId } from './definitions'
import type { Network, World } from './types'

export type TrainingWorker = Pick<Worker, 'postMessage' | 'terminate' | 'onmessage' | 'onerror'>

// 协调器拥有一次批次的生命周期。取消或重开后，过期结果不会更新另一个世界。
export class Trainer {
  private worker: TrainingWorker | null = null
  private timeout: ReturnType<typeof setTimeout> | undefined
  private retryAt = 0
  private disposed = false
  private rollback: (() => void) | undefined
  private expectedGenerations: Set<string> | undefined

  constructor(private createWorker: () => TrainingWorker, private notify: () => void) {}

  maybeTrain(world: World): void {
    if (this.disposed || world.trainingBatchSize === 0 || world.training || world.time < this.retryAt) return
    const roles = new Set(world.cells.filter(cell => cell.life > 0).map(strategyId))
    world.samples.forEach(sample => { if (world.models[sample.typeId]) roles.add(sample.typeId) })
    if (!roles.size) return
    const quota = Math.max(16, Math.ceil(world.trainingBatchSize / roles.size))
    const availableByRole = new Map([...roles].map(role => [role, world.samples.filter(sample => sample.typeId === role)]))
    if ([...availableByRole.values()].some(available => available.length < quota)) return
    const selected = [...roles].flatMap(role => {
      return availableByRole.get(role)!.slice(0, quota)
    })
    const selectedSet = new Set(selected)
    world.samples = world.samples.filter(sample => !selectedSet.has(sample))
    world.trainingSamples = selected
    this.expectedGenerations = new Set(selected.map(sample => sample.typeId))
    world.training = true
    world.cells.forEach(cell => { cell.pending = null })
    this.rollback = () => {
      world.training = false
      world.samples = [...selected, ...world.samples]
      world.trainingSamples = []
    }
    try {
      this.worker = this.createWorker()
      this.worker.onmessage = event => this.complete(world, event.data)
      this.worker.onerror = event => this.fail(world, event instanceof ErrorEvent ? event.message : '训练 Worker 运行异常')
      this.timeout = setTimeout(() => this.fail(world), 30_000)
      this.worker.postMessage({ models: world.models, samples: selected })
      this.notify()
    } catch (error) {
      this.fail(world, error instanceof Error ? error.message : '无法启动训练 Worker')
    }
  }

  cancel(world: World): void {
    if (world.training) {
      this.rollback?.()
      this.rollback = undefined
      this.expectedGenerations = undefined
      this.release()
      addEvent(world, '训练已关闭，当前批次已取消并保留旧模型')
    }
    world.cells.forEach(cell => { cell.pending = null; cell.deferredReward = 0 })
    this.notify()
  }

  private complete(world: World, data: { models?: Record<string, Network>; error?: string }): void {
    if (this.disposed || !this.worker) return
    if (data.error) return this.fail(world, data.error)
    const candidate = data.models
    const valid = candidate && Object.keys(candidate).length === Object.keys(world.models).length
      && Object.entries(world.models).every(([id, model]) => {
        const next = candidate[id]
        const increment = this.expectedGenerations?.has(id) ? 1 : 0
        return next && networkSchema.safeParse(next).success && modelMatches(next, model.shape) && next.generation === model.generation + increment
      })
    if (!valid) return this.fail(world, 'Worker 返回的模型未通过校验')
    const trainedRoleCount = this.expectedGenerations?.size ?? 0
    world.models = candidate
    this.expectedGenerations = undefined
    world.training = false
    world.trainingSamples = []
    world.cells.forEach(cell => { cell.pending = null })
    this.rollback = undefined
    this.release()
    addEvent(world, `本批 ${trainedRoleCount} 类策略模型已更新`)
    this.notify()
  }

  private fail(world: World, reason = '未知原因'): void {
    this.rollback?.()
    this.rollback = undefined
    world.trainingSamples = []
    this.expectedGenerations = undefined
    this.retryAt = world.time + 15
    this.release()
    addEvent(world, `训练失败（${reason}），保留旧模型，稍后自动重试`)
    this.notify()
  }

  private release(): void {
    clearTimeout(this.timeout)
    this.worker?.terminate()
    this.worker = null
  }

  dispose(): void {
    this.disposed = true
    this.rollback?.()
    this.rollback = undefined
    this.release()
  }
}
