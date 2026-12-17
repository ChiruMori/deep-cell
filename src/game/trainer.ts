import { LIMITS } from './definitions'
import { addEvent } from './mechanics'
import { modelMatches, networkSchema } from './archive'
import type { Network, World } from './types'

export type TrainingWorker = Pick<Worker, 'postMessage' | 'terminate' | 'onmessage' | 'onerror'>

// 协调器拥有一次批次的生命周期。取消或重开后，过期结果不会更新另一个世界。
export class Trainer {
  private worker: TrainingWorker | null = null
  private timeout: ReturnType<typeof setTimeout> | undefined
  private retryAt = 0
  private disposed = false
  private rollback: (() => void) | undefined

  constructor(private createWorker: () => TrainingWorker, private notify: () => void) {}

  maybeTrain(world: World): void {
    if (this.disposed || world.training || world.samples.length < LIMITS.batch || world.time < this.retryAt) return
    const samples = world.samples
    world.samples = []
    world.training = true
    world.cells.forEach(cell => { cell.pending = null })
    this.rollback = () => { world.training = false; world.samples = samples }
    try {
      this.worker = this.createWorker()
      this.worker.onmessage = event => this.complete(world, event.data)
      this.worker.onerror = () => this.fail(world)
      this.timeout = setTimeout(() => this.fail(world), 30_000)
      this.worker.postMessage({ models: world.models, samples })
      this.notify()
    } catch {
      this.fail(world)
    }
  }

  private complete(world: World, data: { models?: Record<string, Network>; error?: string }): void {
    if (this.disposed || !this.worker) return
    const candidate = data.models
    const valid = candidate && Object.keys(candidate).length === Object.keys(world.models).length
      && Object.entries(world.models).every(([id, model]) => {
        const next = candidate[id]
        return next && networkSchema.safeParse(next).success && modelMatches(next, model.shape) && next.generation === model.generation + 1
      })
    if (!valid) return this.fail(world)
    world.models = candidate
    world.training = false
    world.cells.forEach(cell => { cell.pending = null })
    this.rollback = undefined
    this.release()
    addEvent(world, `全体模型切换至第 ${Object.values(candidate)[0].generation} 代`)
    this.notify()
  }

  private fail(world: World): void {
    this.rollback?.()
    this.rollback = undefined
    this.retryAt = world.time + 15
    this.release()
    addEvent(world, '训练失败，保留旧模型，稍后自动重试')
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
