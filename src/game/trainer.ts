import { addEvent } from './mechanics'
import { count } from './diagnostics'
import { modelMatches, networkSchema } from './archive'
import type { Network, World } from './types'

export type TrainingWorker = Pick<Worker, 'postMessage' | 'terminate' | 'onmessage' | 'onerror'>

function selectBatch(world: World) {
  const lead = Math.max(...Object.values(world.models).map(model => model.generation))
  const groups = Object.entries(world.models).map(([role, model]) => {
    // 落后的角色用较小的真实批次更新，同一份反馈只提交一次。
    const minimum = lead - model.generation >= 3 ? 4 : 16
    const samples = world.samples.filter(sample => sample.typeId === role)
    return samples.length >= minimum ? samples : []
  }).filter(group => group.length).sort((a, b) => a.length - b.length)

  // 先取数量有限的角色，再将未用配额平分给剩余角色。
  let remaining: number = world.trainingBatchSize
  return groups.flatMap((group, index) => {
    const selected = group.slice(0, Math.ceil(remaining / (groups.length - index)))
    remaining -= selected.length
    return selected
  })
}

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
    if (world.samples.length < world.trainingBatchSize) return
    const selected = selectBatch(world)
    if (!selected.length) return
    const selectedSet = new Set(selected)
    world.samples = world.samples.filter(sample => !selectedSet.has(sample))
    world.trainingSamples = selected
    this.expectedGenerations = new Set(selected.map(sample => sample.typeId))
    world.training = true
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
    world.antibodies.forEach(antibody => { antibody.sourceSample = null })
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
    for (const sample of world.trainingSamples) count(world, sample.typeId, 'trained')
    world.models = candidate
    this.expectedGenerations = undefined
    world.training = false
    world.trainingSamples = []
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
