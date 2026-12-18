import { describe, expect, it, vi } from 'vitest'
import { createDefinition, LIMITS, PATHOGEN } from '../src/game/definitions'
import { Trainer, type TrainingWorker } from '../src/game/trainer'
import { createWorld } from '../src/game/world'
import { stepWorld } from '../src/game/world'
import { reward } from '../src/game/mechanics'
import { INFECTED } from '../src/game/types'
import type { Network, Sample, World } from '../src/game/types'

function makeWorker() {
  const worker: TrainingWorker = {
    onmessage: null,
    onerror: null,
    postMessage: vi.fn(),
    terminate: vi.fn(),
  }
  return worker
}

function fillBatch(world: World): Sample[] {
  const sample = { typeId: 'cell', inputs: [0], actions: [1], reward: 1 }
  world.samples = Array.from({ length: LIMITS.batch }, () => sample)
  return world.samples
}

describe('后台训练协调', () => {
  it('达到批次后将样本交给 worker，训练期间忽略重复触发并在成功时整体切换代际', () => {
    const definition = createDefinition('cell')
    const world = createWorld([definition], 'easy')
    const oldModels = world.models
    const samples = fillBatch(world)
    const worker = makeWorker()
    const notify = vi.fn()
    const trainer = new Trainer(() => worker, notify)

    trainer.maybeTrain(world)
    trainer.maybeTrain(world)

    expect(world.training).toBe(true)
    expect(world.samples).toEqual([])
    expect(worker.postMessage).toHaveBeenCalledTimes(1)
    expect(worker.postMessage).toHaveBeenCalledWith({ models: oldModels, samples })

    const models = Object.fromEntries(Object.entries(oldModels).map(([id, model]) => [id, {
      ...model, generation: model.generation + 1,
    }])) as Record<string, Network>
    worker.onmessage?.({ data: { models } } as MessageEvent)

    expect(world.training).toBe(false)
    expect(world.models).toBe(models)
    expect(world.models[PATHOGEN.id].generation).toBe(1)
    expect(world.models[INFECTED].generation).toBe(1)
    expect(worker.terminate).toHaveBeenCalledOnce()
    expect(notify).toHaveBeenCalledTimes(2)
  })

  it('worker 失败时恢复整批样本并保留旧模型', () => {
    const world = createWorld([createDefinition('cell')], 'easy')
    const originalModels = world.models
    const samples = fillBatch(world)
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())

    trainer.maybeTrain(world)
    worker.onerror?.({} as ErrorEvent)

    expect(world.training).toBe(false)
    expect(world.samples).toBe(samples)
    expect(world.models).toBe(originalModels)
    expect(worker.terminate).toHaveBeenCalledOnce()
  })

  it('销毁时回滚样本并忽略迟到的训练结果', () => {
    const world = createWorld([createDefinition('cell')], 'easy')
    const originalModels = world.models
    const samples = fillBatch(world)
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())

    trainer.maybeTrain(world)
    trainer.dispose()
    worker.onmessage?.({ data: { models: {} } } as MessageEvent)

    expect(world.training).toBe(false)
    expect(world.samples).toBe(samples)
    expect(world.models).toBe(originalModels)
    expect(worker.terminate).toHaveBeenCalledOnce()
  })

  it('低频批次未满足前不启动训练，训练期间世界仍向前推进', () => {
    const world = createWorld([createDefinition('cell')], 'easy', undefined, Math.random, undefined, 1024)
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())
    world.samples = Array.from({ length: 512 }, () => ({ typeId: 'cell', inputs: [], actions: [], reward: 1 }))
    trainer.maybeTrain(world)
    expect(world.training).toBe(false)
    expect(worker.postMessage).not.toHaveBeenCalled()

    world.samples = Array.from({ length: 1024 }, () => ({ typeId: 'cell', inputs: [], actions: [], reward: 1 }))
    trainer.maybeTrain(world)
    const cell = world.cells[0]
    cell.vx = 10
    cell.vy = 0
    cell.decisionTime = 1
    const startX = cell.x
    const startTime = world.time
    stepWorld(world)
    expect(world.training).toBe(true)
    expect(world.time).toBeGreaterThan(startTime)
    expect(cell.x).toBeGreaterThan(startX)
    trainer.dispose()
  })

  it('训练中的新奖励进入后续缓冲，不修改已提交的批次样本', () => {
    const world = createWorld([createDefinition('cell')], 'easy')
    const batch = fillBatch(world)
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())
    trainer.maybeTrain(world)
    const decisionCell = world.cells.find(cell => cell.typeId === 'cell')!
    const submittedReward = batch[0].reward
    reward(world, decisionCell, 0.8)
    expect(batch[0].reward).toBe(submittedReward)
    expect(decisionCell.deferredReward).toBe(0.8)
    expect(world.samples).toEqual([])
    trainer.dispose()
  })
})
