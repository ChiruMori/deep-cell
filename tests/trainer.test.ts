import { describe, expect, it, vi } from 'vitest'
import { createDefinition, PATHOGEN, strategyId } from '../src/game/definitions'
import { Trainer, type TrainingWorker } from '../src/game/trainer'
import { createWorld } from '../src/game/world'
import { stepWorld } from '../src/game/world'
import { collect, enqueue, makeSample, reward, rewardAction } from '../src/game/mechanics'
import { INFECTED } from '../src/game/types'
import { MAX_TRAINING_HISTORY } from '../src/game/network'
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

function fillBatch(world: World, batchSize = world.trainingBatchSize): Sample[] {
  const roles = [...new Set(world.cells.filter(cell => cell.life > 0).map(strategyId))]
  const quota = Math.max(16, Math.ceil(batchSize / roles.length))
  world.samples = roles.flatMap(typeId => Array.from({ length: quota }, () => ({
    typeId, inputs: [0], actions: [1], actionRewards: [1], reward: 1,
  })))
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
    const submitted = worker.postMessage.mock.calls[0][0] as { samples: Sample[] }
    expect(submitted.samples).toEqual(samples)
    const trainedRoles = new Set(samples.map(sample => sample.typeId))

    const models = Object.fromEntries(Object.entries(oldModels).map(([id, model]) => [id, {
      ...model, generation: model.generation + Number(trainedRoles.has(id)),
    }])) as Record<string, Network>
    worker.onmessage?.({ data: { models } } as MessageEvent)

    expect(world.training).toBe(false)
    expect(world.models).toBe(models)
    expect(world.models[PATHOGEN.id].generation).toBe(1)
    expect(world.models[INFECTED].generation).toBe(0)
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
    expect(world.samples).toEqual(samples)
    expect(world.models).toBe(originalModels)
    expect(worker.terminate).toHaveBeenCalledOnce()
  })

  it('loss 历史达到 1000 代时仍能通过模型校验并完成训练', () => {
    const world = createWorld([createDefinition('cell')], 'easy')
    fillBatch(world)
    const trainedRoles = new Set(world.samples.map(sample => sample.typeId))
    Object.values(world.models).forEach(model => {
      model.history = Array.from({ length: MAX_TRAINING_HISTORY - 1 }, (_, index) => ({
        generation: index + 1, loss: 0.5, samples: 16,
      }))
    })
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())

    trainer.maybeTrain(world)
    const candidate = structuredClone(world.models)
    Object.entries(candidate).forEach(([id, model]) => {
      if (!trainedRoles.has(id)) return
      model.generation += 1
      model.history.push({ generation: model.generation, loss: 0.25, samples: 16 })
    })
    worker.onmessage?.({ data: { models: candidate } } as MessageEvent)

    expect(world.training).toBe(false)
    expect(world.models).toBe(candidate)
    expect(Object.values(world.models).every(model => model.history.length <= MAX_TRAINING_HISTORY)).toBe(true)
    expect(world.events[0].text).toContain('策略模型已更新')
    trainer.dispose()
  })

  it('稀有宿主不阻塞已满的批次，单个角色不能占用其他充足角色的配额', () => {
    const world = createWorld([createDefinition('cell')], 'easy')
    const samples = fillBatch(world)
    const extra = Array.from({ length: 32 }, () => ({ typeId: PATHOGEN.id, inputs: [], actions: [1], actionRewards: [1], reward: 1 }))
    const host = { typeId: INFECTED, inputs: [], actions: [1], actionRewards: [1], reward: 1 }
    world.samples = [...extra, ...samples, host]
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())
    trainer.maybeTrain(world)
    expect(world.training).toBe(true)
    expect(world.trainingSamples.filter(sample => sample.typeId === PATHOGEN.id)).toHaveLength(256)
    expect(world.trainingSamples.filter(sample => sample.typeId === 'cell')).toHaveLength(256)
    expect(world.samples).toContain(host)
    trainer.dispose()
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
    expect(world.samples).toEqual(samples)
    expect(world.models).toBe(originalModels)
    expect(worker.terminate).toHaveBeenCalledOnce()
  })

  it('低频批次未满足前不启动训练，训练期间世界仍向前推进', () => {
    const world = createWorld([createDefinition('cell')], 'easy', undefined, Math.random, undefined, 1024)
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())
    world.samples = Array.from({ length: 512 }, () => ({ typeId: 'cell', inputs: [], actions: [1], actionRewards: [1], reward: 1 }))
    trainer.maybeTrain(world)
    expect(world.training).toBe(false)
    expect(worker.postMessage).not.toHaveBeenCalled()

    fillBatch(world, 1024)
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

  it('训练期间的模拟奖励不进入已提交批次，尚未决策的个体不攒跨批奖励', () => {
    const world = createWorld([createDefinition('cell')], 'easy')
    fillBatch(world)
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())
    trainer.maybeTrain(world)
    const decisionCell = world.cells.find(cell => cell.typeId === 'cell')!
    const batch = (worker.postMessage.mock.calls[0][0] as { samples: Sample[] }).samples
    const submittedReward = batch[0].reward
    reward(world, decisionCell, 0.8)
    expect(batch[0].reward).toBe(submittedReward)
    expect(decisionCell.deferredReward).toBe(0)
    expect(world.samples).toEqual([])
    trainer.dispose()
  })

  it('关闭训练时不采样或更新权重，且会取消在途批次并恢复样本', () => {
    const world = createWorld([createDefinition('cell')], 'easy')
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())
    const originalModels = structuredClone(world.models)
    fillBatch(world)
    const submittedCount = world.samples.length
    trainer.maybeTrain(world)
    world.trainingBatchSize = 0
    trainer.cancel(world)
    expect(world.training).toBe(false)
    expect(world.samples).toHaveLength(submittedCount)
    expect(world.models).toEqual(originalModels)
    expect(worker.terminate).toHaveBeenCalledOnce()

    trainer.maybeTrain(world)
    expect(worker.postMessage).toHaveBeenCalledOnce()
    const observer = world.cells.find(cell => cell.typeId === 'cell')!
    reward(world, observer, -0.5)
    expect(observer.deferredReward).toBe(0)
    stepWorld(world)
    expect(world.samples).toHaveLength(submittedCount)
    expect(world.models).toEqual(originalModels)
    trainer.dispose()
  })
})

describe('稀有角色的有效样本', () => {
  it('代差达到三代时，四条有反馈的新样本即可参与，余下配额留给充足角色', () => {
    const world = createWorld([createDefinition('cell')], 'normal')
    fillBatch(world)
    world.models.cell.generation = 3
    const rare = Array.from({ length: 4 }, () => ({
      typeId: INFECTED, inputs: [0], actions: [1], actionRewards: [1], reward: 0,
    }))
    world.samples.push(...rare)
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())
    trainer.maybeTrain(world)
    expect(world.trainingSamples.filter(s => s.typeId === INFECTED)).toEqual(rare)
    expect(world.trainingSamples).toHaveLength(512)
    expect(new Set(world.trainingSamples).size).toBe(512)
    expect(world.samples).toHaveLength(4)
    trainer.dispose()
    expect(world.samples.filter(s => s.typeId === INFECTED)).toEqual(rare)
  })

  it('无逐动作反馈不占配额，三条有效样本继续等待，未落后的四条也等待', () => {
    const world = createWorld([createDefinition('cell')], 'normal')
    fillBatch(world)
    world.models.cell.generation = 10
    world.models.pathogen.generation = 10
    for (let i = 0; i < 20; i++) {
      enqueue(world, { typeId: INFECTED, inputs: [], actions: [1], actionRewards: [i < 3 ? 1 : 0], reward: 2 })
    }
    world.samples = world.samples.filter(s => s.typeId !== PATHOGEN.id)
    for (let i = 0; i < 4; i++) enqueue(world, { typeId: PATHOGEN.id, inputs: [], actions: [1], actionRewards: [1], reward: 0 })
    for (let i = 0; i < 256; i++) enqueue(world, { typeId: 'cell', inputs: [], actions: [1], actionRewards: [1], reward: 0 })
    const trainer = new Trainer(makeWorker, vi.fn())
    trainer.maybeTrain(world)
    expect(world.samples.filter(s => s.typeId === INFECTED)).toHaveLength(3)
    expect(world.samples.filter(s => s.typeId === PATHOGEN.id)).toHaveLength(4)
    expect(world.trainingSamples.every(s => s.typeId === 'cell')).toBe(true)
    trainer.dispose()
  })

  it('Worker 处理期间保留稀有反馈，失败回滚时在途样本和新样本均不丢失', () => {
    const world = createWorld([createDefinition('cell')], 'normal')
    const selected = fillBatch(world)
    const host = world.cells[0]
    host.infected = true
    host.pending = makeSample(host, [0], [0, 1, 1, 0])
    const sample = host.pending
    const worker = makeWorker()
    const trainer = new Trainer(() => worker, vi.fn())
    trainer.maybeTrain(world)
    rewardAction(world, host, 2, 1)
    collect(world, host)
    expect(world.samples).toEqual([sample])
    expect(sample.actionRewards?.[2]).toBe(1)
    expect(world.trainingSamples).not.toContain(sample)
    worker.onerror?.({} as ErrorEvent)
    expect(world.samples).toEqual([...selected, sample])
    trainer.dispose()
  })
})

it('队列满时保留稀有反馈和回滚空间，优先淘汰积压最多的角色', () => {
  const world = createWorld([createDefinition('cell')], 'normal')
  const batch = fillBatch(world)
  const trainer = new Trainer(makeWorker, vi.fn())
  trainer.maybeTrain(world)
  const host = { typeId: INFECTED, inputs: [], actions: [1], actionRewards: [1], reward: 0 }
  enqueue(world, host)
  for (let i = 0; i < 512; i++) enqueue(world, { ...host, typeId: 'cell' })
  trainer.dispose()
  expect(world.samples).toHaveLength(1024)
  expect(world.samples.slice(0, batch.length)).toEqual(batch)
  expect(world.samples).toContain(host)
  expect(world.metrics.roles.cell.dropped).toBe(1)
})
