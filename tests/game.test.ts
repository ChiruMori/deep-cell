import { describe, expect, it } from 'vitest'
import { createDefinition, definitionErrors, networkShape, outputNames, PATHOGEN, LIMITS } from '../src/game/definitions'
import { createNetwork, forward, trainNetworks } from '../src/game/network'
import { createWorld, stepWorld, spawnCell } from '../src/game/world'
import { exportExperiment, importExperiment } from '../src/game/archive'

const random = () => 0.5

describe('细胞设计与网络', () => {
  it('输入输出由真实能力推导，总神经元受预算限制', () => {
    const definition = createDefinition('test')
    definition.visionDirections = 12
    definition.canSplit = true
    expect(networkShape(definition)[0]).toBe(17)
    expect(outputNames(definition)).toContain('分裂')
    definition.hiddenLayers = [32, 32, 32, 32]
    expect(definitionErrors([definition]).join()).toContain('128')
  })

  it('拒绝速度倒置、非有限参数、同名和不存在的分化目标', () => {
    const a = createDefinition('a')
    const b = { ...createDefinition('b'), name: a.name }
    a.speedMin = a.speedMax + 1
    a.nutrientRate = Infinity
    a.differentiationTargets = ['missing']
    expect(definitionErrors([a, b]).length).toBeGreaterThan(0)
    expect(definitionErrors([]).length).toBeGreaterThan(0)
  })

  it('全连接推理输出有限概率，奖励驱动反向传播改变真实权重', () => {
    const definition = createDefinition('test')
    const model = createNetwork(definition, random)
    const input = Array(model.shape[0]).fill(0.5) as number[]
    const before = forward(model, input).at(-1)!
    const sample = { typeId: 'test', inputs: input, actions: Array(before.length).fill(1) as number[], reward: 2 }
    const result = trainNetworks({ test: model }, Array.from({ length: 12 }, () => sample))
    const after = forward(result.test, input).at(-1)!
    expect(after[0]).toBeGreaterThan(before[0])
    expect(result.test.generation).toBe(1)
    expect(result.test.history[0].loss).toBeTypeOf('number')
    expect(model.generation).toBe(0)
  })

  it('无样本模型同步代数但明确记录空 loss，历史只保留一百代', () => {
    let models = { test: createNetwork(createDefinition('test'), random) }
    for (let i = 0; i < 105; i++) models = trainNetworks(models, [])
    expect(models.test.history).toHaveLength(100)
    expect(models.test.history[0].loss).toBeNull()
    expect(models.test.generation).toBe(105)
  })
})

describe('生命周期和病菌规则', () => {
  it('细胞位于无菌区，病菌位于区外，病菌没有寿命', () => {
    const world = createWorld([createDefinition('test')], 'easy', undefined, random)
    for (const cell of world.cells) {
      const distance = Math.hypot(cell.x - world.safeZone.x, cell.y - world.safeZone.y)
      expect(cell.typeId === PATHOGEN.id ? distance > world.safeZone.radius : distance < world.safeZone.radius).toBe(true)
    }
  })

  it('接触感染消耗病菌，感染细胞停用能力且不消耗养料', () => {
    const definition = createDefinition('test')
    const world = createWorld([definition], 'easy', undefined, random)
    const healthy = spawnCell(world, definition, 300, 300)
    const pathogen = spawnCell(world, PATHOGEN, 300, 300)
    world.cells = [healthy, pathogen]
    stepWorld(world, random)
    expect(healthy.infected).toBe(true)
    expect(world.cells.some(cell => cell.typeId === PATHOGEN.id)).toBe(false)
    const nutrient = healthy.nutrient
    const x = healthy.x
    stepWorld(world, random)
    expect(healthy.nutrient).toBe(nutrient)
    expect(healthy.x).toBe(x)
  })

  it('免疫细胞清除病菌，抵抗细胞不会感染', () => {
    for (const immunity of ['resistant', 'killer'] as const) {
      const definition = { ...createDefinition('test'), immunity }
      const world = createWorld([definition], 'easy', undefined, random)
      const cell = spawnCell(world, definition, 300, 300)
      const pathogen = spawnCell(world, PATHOGEN, 300, 300)
      world.cells = [cell, pathogen]
      stepWorld(world, random)
      expect(cell.infected).toBe(false)
      if (immunity === 'killer') expect(world.stats.killed).toBe(1)
    }
  })

  it('普通会补充病菌，简单不会，困难感染宿主定期释放病菌', () => {
    const definition = { ...createDefinition('test'), lifespan: 600, nutrientRate: 0 }
    for (const difficulty of ['easy', 'normal', 'hard'] as const) {
      const world = createWorld([definition], difficulty, undefined, random)
      const host = spawnCell(world, definition, 500, 400)
      host.infected = difficulty === 'hard'
      world.cells = [host]
      world.roundTime = LIMITS.pathogenInterval - LIMITS.dt / 2
      host.infectedTime = LIMITS.infectionInterval - LIMITS.dt / 2
      stepWorld(world, random)
      const count = world.cells.filter(cell => cell.typeId === PATHOGEN.id).length
      expect(count).toBe(difficulty === 'easy' ? 0 : difficulty === 'normal' ? 1 : 2)
    }
  })

  it('所有细胞死亡自动换轮，模型与代数保留', () => {
    const world = createWorld([createDefinition('test')], 'easy', undefined, random)
    world.models.test.generation = 7
    world.cells = world.cells.filter(cell => cell.typeId === PATHOGEN.id)
    stepWorld(world, random)
    expect(world.round).toBe(2)
    expect(world.models.test.generation).toBe(7)
    expect(world.cells.some(cell => cell.typeId === 'test')).toBe(true)
  })
})

describe('版本化实验 ZIP', () => {
  it('包含定义、难度和所有模型并无损往返', () => {
    const world = createWorld([createDefinition('test')], 'hard', undefined, random)
    const restored = importExperiment(exportExperiment(world))
    expect(restored.definitions).toEqual(world.definitions)
    expect(restored.models).toEqual(world.models)
    expect(restored.difficulty).toBe('hard')
    expect(restored.models[PATHOGEN.id]).toBeDefined()
  })

  it('拒绝损坏数据', () => {
    expect(() => importExperiment(new Uint8Array([1, 2, 3]))).toThrow()
  })
})
