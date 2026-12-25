import { describe, expect, it } from 'vitest'
import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate'
import { createDefinition, defaultDefinitions, definitionErrors, INFECTED_DEFINITION, inputNames, networkShape, outputNames, PATHOGEN } from '../src/game/definitions'
import { actionProbability, createNetwork, forward, guidedActionProbability, trainNetworks } from '../src/game/network'
import { createWorld, resolveCollisions, stepWorld, spawnCell } from '../src/game/world'
import { exportExperiment, importExperiment } from '../src/game/archive'
import { distance, makeSample, wrapCoordinate } from '../src/game/mechanics'
import { observe } from '../src/game/perception'
import { performAbilities, resolveAntibodies } from '../src/game/abilities'
import { cellSvg } from '../src/lab/cell-art'

const random = () => 0.5

describe('细胞设计与策略网络', () => {
  it('默认使用四类玩家细胞并移除干细胞与分化能力', () => {
    const definitions = defaultDefinitions()
    expect(definitions.map(item => item.name)).toEqual(['生产者', '免疫T', '免疫B', '运输者'])
    expect(definitions.some(item => item.id === 'stem')).toBe(false)
    expect(definitionErrors(definitions)).toEqual([])
    expect(new Set(definitions.map(item => item.style)).size).toBe(4)
    expect(definitions.map(item => item.style)).toEqual(['pentagon', 'hexagon', 'heptagon', 'octagon'])
    expect(PATHOGEN.style).toBe('pathogen')
  })
  it('运动方向之后按配置追加能力，末位为双方通用冲刺', () => {
    const definition = createDefinition('test'); definition.visionDirections = 12
    expect(networkShape(definition)[0]).toBe(inputNames(definition).length); expect(outputNames(definition).slice(0, 2)).toEqual(['横向移动', '纵向移动'])
    expect(outputNames(definition)).toContain('分裂'); expect(outputNames(PATHOGEN)).toEqual(['横向移动', '纵向移动', '感染', '冲刺'])
  })
  it('网络推理输出有限且策略损失有限', () => {
    const definition = createDefinition('test'); const model = createNetwork(definition, random); const output = forward(model, Array(networkShape(definition)[0]).fill(0.2))[model.layers.length]
    expect(output.every(value => value >= 0 && value <= 1)).toBe(true)
    const trained = trainNetworks({ test: model }, [{ typeId: 'test', inputs: Array(networkShape(definition)[0]).fill(0), actions: Array(networkShape(definition)[networkShape(definition).length - 1]).fill(1), reward: 2, actionRewards: [1, 0, 0] }])
    expect(Number.isFinite(trained.test.history[0].loss)).toBe(true)
    expect(trained.test.history[0].loss).toBeGreaterThanOrEqual(0)
  })
  it('没有逐动作证据时 loss 为空，不把生存奖励广播给任意动作', () => {
    const definition = createDefinition('idle')
    const model = createNetwork(definition, random)
    const idle = trainNetworks({ idle: model }, [
      { typeId: 'idle', inputs: [0], actions: [1, 1, 1], reward: 3 },
      { typeId: 'idle', inputs: [0], actions: [0, 0, 0], reward: -3 },
    ]).idle
    expect(idle.layers).toEqual(model.layers)
    expect(idle.history[0]).toMatchObject({ loss: null, before: null, active: 0 })
  })
  it('单个有效反馈也能训练，BCE 与同批更新前的预测对比', () => {
    const model = createNetwork(createDefinition('test'), random)
    const trained = trainNetworks({ test: model }, [
      { typeId: 'test', inputs: [0], actions: [0, 0, 0], actionRewards: [0, 0, -1], reward: 0 },
    ]).test
    const point = trained.history[0]
    expect(point.before).toBeCloseTo(Math.LN2)
    expect(point.active).toBe(1)
    expect(point.loss).toBeLessThan(point.before!)
    expect(forward(trained, [0]).at(-1)![2]).toBeGreaterThan(0.5)
  })
  it('正负反馈分别提高和降低已执行动作概率，能力反馈不会串到其他输出', () => {
    const definition = { ...createDefinition('policy'), hiddenLayers: [2] }
    const model = createNetwork(definition, () => 0.5)
    const inputs = Array(networkShape(definition)[0]).fill(0)
    const before = forward(model, inputs).at(-1)!
    const samples = [
      { typeId: 'policy', inputs, actions: [1, 0, 0], actionRewards: [1, 0, 0], reward: 0 },
      { typeId: 'policy', inputs, actions: [0, 0, 0], actionRewards: [-1, 0, 0], reward: 0 },
    ]
    const trained = trainNetworks({ policy: model }, samples).policy
    const after = forward(trained, inputs).at(-1)!
    const reversed = trainNetworks({ policy: structuredClone(model) }, samples.map(sample => ({
      ...sample, actionRewards: [(sample.actionRewards?.[0] ?? 0) * -1, 0, 0],
    }))).policy
    const afterNegativeAdvantage = forward(reversed, inputs).at(-1)!

    expect(after[0]).toBeGreaterThan(before[0])
    expect(afterNegativeAdvantage[0]).toBeLessThan(before[0])
    expect(after[1]).toBe(before[1])
    expect(after[2]).toBe(before[2])
  })
  it('训练时限制极端概率以保留探索，关闭训练时不改变策略概率', () => {
    expect(actionProbability(0, true)).toBeGreaterThan(0)
    expect(actionProbability(1, true)).toBeLessThan(1)
    expect(actionProbability(0, false)).toBe(0)
    expect(actionProbability(1, false)).toBe(1)
    expect(actionProbability(0.37, false)).toBe(0.37)
  })
  it('训练引导只改变训练期采样，固定批次重复优化会降低 BCE loss', () => {
    expect(guidedActionProbability(0.5, 1, true)).toBeGreaterThan(0.5)
    expect(guidedActionProbability(0.5, -1, true)).toBeLessThan(0.5)
    expect(guidedActionProbability(0.5, 1, false)).toBe(0.5)
    const definition = { ...createDefinition('convergence'), hiddenLayers: [2] }
    const inputs = Array(networkShape(definition)[0]).fill(0)
    const samples = [
      { typeId: definition.id, inputs, actions: [1, 0, 0], actionRewards: [2, 0, 0], reward: 0 },
      { typeId: definition.id, inputs, actions: [0, 0, 0], actionRewards: [-2, 0, 0], reward: 0 },
    ]
    const first = trainNetworks({ convergence: createNetwork(definition, () => 0.5) }, samples).convergence
    const second = trainNetworks({ convergence: first }, samples).convergence
    expect(second.history.at(-1)!.loss).toBeLessThan(first.history.at(-1)!.loss!)
  })
  it('策略损失历史保留最近1000代', () => {
    const definition = createDefinition('history')
    const model = createNetwork(definition, random)
    model.generation = 1200
    model.history = Array.from({ length: 1200 }, (_, index) => ({ generation: index + 1, loss: 1, samples: 1 }))
    const sample = { typeId: definition.id, inputs: Array(networkShape(definition)[0]).fill(0), actions: Array(networkShape(definition).at(-1)).fill(1), reward: 1 }
    const trained = trainNetworks({ history: model }, [sample])
    expect(trained.history.history).toHaveLength(1000)
    expect(trained.history.history.at(-1)?.generation).toBe(1201)
  })
})

describe('养料、运动与生命周期', () => {
  it('病原体按时间消耗养料', () => {
    const world = createWorld(defaultDefinitions(), 'easy', undefined, random)
    const pathogen = spawnCell(world, PATHOGEN, 100, 100, random)
    world.cells = [pathogen]
    world.trainingBatchSize = 0
    stepWorld(world, random)
    expect(pathogen.nutrient).toBeLessThan(PATHOGEN.nutrientInitial)
  })
  it('所有玩家细胞可以按养料成本分裂，病原体和宿主不能分裂', () => {
    const definition = { ...createDefinition('splitter'), canSplit: true }; const world = createWorld([definition], 'easy', undefined, random); const cell = spawnCell(world, definition, 300, 300, random)
    cell.cooldown = 0; cell.nutrient = 100; cell.pending = makeSample(cell, [0], [0, 0, 1]); cell.actions = [0, 0, 1]; world.cells = [cell]; performAbilities(world, cell, definition, random); expect(world.cells).toHaveLength(2)
    expect(PATHOGEN.canSplit).toBe(false); expect(INFECTED_DEFINITION.canSplit).toBe(false)
  })
})

describe('杀伤、抗体与感知', () => {
  it('免疫T攻击近处威胁并消耗养料', () => {
    const killer = { ...defaultDefinitions()[1], canSplit: false }; const world = createWorld([killer], 'easy', undefined, random); const source = spawnCell(world, killer, 300, 300, random)
    source.vx = 20; source.nutrient = 50; source.actions = [0, 0, 1]; source.pending = makeSample(source, [0], [0, 0, 1]); const pathogen = spawnCell(world, PATHOGEN, 320, 300, random); world.cells = [source, pathogen]
    performAbilities(world, source, killer, random)
    expect(pathogen.life).toBeGreaterThan(0)
    expect(pathogen.life).toBeLessThan(PATHOGEN.lifespan)
    expect(source.nutrient).toBe(50 - killer.killCost)
  })
  it('免疫B释放抗体，命中病原体后限制其行动并奖励来源样本', () => {
    const antibody = { ...defaultDefinitions()[2], canSplit: false }; const world = createWorld([antibody], 'easy', undefined, random); const source = spawnCell(world, antibody, 300, 300, random)
    source.vx = 20; source.nutrient = 50; source.actions = [0, 0, 1]; source.pending = makeSample(source, [0], [0, 0, 1]); const pathogen = spawnCell(world, PATHOGEN, 315, 300, random); world.cells = [source, pathogen]
    performAbilities(world, source, antibody, random); expect(world.antibodies).toHaveLength(1); resolveAntibodies(world); expect(pathogen.antibodyBound).toBeGreaterThan(0); expect(source.pending?.actionRewards?.[2]).toBeGreaterThan(0)
  })
  it('感知方向相对当前运动朝向，每个方向只保留最近类型', () => {
    const definition = { ...createDefinition('sense'), visionDirections: 4 }; const world = createWorld([definition], 'easy', undefined, random); const cell = spawnCell(world, definition, 300, 300, random); cell.vx = 10; cell.vy = 0; const other = spawnCell(world, PATHOGEN, 320, 300, random); world.cells = [cell, other]
    const inputs = observe(world, cell, definition).inputs; expect(inputs).toHaveLength(inputNames(definition).length); expect(inputs[5]).toBeLessThan(0)
  })
  it('环面距离和碰撞遵守边界连续性', () => {
    expect(wrapCoordinate(-2, 100)).toBe(98); expect(distance({ x: 1, y: 5 }, { x: 999, y: 5 })).toBe(2)
    const world = createWorld([{ ...createDefinition('a'), name: 'A', style: 'orbit' }, { ...createDefinition('b'), name: 'B', style: 'petal' }], 'easy', undefined, random); const [a, b] = world.cells.slice(0, 2); a.x = 2; b.x = 5; a.y = b.y = 2; resolveCollisions(world); expect(distance(a, b)).toBeGreaterThanOrEqual(16)
  })
})

describe('存档和绘制', () => {
  it('实验 ZIP 往返保存定义、模型、轮次、统计、待训练样本和 loss 历史', () => {
    const world = createWorld(defaultDefinitions(), 'normal', undefined, random)
    world.round = 17; world.roundTime = 23.5; world.time = 240.25
    world.stats = { born: 81, infected: 12, killed: 9, deaths: 44, reward: -3.25 }
    world.samples = [{ typeId: 'producer', inputs: Array(world.models.producer.shape[0]).fill(0.2), actions: [1, 0, 1, 0, 1], actionRewards: [0.2, 0, -0.1, 0, 0.6], reward: 0.4 }]
    world.trainingSamples = [{ typeId: 'immune-t', inputs: Array(world.models['immune-t'].shape[0]).fill(0.1), actions: [0, 1, 0, 0, 0], reward: -0.3 }]
    world.models.producer.generation = 31
    world.models.producer.history = [{ generation: 31, loss: 0.12, before: 0.18, active: 101, samples: 60 }]
    const restored = importExperiment(exportExperiment(world))
    expect(restored.definitions).toHaveLength(4)
    expect(Object.keys(restored.models)).toHaveLength(6)
    expect(restored.progress).toEqual({
      round: 17, roundTime: 23.5, time: 240.25, stats: world.stats,
      samples: [...world.trainingSamples, ...world.samples],
    })
    expect(restored.models.producer).toEqual(world.models.producer)
  })
  it('拒绝旧格式和输入维度不匹配的样本', () => {
    const world = createWorld(defaultDefinitions(), 'easy', undefined, random)
    const files = unzipSync(exportExperiment(world))
    const manifest = JSON.parse(strFromU8(files['experiment.json']))
    expect(manifest.version).toBe(3)
    files['experiment.json'] = strToU8(JSON.stringify({ ...manifest, version: 2 }))
    expect(() => importExperiment(zipSync(files))).toThrow()
    world.samples = [{ typeId: 'producer', inputs: [0], actions: [1], reward: 1 }]
    expect(() => importExperiment(exportExperiment(world))).toThrow(/样本/)
  })
  it('多边形贴图和病原体异形贴图生成对应外轮廓', () => {
    expect(cellSvg('star', '#ffffff')).toContain('<circle cx="32" cy="32" r="29"')
    expect(cellSvg('pentagon', '#ffffff')).toContain('<polygon points=')
    expect(cellSvg('pathogen', '#ff0000')).toContain('<polygon points=')
  })
})
