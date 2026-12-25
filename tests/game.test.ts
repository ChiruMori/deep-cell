import { describe, expect, it } from 'vitest'
import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate'
import { createDefinition, defaultDefinitions, definitionErrors, INFECTED_DEFINITION, networkShape, outputNames, PATHOGEN } from '../src/game/definitions'
import { actionProbability, createNetwork, forward, guidedActionProbability, trainNetworks } from '../src/game/network'
import { createWorld, resolveCollisions, stepWorld, spawnCell } from '../src/game/world'
import { exportExperiment, importExperiment } from '../src/game/archive'
import { absorbNearestNutrient, distance, makeNutrient, makeSample, sense, wrapCoordinate } from '../src/game/mechanics'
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
  it('运动只有两个输出，能力输出按配置追加', () => {
    const definition = createDefinition('test'); definition.visionDirections = 12
    expect(networkShape(definition)[0]).toBe(17); expect(outputNames(definition).slice(0, 2)).toEqual(['横向移动', '纵向移动'])
    expect(outputNames(definition)).toContain('分裂'); expect(outputNames(PATHOGEN)).toEqual(['横向移动', '纵向移动', '感染'])
  })
  it('网络推理输出有限且策略损失有限', () => {
    const definition = createDefinition('test'); const model = createNetwork(definition, random); const output = forward(model, Array(networkShape(definition)[0]).fill(0.2))[model.layers.length]
    expect(output.every(value => value >= 0 && value <= 1)).toBe(true)
    const trained = trainNetworks({ test: model }, [{ typeId: 'test', inputs: Array(networkShape(definition)[0]).fill(0), actions: Array(networkShape(definition)[networkShape(definition).length - 1]).fill(1), reward: 2 }])
    expect(Number.isFinite(trained.test.history[0].loss)).toBe(true)
    expect(trained.test.history[0].loss).toBeGreaterThanOrEqual(0)
  })
  it('正负优势分别提高和降低已执行动作概率，能力反馈不会串到其他输出', () => {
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
  it('细胞和病原体均消耗养料，养料实体可被吸收', () => {
    const world = createWorld([defaultDefinitions()[2]], 'easy', undefined, random); const cell = world.cells.find(item => item.typeId === 'immune-b')!
    world.cells = [cell]; cell.nutrient = 0; world.nutrients = [makeNutrient(world, cell.x, cell.y)]
    expect(absorbNearestNutrient(world, cell)).toBe(true); expect(cell.nutrient).toBe(50)
    const pathogen = spawnCell(world, PATHOGEN, 100, 100, random); world.cells = [pathogen]; const before = pathogen.nutrient; stepWorld(world, random); expect(pathogen.nutrient).toBeLessThan(before)
  })
  it('生产者消耗50养料生成实体，运输者可拾起并交付', () => {
    const producer = defaultDefinitions()[0]; const transporter = defaultDefinitions()[3]; const world = createWorld(defaultDefinitions(), 'easy', undefined, random)
    const source = spawnCell(world, producer, 300, 300, random); source.pending = makeSample(source, [0], [0, 0, 1, 0]); source.actions = [0, 0, 1, 0]; source.nutrient = 100; world.cells = [source]; world.nutrients = []
    performAbilities(world, source, producer, random, () => null); expect(world.nutrients).toHaveLength(1); expect(source.nutrient).toBe(50)
    const receiver = spawnCell(world, defaultDefinitions()[1], 320, 300, random); receiver.nutrient = 0
    const carrier = spawnCell(world, transporter, 300, 300, random); carrier.pending = makeSample(carrier, [0], [0, 0, 1]); carrier.actions = [0, 0, 1]; world.cells = [carrier, receiver]; performAbilities(world, carrier, transporter, random, () => null); expect(carrier.carriedNutrient).toBe(true)
    carrier.actions = [0, 0, 1]; performAbilities(world, carrier, transporter, random, () => null); expect(carrier.carriedNutrient).toBe(false); expect(receiver.nutrient).toBe(50)
  })
  it('所有玩家细胞可以按养料成本分裂，病原体和宿主不能分裂', () => {
    const definition = { ...createDefinition('splitter'), canSplit: true }; const world = createWorld([definition], 'easy', undefined, random); const cell = spawnCell(world, definition, 300, 300, random)
    cell.cooldown = 0; cell.nutrient = 100; cell.pending = makeSample(cell, [0], [0, 0, 1]); cell.actions = [0, 0, 1]; world.cells = [cell]; performAbilities(world, cell, definition, random, () => null); expect(world.cells).toHaveLength(2)
    expect(PATHOGEN.canSplit).toBe(false); expect(INFECTED_DEFINITION.canSplit).toBe(false)
  })
  it('病原体可以沿运动方向感染易感细胞', () => {
    const targetDefinition = { ...createDefinition('target'), immunity: 'susceptible' as const }; const world = createWorld([targetDefinition], 'easy', undefined, random)
    const pathogen = spawnCell(world, PATHOGEN, 300, 300, random); pathogen.vx = 20; pathogen.cooldown = 0; pathogen.actions = [0, 0, 1]; pathogen.pending = makeSample(pathogen, [0], [0, 0, 1]); const host = spawnCell(world, targetDefinition, 320, 300, random); world.cells = [pathogen, host]
    performAbilities(world, pathogen, PATHOGEN, random, (source) => { source.life = 0; host.infected = true; return true }); expect(host.infected).toBe(true)
  })
})

describe('杀伤、抗体与感知', () => {
  it('免疫T只清理前方目标并消耗养料', () => {
    const killer = { ...defaultDefinitions()[1], canSplit: false }; const world = createWorld([killer], 'easy', undefined, random); const source = spawnCell(world, killer, 300, 300, random)
    source.vx = 20; source.nutrient = 50; source.actions = [0, 0, 1]; source.pending = makeSample(source, [0], [0, 0, 1]); const pathogen = spawnCell(world, PATHOGEN, 320, 300, random); world.cells = [source, pathogen]
    performAbilities(world, source, killer, random, () => null); expect(pathogen.life).toBe(0); expect(source.nutrient).toBe(44)
  })
  it('免疫B释放抗体，命中病原体后限制其行动并奖励来源样本', () => {
    const antibody = { ...defaultDefinitions()[2], canSplit: false }; const world = createWorld([antibody], 'easy', undefined, random); const source = spawnCell(world, antibody, 300, 300, random)
    source.vx = 20; source.nutrient = 50; source.actions = [0, 0, 1]; source.pending = makeSample(source, [0], [0, 0, 1]); const pathogen = spawnCell(world, PATHOGEN, 315, 300, random); world.cells = [source, pathogen]
    performAbilities(world, source, antibody, random, () => null); expect(world.antibodies).toHaveLength(1); resolveAntibodies(world); expect(pathogen.antibodyBound).toBeGreaterThan(0); expect(source.pending?.reward).toBeGreaterThan(0)
  })
  it('感知方向相对当前运动朝向，每个方向只保留最近类型', () => {
    const definition = { ...createDefinition('sense'), visionDirections: 4 }; const world = createWorld([definition], 'easy', undefined, random); const cell = spawnCell(world, definition, 300, 300, random); cell.vx = 10; cell.vy = 0; const other = spawnCell(world, PATHOGEN, 320, 300, random); world.cells = [cell, other]
    const inputs = sense(world, cell, definition); expect(inputs).toHaveLength(9); expect(inputs[5]).toBeLessThan(0)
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
    world.samples = [{ typeId: 'producer', inputs: [0.2], actions: [1, 0, 1, 0], actionRewards: [0.2, 0, -0.1, 0], reward: 0.4 }]
    world.trainingSamples = [{ typeId: 'immune-t', inputs: [0.1], actions: [0, 1, 0, 0], reward: -0.3 }]
    world.models.producer.generation = 31
    world.models.producer.history = [{ generation: 31, loss: 0.12, samples: 60 }]
    const restored = importExperiment(exportExperiment(world))
    expect(restored.definitions).toHaveLength(4)
    expect(Object.keys(restored.models)).toHaveLength(6)
    expect(restored.progress).toEqual({
      round: 17, roundTime: 23.5, time: 240.25, stats: world.stats,
      samples: [...world.trainingSamples, ...world.samples],
    })
    expect(restored.models.producer).toEqual(world.models.producer)
  })
  it('旧版实验 ZIP 缺少进度字段时仍可导入并提供初始进度', () => {
    const files = unzipSync(exportExperiment(createWorld(defaultDefinitions(), 'easy', undefined, random)))
    const manifest = JSON.parse(strFromU8(files['experiment.json'])) as Record<string, unknown>
    delete manifest.progress
    files['experiment.json'] = strToU8(JSON.stringify(manifest))
    const restored = importExperiment(zipSync(files))
    expect(restored.progress).toEqual({
      round: 1, roundTime: 0, time: 0,
      stats: { born: 0, infected: 0, killed: 0, deaths: 0, reward: 0 }, samples: [],
    })
  })
  it('多边形贴图和病原体异形贴图生成对应外轮廓', () => {
    expect(cellSvg('star', '#ffffff')).toContain('<circle cx="32" cy="32" r="29"')
    expect(cellSvg('pentagon', '#ffffff')).toContain('<polygon points=')
    expect(cellSvg('pathogen', '#ff0000')).toContain('<polygon points=')
  })
})
