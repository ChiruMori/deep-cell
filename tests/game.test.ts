import { describe, expect, it } from 'vitest'
import { createDefinition, definitionErrors, INFECTED_DEFINITION, networkShape, nextCellStyle, outputNames, PATHOGEN, LIMITS } from '../src/game/definitions'
import { createNetwork, forward, trainNetworks } from '../src/game/network'
import { createWorld, stepWorld, spawnCell } from '../src/game/world'
import { exportExperiment, importExperiment } from '../src/game/archive'
import { CELL_STYLES, INFECTED } from '../src/game/types'
import { contact, kill, makeSample, rememberDifferentiation, reward, rewardAction } from '../src/game/mechanics'
import { performAbilities } from '../src/game/abilities'
import { cellSvg } from '../src/lab/cell-art'
import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate'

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

  it('六种细胞贴图可唯一分配，重复贴图配置无效', () => {
    const definitions = CELL_STYLES.map((style, index) => ({ ...createDefinition(`cell-${index}`), name: `细胞${index}`, style }))
    expect(new Set(definitions.map(item => item.style)).size).toBe(6)
    expect(definitionErrors(definitions)).toEqual([])
    expect(nextCellStyle(definitions.slice(0, 5))).toBe(CELL_STYLES[5])
    expect(definitionErrors([{ ...definitions[0] }, { ...definitions[1], style: definitions[0].style }])).toContain('每类细胞必须使用不同贴图')
    expect(new Set(CELL_STYLES.map(style => cellSvg(style, '#ffffff'))).size).toBe(6)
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

  it('默认养料消耗为 1，保留的策略标识不能作为玩家细胞类型', () => {
    expect(createDefinition('test').nutrientRate).toBe(1)
    expect(definitionErrors([createDefinition(INFECTED)])).not.toEqual([])
  })
})

describe('生命周期和病菌规则', () => {
  it('细胞位于无菌区，病菌位于区外且具有有限寿命', () => {
    const world = createWorld([createDefinition('test')], 'easy', undefined, random)
    for (const cell of world.cells) {
      const distance = Math.hypot(cell.x - world.safeZone.x, cell.y - world.safeZone.y)
      expect(cell.typeId === PATHOGEN.id ? distance > world.safeZone.radius : distance < world.safeZone.radius).toBe(true)
      if (cell.typeId === PATHOGEN.id) expect(cell.life).toBeGreaterThan(0)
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
    stepWorld(world, random)
    expect(healthy.nutrient).toBe(nutrient)
    expect(healthy.infectedTime).toBeGreaterThan(0)
  })

  it('感染惩罚只广播给最近合格防御细胞，且广播人数有上限', () => {
    const susceptible = { ...createDefinition('susceptible'), name: '易感细胞', style: 'orbit' as const }
    const resistant = { ...createDefinition('resistant'), name: '抵抗细胞', style: 'petal' as const, immunity: 'resistant' as const }
    const world = createWorld([susceptible, resistant], 'easy', undefined, random)
    const host = spawnCell(world, susceptible, 400, 300)
    const pathogen = spawnCell(world, PATHOGEN, 400, 300)
    const defenders = Array.from({ length: 5 }, (_, index) => spawnCell(world, resistant, 410 + index * 2, 300))
    world.cells = [host, pathogen, ...defenders]
    contact(world, random)
    expect(defenders.filter(cell => cell.deferredReward < 0)).toHaveLength(3)
    expect(defenders.slice(0, 3).every(cell => cell.deferredReward < 0)).toBe(true)
    expect(host.lifetimeReward).toBeLessThan(0)
  })

  it('病原体寿命耗尽未感染目标时受到惩罚', () => {
    const definition = createDefinition('host')
    const world = createWorld([definition], 'easy', undefined, random)
    const pathogen = spawnCell(world, PATHOGEN, 100, 100)
    pathogen.life = LIMITS.dt / 2
    world.cells = [pathogen]
    stepWorld(world, random)
    expect(pathogen.life).toBe(0)
    expect(pathogen.lifetimeReward).toBeCloseTo(-2, 0)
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

  it('病原体自定义半径参与接触判定，固定能力和免疫规则不受编辑设置影响', () => {
    const definition = createDefinition('test')
    const pathogenDefinition = { ...PATHOGEN, radius: 14, speedMin: 28, speedMax: 28, color: '#112233', style: 'crystal' as const }
    const world = createWorld([definition], 'easy', undefined, random, pathogenDefinition)
    const host = spawnCell(world, definition, 300, 300)
    const pathogen = spawnCell(world, world.pathogenDefinition, 321, 300)
    world.cells = [host, pathogen]
    stepWorld(world, random)
    expect(host.infected).toBe(true)
    expect(world.pathogenDefinition.canSplit).toBe(false)
    expect(world.pathogenDefinition.canDifferentiate).toBe(false)
    expect(world.pathogenDefinition.immunity).toBe('resistant')
  })

  it('病原体自定义速度用于实际移动', () => {
    const definition = createDefinition('test')
    const pathogenDefinition = { ...PATHOGEN, speedMin: 28, speedMax: 28 }
    const world = createWorld([definition], 'easy', undefined, random, pathogenDefinition)
    const pathogen = spawnCell(world, world.pathogenDefinition, 120, 120)
    const host = spawnCell(world, definition, 850, 600)
    world.cells = [pathogen, host]
    pathogen.decisionTime = 0
    stepWorld(world, () => 0)
    expect(pathogen.x).toBeGreaterThan(120)
    expect(pathogen.y).toBeGreaterThan(120)
  })

  it('目标距离变化同时反馈给水平、垂直和速度动作', () => {
    const definition = createDefinition('target')
    const world = createWorld([definition], 'easy', undefined, random)
    const pathogen = spawnCell(world, PATHOGEN, 120, 120)
    const host = spawnCell(world, definition, 150, 150)
    world.models[PATHOGEN.id].layers.at(-1)!.biases.fill(-30)
    pathogen.decisionTime = 0
    world.cells = [pathogen, host]
    stepWorld(world, random)
    expect(pathogen.pending?.actionRewards?.slice(0, 3)).toHaveLength(3)
    expect(pathogen.pending?.actionRewards?.slice(0, 3).every(value => value < 0)).toBe(true)
  })

  it('普通会补充病菌，简单不会，困难感染宿主定期释放病菌', () => {
    const definition = { ...createDefinition('test'), lifespan: 600, nutrientRate: 0 }
    for (const difficulty of ['easy', 'normal', 'hard'] as const) {
      const world = createWorld([definition], difficulty, undefined, random)
      const host = spawnCell(world, definition, 500, 400)
      host.infected = difficulty === 'hard'
      if (host.infected) host.decisionTime = 0
      world.cells = [host]
      if (difficulty === 'hard') world.models[INFECTED].layers.at(-1)!.biases[3] = 30
      world.roundTime = LIMITS.pathogenInterval - LIMITS.dt / 2
      host.cooldown = 0
      host.infectedTime = LIMITS.infectionInterval - LIMITS.dt / 2
      stepWorld(world, () => 0)
      const count = world.cells.filter(cell => cell.typeId === PATHOGEN.id).length
      expect(count).toBe(difficulty === 'easy' ? 0 : difficulty === 'normal' ? 1 : 2)
      if (difficulty === 'hard') expect(host.pending?.actionRewards?.[3]).toBe(2)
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

  it('每次分化分别保留决策样本，后代结局按比例回传', () => {
    const definition = createDefinition('stem')
    const world = createWorld([definition], 'easy', undefined, random)
    const stem = spawnCell(world, definition, 300, 300)
    stem.pending = makeSample(stem, [0.2], [1])
    world.cells = [stem]
    rememberDifferentiation(stem)
    world.samples = Array.from({ length: world.trainingBatchSize * 2 }, () => ({ typeId: 'other', inputs: [], actions: [], reward: 0 }))
    reward(world, stem, 2)
    stem.pending = makeSample(stem, [0.4], [0])
    rememberDifferentiation(stem)
    reward(world, stem, 4)
    kill(world, stem, 'old')
    const credits = world.samples.slice(-2)
    expect(world.samples).toHaveLength(world.trainingBatchSize * 2 + 2)
    expect(credits.map(credit => credit.reward)).toEqual([1.5, 3])
    expect(credits.map(credit => credit.actions)).toEqual([[1], [0]])
  })

  it('能力反馈只归属触发能力的输出节点', () => {
    const definition = createDefinition('test')
    const world = createWorld([definition], 'easy', undefined, random)
    const cell = spawnCell(world, definition, 300, 300)
    cell.pending = makeSample(cell, [0], [1, 0, 1])
    rewardAction(world, cell, 2, 1.5)
    expect(cell.pending.actionRewards).toEqual([0, 0, 1.5])
    expect(cell.pending.reward).toBe(0)
  })

  it('单次样本奖励有界，寿命抖动由注入随机源决定', () => {
    const definition = createDefinition('test')
    const world = createWorld([definition], 'easy', undefined, random)
    const shortLived = spawnCell(world, definition, 300, 300, () => 0)
    const longLived = spawnCell(world, definition, 400, 300, () => 1)
    expect(shortLived.life).toBeCloseTo(definition.lifespan * 0.9)
    expect(longLived.life).toBeCloseTo(definition.lifespan * 1.1)
    shortLived.pending = makeSample(shortLived, [0], [1])
    reward(world, shortLived, 100)
    expect(shortLived.pending.reward).toBe(10)
  })

  it('成功传递按实际养料数量奖励，失败尝试受到轻微惩罚', () => {
    const definition = { ...createDefinition('carrier'), canTransfer: true, transferRate: 10 }
    const world = createWorld([definition], 'easy', undefined, random)
    const carrier = spawnCell(world, definition, 300, 300)
    const recipient = spawnCell(world, definition, 310, 300)
    world.cells = [carrier, recipient]
    carrier.nutrient = 100
    recipient.nutrient = 0
    carrier.actions = [0, 0, 0, 1]
    performAbilities(world, carrier, definition, random, () => false)
    expect(carrier.nutrient).toBe(90)
    expect(carrier.pending).toBeNull()
    expect(carrier.deferredReward).toBeCloseTo(0.4)
    expect(recipient.deferredReward).toBe(0.1)
    world.cells = [carrier]
    carrier.deferredReward = 0
    performAbilities(world, carrier, definition, random, () => false)
    expect(carrier.deferredReward).toBeLessThan(0)
  })

  it('非传递型细胞因养料耗尽死亡时惩罚附近传递者', () => {
    const starvingDefinition = { ...createDefinition('starving'), name: '缺养细胞', style: 'orbit' as const, canTransfer: false, canSplit: false, nutrientRate: 10 }
    const carrierDefinition = { ...createDefinition('carrier'), name: '传递细胞', style: 'petal' as const, canTransfer: true }
    const world = createWorld([starvingDefinition, carrierDefinition], 'easy', undefined, random)
    const starving = spawnCell(world, starvingDefinition, 300, 300)
    const carrier = spawnCell(world, carrierDefinition, 310, 300)
    starving.nutrient = 0.1
    carrier.pending = makeSample(carrier, [0], [0])
    world.cells = [starving, carrier]
    stepWorld(world, random)
    expect(starving.life).toBe(0)
    expect(carrier.lifetimeReward).toBeLessThan(0)
  })

  it('生产、分裂与杀伤结果反馈给对应能力节点', () => {
    const producerDefinition = { ...createDefinition('producer'), canProduce: true }
    const world = createWorld([producerDefinition], 'easy', undefined, random)
    const producer = spawnCell(world, producerDefinition, 300, 300)
    producer.pending = makeSample(producer, [0], [0, 0, 0, 1])
    producer.actions = [0, 0, 0, 1]
    performAbilities(world, producer, producerDefinition, random, () => null)
    expect(producer.pending?.actionRewards?.[3]).toBeGreaterThan(0)

    const splitDefinition = { ...createDefinition('splitter'), canTransfer: false }
    const splitter = spawnCell(world, splitDefinition, 400, 300)
    splitter.pending = makeSample(splitter, [0], [0, 0, 0, 1])
    splitter.actions = [0, 0, 0, 1]
    splitter.cooldown = 0
    splitter.nutrient = 100
    world.cells = [producer, splitter]
    performAbilities(world, splitter, splitDefinition, random, () => null)
    expect(splitter.pending?.actionRewards?.[3]).toBeGreaterThan(0)

    const killerDefinition = { ...createDefinition('killer'), immunity: 'killer' as const, canTransfer: false, canSplit: false }
    const killer = spawnCell(world, killerDefinition, 500, 300)
    const healthyTarget = spawnCell(world, producerDefinition, 510, 300)
    killer.pending = makeSample(killer, [0], [0, 0, 0, 1])
    killer.actions = [0, 0, 0, 1]
    world.cells = [killer, healthyTarget]
    performAbilities(world, killer, killerDefinition, random, () => null)
    expect(killer.pending?.actionRewards?.[3]).toBe(-2)
    expect(healthyTarget.life).toBe(0)
  })

  it('清除病原体后奖励附近具备防御能力的非杀伤细胞', () => {
    const killerDefinition = { ...createDefinition('killer'), name: '杀伤细胞', style: 'orbit' as const, immunity: 'killer' as const, canTransfer: false, canSplit: false }
    const defenderDefinition = { ...createDefinition('defender'), name: '防御细胞', style: 'petal' as const, immunity: 'resistant' as const }
    const world = createWorld([killerDefinition, defenderDefinition], 'easy', undefined, random)
    const killer = spawnCell(world, killerDefinition, 300, 300)
    const pathogen = spawnCell(world, PATHOGEN, 310, 300)
    const defenders = Array.from({ length: 4 }, (_, index) => spawnCell(world, defenderDefinition, 320 + index * 3, 300))
    killer.pending = makeSample(killer, [0], [0, 0, 0, 1])
    killer.actions = [0, 0, 0, 1]
    world.cells = [killer, pathogen, ...defenders]
    performAbilities(world, killer, killerDefinition, random, () => null)
    expect(defenders.filter(cell => cell.deferredReward > 0)).toHaveLength(3)
    expect(killer.pending?.actionRewards?.[3]).toBe(3)
  })

  it('清除感染威胁奖励杀伤者并惩罚被清除感染策略', () => {
    const killerDefinition = { ...createDefinition('killer'), immunity: 'killer' as const, canTransfer: false, canSplit: false }
    const world = createWorld([killerDefinition], 'easy', undefined, random)
    const killer = spawnCell(world, killerDefinition, 300, 300)
    const infected = spawnCell(world, createDefinition('host'), 310, 300)
    infected.infected = true
    killer.pending = makeSample(killer, [0], [0, 0, 0, 1])
    killer.actions = [0, 0, 0, 1]
    world.cells = [killer, infected]
    performAbilities(world, killer, killerDefinition, random, () => null)
    expect(killer.pending?.actionRewards?.[3]).toBe(3)
    expect(infected.lifetimeReward).toBe(-2)
  })

  it('感染者使用独立网络，接触感染后宿主寿命有随机偏移', () => {
    const definition = createDefinition('host')
    const world = createWorld([definition], 'easy', undefined, random, PATHOGEN, LIMITS.batch, INFECTED_DEFINITION)
    const host = spawnCell(world, definition, 300, 300)
    const pathogen = spawnCell(world, PATHOGEN, 300, 300)
    world.cells = [host, pathogen]
    stepWorld(world, () => 0.25)
    expect(host.infected).toBe(true)
    expect(world.models[INFECTED]).toBeDefined()
    expect(host.life).toBeCloseTo(INFECTED_DEFINITION.lifespan * 0.95 - LIMITS.dt)
  })

  it('感染宿主寿命耗尽仍未传播时受到终止惩罚', () => {
    const definition = createDefinition('host')
    const world = createWorld([definition], 'easy', undefined, random)
    const infected = spawnCell(world, definition, 300, 300)
    infected.infected = true
    infected.life = LIMITS.dt / 2
    world.cells = [infected]
    stepWorld(world, random)
    expect(infected.lifetimeReward).toBeLessThanOrEqual(-2)
  })

  it('感染宿主只允许调整基础参数，策略能力与网络结构保持固定', () => {
    const custom = { ...INFECTED_DEFINITION, canTransfer: true, immunity: 'killer' as const, hiddenLayers: [32] }
    const world = createWorld([createDefinition('host')], 'easy', undefined, random, PATHOGEN, LIMITS.batch, custom)
    expect(world.infectedDefinition.hiddenLayers).toEqual(INFECTED_DEFINITION.hiddenLayers)
    expect(world.infectedDefinition.canTransfer).toBe(false)
    expect(world.infectedDefinition.immunity).toBe('resistant')
    expect(world.models[INFECTED].shape).toEqual(networkShape(INFECTED_DEFINITION))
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

  it('往返保留病原体外观和训练批次设置', () => {
    const pathogen = { ...PATHOGEN, color: '#123456', style: 'star' as const, speedMin: 20, speedMax: 40 }
    const world = createWorld([createDefinition('test')], 'normal', undefined, random, pathogen, 1024)
    const restored = importExperiment(exportExperiment(world))
    expect(restored.pathogenDefinition.color).toBe('#123456')
    expect(restored.pathogenDefinition.style).toBe('star')
    expect(restored.trainingBatchSize).toBe(1024)
    expect(restored.pathogenDefinition.canSplit).toBe(false)
  })

  it('旧版实验清单缺少新字段时使用默认病原体和训练批次', () => {
    const world = createWorld([createDefinition('test')], 'easy', undefined, random)
    const files = unzipSync(exportExperiment(world))
    const manifest = JSON.parse(strFromU8(files['experiment.json'])) as Record<string, unknown>
    delete manifest.pathogen
    delete manifest.trainingBatchSize
    files['experiment.json'] = strToU8(JSON.stringify(manifest))
    const restored = importExperiment(zipSync(files))
    expect(restored.pathogenDefinition.color).toBe(PATHOGEN.color)
    expect(restored.trainingBatchSize).toBe(LIMITS.batch)
  })

  it('缺少感染者定义和策略权重的旧存档会生成默认策略', () => {
    const world = createWorld([createDefinition('test')], 'easy', undefined, random)
    const files = unzipSync(exportExperiment(world))
    const manifest = JSON.parse(strFromU8(files['experiment.json'])) as Record<string, unknown>
    delete manifest.infectedDefinition
    delete files['weights/2.json']
    files['experiment.json'] = strToU8(JSON.stringify(manifest))
    const restored = importExperiment(zipSync(files))
    expect(restored.infectedDefinition).toEqual(INFECTED_DEFINITION)
    expect(restored.models[INFECTED]).toBeDefined()
    expect(restored.models[INFECTED].generation).toBe(restored.models.test.generation)
  })
})
