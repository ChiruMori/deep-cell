import { describe, expect, it } from 'vitest'
import { defaultDefinitions, INFECTED_DEFINITION, LIMITS, PATHOGEN } from '../src/game/definitions'
import { performAbilities, resolveAntibodies } from '../src/game/abilities'
import { absorbNearestNutrient, distance, makeAntibody, makeNutrient, makeSample, movementActionRewards, movementGuidance, reward, rewardAction, sense } from '../src/game/mechanics'
import { createWorld, resolveCollisions, spawnCell, stepWorld } from '../src/game/world'

const random = () => 0.5

function setup() {
  const world = createWorld(defaultDefinitions(), 'easy', undefined, random)
  const cell = spawnCell(world, world.definitions[2], 300, 300, random)
  world.cells = [cell]
  world.nutrients = []
  cell.vx = 20
  return { world, cell }
}

describe('静止的抗体与实体推动', () => {
  it('抗体在细胞前方生成，经过多步不会自主移动，寿命继续消耗', () => {
    const { world, cell } = setup()
    const antibody = makeAntibody(world, cell, null)
    world.antibodies = [antibody]
    expect(antibody.x).toBeGreaterThan(cell.x)
    expect(distance(antibody, cell)).toBeGreaterThan(world.definitions[2].radius)
    expect([antibody.vx, antibody.vy]).toEqual([0, 0])
    const { x, y, life } = antibody
    for (let index = 0; index < 10; index++) resolveAntibodies(world)
    expect([antibody.x, antibody.y]).toEqual([x, y])
    expect(antibody.life).toBeCloseTo(life - LIMITS.dt * 10)
    antibody.life = LIMITS.dt / 2
    resolveAntibodies(world)
    expect(world.antibodies).toHaveLength(0)
  })

  it.each(['养料', '抗体'])('%s可以被跨边界的细胞推动，推动后不会自行滑动', kind => {
    const { world, cell } = setup()
    cell.x = LIMITS.width - 1
    const entity = kind === '养料' ? makeNutrient(world, 0, cell.y) : makeAntibody(world, cell, null)
    entity.x = 0
    if ('carriedBy' in entity) world.nutrients = [entity]
    else world.antibodies = [entity]
    resolveCollisions(world)
    expect(entity.x).toBeGreaterThan(0)
    expect(entity.x).toBeLessThan(LIMITS.width)
    expect(distance(cell, entity)).toBeGreaterThanOrEqual(world.definitions[2].radius + 2)
    expect([entity.vx, entity.vy]).toEqual([0, 0])
    const { x, y } = entity
    cell.x = 500
    resolveCollisions(world)
    resolveAntibodies(world)
    expect([entity.x, entity.y]).toEqual([x, y])
  })

  it('携带中的养料不参与推动', () => {
    const { world, cell } = setup()
    const nutrient = makeNutrient(world, cell.x, cell.y)
    nutrient.carriedBy = cell.id
    world.nutrients = [nutrient]
    resolveCollisions(world)
    expect([nutrient.x, nutrient.y]).toEqual([cell.x, cell.y])
  })

  it.each([false, true])('运动中的敌对目标接触抗体即被限制，宿主状态为 %s', infected => {
    const { world, cell } = setup()
    const antibody = makeAntibody(world, cell, null)
    antibody.x = 500
    world.antibodies = [antibody]
    const target = spawnCell(world, PATHOGEN, 510, 300, random)
    target.infected = infected
    target.vx = -40
    target.decisionTime = 1
    world.cells.push(target)
    world.trainingBatchSize = 0
    stepWorld(world, random)
    expect(target.antibodyBound).toBeGreaterThan(0)
    expect(world.antibodies).toHaveLength(0)
  })
})

describe('养料方向感知', () => {
  it.each(['普通细胞', '病菌', '宿主'])('%s能够在原有输入数量内感知跨边界养料', role => {
    const { world } = setup()
    const definition = role === '病菌' ? PATHOGEN : role === '宿主' ? INFECTED_DEFINITION : world.definitions[0]
    const cell = spawnCell(world, definition, LIMITS.width - 5, 300, random)
    cell.infected = role === '宿主'
    cell.vx = 10
    world.cells = [cell]
    world.nutrients = [makeNutrient(world, 5, 300)]
    const inputs = sense(world, cell, definition)
    expect(inputs).toHaveLength(5 + definition.visionDirections)
    expect(inputs[5]).toBeCloseTo(0.125 * (1 - 10 / definition.vision))
    expect(inputs.slice(6).every(value => value === 0)).toBe(true)
  })

  it('同方向的细胞与养料统一按距离选择，忽略携带和超出视野的养料', () => {
    const { world, cell } = setup()
    const definition = world.definitions[2]
    const pathogen = spawnCell(world, PATHOGEN, 320, 300, random)
    const nutrient = makeNutrient(world, 310, 300)
    world.cells.push(pathogen)
    world.nutrients = [nutrient]
    expect(sense(world, cell, definition)[5]).toBeGreaterThan(0)
    nutrient.x = 330
    expect(sense(world, cell, definition)[5]).toBeLessThan(0)
    nutrient.x = 310
    nutrient.carriedBy = cell.id
    expect(sense(world, cell, definition)[5]).toBeLessThan(0)
    world.cells = [cell]
    expect(sense(world, cell, definition).slice(5).every(value => value === 0)).toBe(true)
    nutrient.carriedBy = null
    nutrient.x = cell.x + definition.vision + 1
    expect(sense(world, cell, definition).slice(5).every(value => value === 0)).toBe(true)
  })
})

describe('养料自动吸收阈值', () => {
  it('养料半径为 4，缺口大于 50 时接触即可吸收，病菌同样适用', () => {
    const { world, cell } = setup()
    expect(LIMITS.nutrientRadius).toBe(4)
    cell.nutrient = 70
    const nutrient = makeNutrient(world, cell.x + world.definitions[2].radius + 4, cell.y)
    world.nutrients = [nutrient]
    expect(absorbNearestNutrient(world, cell)).toBe(false)
    expect(cell.nutrient).toBe(70)
    cell.nutrient = 69
    expect(absorbNearestNutrient(world, cell)).toBe(true)
    expect(cell.nutrient).toBe(119)

    const pathogen = spawnCell(world, PATHOGEN, 500, 300, random)
    pathogen.nutrient = 0
    const pathogenFood = makeNutrient(world, pathogen.x, pathogen.y)
    world.cells = [pathogen]
    world.nutrients = [pathogenFood]
    stepWorld(world, random)
    expect(pathogen.life).toBeGreaterThan(0)
    expect(pathogen.nutrient).toBe(50)
  })

  it('移动后首次接触养料会在当前步自动吸收', () => {
    const { world, cell } = setup()
    cell.nutrient = 49
    cell.vx = 40
    cell.x = 300
    const nutrient = makeNutrient(world, 302, cell.y)
    world.nutrients = [nutrient]
    world.trainingBatchSize = 0
    stepWorld(world, random)
    expect(cell.nutrient).toBeGreaterThan(49)
    expect(world.nutrients).toHaveLength(0)
  })
})

describe('资源循环与能力反馈', () => {
  it('寿命耗尽也会收集当前样本并计入死亡反馈', () => {
    const { world, cell } = setup()
    cell.life = 0.01
    cell.pending = makeSample(cell, [0], [0, 0, 1])
    world.cells = [cell]
    stepWorld(world, random)
    expect(world.stats.deaths).toBeGreaterThan(0)
    expect(world.samples.some(sample => sample.typeId === cell.typeId)).toBe(true)
  })
  it('生产者不消耗养料，会按自身生产速度积累储备并支出外部生产成本', () => {
    const producer = defaultDefinitions()[0]
    const world = createWorld([producer], 'easy', undefined, random)
    const cell = spawnCell(world, producer, 300, 300, random)
    cell.nutrient = 20
    world.cells = [cell]
    world.nutrients = []
    stepWorld(world, random)
    expect(cell.nutrient).toBeGreaterThan(20)
    expect(cell.life).toBeGreaterThan(0)
    world.nutrients = [makeNutrient(world, cell.x, cell.y)]
    expect(absorbNearestNutrient(world, cell)).toBe(false)

    cell.nutrient = 100
    world.nutrients = []
    cell.pending = makeSample(cell, [0], [0, 0, 1, 0])
    cell.actions = [0, 0, 1, 0]
    performAbilities(world, cell, producer, random, () => null)
    expect(cell.nutrient).toBe(50)
    expect(world.nutrients).toHaveLength(1)
    expect(cell.pending?.actionRewards?.[2]).toBeLessThan(0)
  })

  it('吸收养料产生小额生存奖励，抗体释放先扣成本且过期未命中受罚', () => {
    const { world, cell } = setup()
    cell.nutrient = 0
    cell.pending = makeSample(cell, [0], [0, 0, 1])
    world.nutrients = [makeNutrient(world, cell.x, cell.y)]
    expect(absorbNearestNutrient(world, cell)).toBe(true)
    expect(cell.pending?.reward).toBeGreaterThan(0)

    const antibody = { ...world.definitions[2], canSplit: false }
    cell.nutrient = 50
    cell.actions = [0, 0, 1]
    cell.pending = makeSample(cell, [0], [0, 0, 1])
    performAbilities(world, cell, antibody, random, () => null)
    expect(cell.pending?.actionRewards?.[2]).toBeLessThan(0)
    expect(world.antibodies).toHaveLength(0)
    const expired = makeAntibody(world, cell, cell.pending)
    expired.life = LIMITS.dt / 2
    world.antibodies = [expired]
    resolveAntibodies(world)
    expect(cell.pending?.reward).toBeLessThan(0)
  })

  it('来源细胞死亡后，抗体过期结果仍会保留到后续样本', () => {
    const { world, cell } = setup()
    const sample = makeSample(cell, [0], [0, 0, 1])
    const antibody = makeAntibody(world, cell, sample)
    antibody.life = LIMITS.dt / 2
    world.antibodies = [antibody]
    world.cells = []
    world.samples = []
    resolveAntibodies(world)
    expect(world.samples).toHaveLength(1)
    expect(world.samples[0].reward).toBeLessThan(0)
  })

  it('运输者持续携带不产生重复奖励，放置到缺养友方附近才获得主要奖励', () => {
    const definitions = defaultDefinitions()
    const world = createWorld(definitions, 'easy', undefined, random)
    const carrier = spawnCell(world, definitions[3], 300, 300, random)
    carrier.nutrient = 70
    carrier.nutrient = 0
    const needy = spawnCell(world, definitions[1], 320, 300, random)
    needy.nutrient = 0
    const nutrient = makeNutrient(world, carrier.x, carrier.y)
    world.cells = [carrier, needy]
    world.nutrients = [nutrient]
    carrier.pending = makeSample(carrier, [0], [0, 0, 1, 0])
    carrier.actions = [0, 0, 1, 0]
    performAbilities(world, carrier, definitions[3], random, () => null)
    expect(carrier.carriedNutrient).toBe(true)
    const pickupReward = carrier.pending?.actionRewards?.[2] ?? 0
    world.cells = [carrier]
    performAbilities(world, carrier, definitions[3], random, () => null)
    expect(carrier.carriedNutrient).toBe(true)
    expect(carrier.pending?.actionRewards?.[2]).toBe(pickupReward)
    world.cells = [carrier, needy]
    performAbilities(world, carrier, definitions[3], random, () => null)
    expect(carrier.carriedNutrient).toBe(false)
    expect(needy.nutrient).toBe(50)
    expect(carrier.pending?.actionRewards?.[2]).toBeGreaterThan(pickupReward)
  })
})

describe('角色导航和运动样本', () => {
  it('训练开启时种群过少、种类过少或普通细胞全灭会立即开始新轮，关闭训练则保留当前轮', () => {
    const definitions = defaultDefinitions()
    const smallWorld = createWorld(definitions, 'easy', undefined, random)
    smallWorld.cells = smallWorld.cells.slice(0, 9)
    const round = smallWorld.round
    stepWorld(smallWorld, random)
    expect(smallWorld.round).toBe(round + 1)

    const kindWorld = createWorld(definitions, 'easy', undefined, random)
    kindWorld.cells = kindWorld.cells.filter(cell => cell.typeId === definitions[0].id || cell.typeId === PATHOGEN.id)
    const kindRound = kindWorld.round
    stepWorld(kindWorld, random)
    expect(kindWorld.round).toBe(kindRound + 1)

    const disabledWorld = createWorld([definitions[0]], 'easy', undefined, random, PATHOGEN, 0)
    disabledWorld.cells = disabledWorld.cells.slice(0, 3)
    const disabledRound = disabledWorld.round
    stepWorld(disabledWorld, random)
    expect(disabledWorld.round).toBe(disabledRound)
  })

  it('养料交付会把生产来源的有效生产动作记为结果反馈', () => {
    const definitions = defaultDefinitions()
    const world = createWorld(definitions, 'easy', undefined, random)
    const producer = spawnCell(world, definitions[0], 300, 300, random)
    producer.nutrient = 100
    const producerSample = makeSample(producer, [0], [0, 0, 1, 0])
    producer.pending = producerSample
    producer.actions = [0, 0, 1, 0]
    const carrier = spawnCell(world, definitions[3], 300, 300, random)
    const receiver = spawnCell(world, definitions[1], 320, 300, random)
    receiver.nutrient = 0
    world.cells = [producer, carrier, receiver]
    performAbilities(world, producer, definitions[0], random, () => null)
    world.samples = [producerSample]
    carrier.pending = makeSample(carrier, [0], [0, 0, 1])
    carrier.actions = [0, 0, 1]
    performAbilities(world, carrier, definitions[3], random, () => null)
    performAbilities(world, carrier, definitions[3], random, () => null)
    expect(receiver.nutrient).toBe(50)
    expect(producerSample.actionRewards?.[2]).toBeGreaterThan(0)
  })

  it('训练批次期间不把模拟反馈暂存到下一批样本', () => {
    const { world, cell } = setup()
    world.training = true
    reward(world, cell, 1)
    rewardAction(world, cell, 0, 0.5)
    expect(cell.deferredReward).toBe(0)
    expect(cell.pending).toBeNull()
  })

  it('免疫T趋向病菌，病菌趋向易感细胞，普通细胞趋向养料并远离威胁', () => {
    const { world } = setup()
    const killerDefinition = { ...world.definitions[1], canSplit: false }
    const immune = spawnCell(world, killerDefinition, 300, 300, random)
    const pathogen = spawnCell(world, PATHOGEN, 330, 300, random)
    world.cells = [immune, pathogen]
    expect(movementGuidance(world, immune).x).toBeGreaterThan(0)
    const antibodyCell = spawnCell(world, world.definitions[2], 300, 300, random)
    world.cells = [antibodyCell, pathogen]
    expect(movementGuidance(world, antibodyCell).x).toBeGreaterThan(0)
    const susceptible = spawnCell(world, { ...world.definitions[0], immunity: 'susceptible' }, 270, 300, random)
    world.cells.push(susceptible)
    expect(movementGuidance(world, pathogen).x).toBeLessThan(0)
    const host = spawnCell(world, world.definitions[0], 300, 300, random)
    host.infected = true
    const hostTarget = spawnCell(world, { ...world.definitions[0], immunity: 'susceptible' }, 340, 300, random)
    world.cells = [host, hostTarget]
    expect(movementGuidance(world, host).x).toBeGreaterThan(0)

    const ordinaryDefinition = { ...world.definitions[0], canProduce: false, immunity: 'susceptible' as const }
    const ordinary = spawnCell(world, ordinaryDefinition, 300, 300, random)
    const threat = spawnCell(world, PATHOGEN, 330, 300, random)
    const food = makeNutrient(world, 280, 300)
    world.cells = [ordinary, threat]
    world.nutrients = [food]
    const guidance = movementGuidance(world, ordinary)
    expect(guidance.x).toBeLessThan(0)
  })

  it('运输者根据携带状态切换目标，生产者靠近缺养友方', () => {
    const definitions = defaultDefinitions()
    const world = createWorld(definitions, 'easy', undefined, random)
    const carrier = spawnCell(world, definitions[3], 300, 300, random)
    carrier.nutrient = 0
    const hungry = spawnCell(world, definitions[0], 350, 300, random)
    hungry.nutrient = 0
    const food = makeNutrient(world, 260, 300)
    world.cells = [carrier, hungry]
    world.nutrients = [food]
    expect(movementGuidance(world, carrier).x).toBeLessThan(0)
    carrier.carriedNutrient = true
    expect(movementGuidance(world, carrier).x).toBeGreaterThan(0)
    const producer = spawnCell(world, definitions[0], 300, 300, random)
    world.cells = [producer, hungry]
    expect(movementGuidance(world, producer).x).toBeGreaterThan(0)
  })

  it('移动动作采样决定真实运动方向，且逐轴获得匹配或不匹配反馈', () => {
    const definition = { ...defaultDefinitions()[1], canKill: false, canSplit: false, canAntibody: false }
    const world = createWorld([definition], 'easy', undefined, random)
    const cell = world.cells.find(item => item.typeId === definition.id)!
    cell.decisionTime = 0
    const model = world.models[definition.id]
    const outputLayer = model.layers.at(-1)!
    outputLayer.weights.forEach(row => row.fill(0))
    outputLayer.biases = [Math.log(9), Math.log(9)]
    stepWorld(world, random)
    expect(cell.pending?.actions.slice(0, 2)).toEqual([1, 1])
    expect(cell.vx).toBeGreaterThan(0)
    expect(cell.vy).toBeGreaterThan(0)
    expect(movementActionRewards({ x: 1, y: -1 }, [1, 0])).toEqual([0.04, 0.04])
    expect(movementActionRewards({ x: -1, y: 1 }, [1, 0])).toEqual([-0.04, -0.04])
    expect(movementActionRewards({ x: 0.1, y: 0 }, [1, 1])).toEqual([0, 0])
  })

  it('免疫B只对可命中的近距离威胁释放抗体，并受独立冷却限制', () => {
    const bCell = { ...defaultDefinitions()[2], canSplit: false }
    const world = createWorld([bCell], 'easy', undefined, random)
    const source = spawnCell(world, bCell, 300, 300, random)
    const pathogen = spawnCell(world, PATHOGEN, 315, 300, random)
    world.cells = [source, pathogen]
    source.vx = 20
    source.nutrient = 80
    source.actions = [0, 0, 1]
    source.pending = makeSample(source, [0], [0, 0, 1])
    performAbilities(world, source, bCell, random, () => null)
    expect(world.antibodies).toHaveLength(1)
    expect(source.nutrient).toBe(75)
    expect(source.abilityCooldown).toBe(LIMITS.antibodyCooldown)
    performAbilities(world, source, bCell, random, () => null)
    expect(world.antibodies).toHaveLength(1)
    expect(source.nutrient).toBe(75)
  })

  it('免疫T成功清除病原体时奖励对应清理动作', () => {
    const tCell = { ...defaultDefinitions()[1], canSplit: false }
    const world = createWorld([tCell], 'easy', undefined, random)
    const source = spawnCell(world, tCell, 300, 300, random)
    const pathogen = spawnCell(world, PATHOGEN, 320, 300, random)
    source.vx = 20
    source.nutrient = 50
    source.actions = [0, 0, 1]
    source.pending = makeSample(source, [0], [0, 0, 1])
    world.cells = [source, pathogen]
    performAbilities(world, source, tCell, random, () => null)
    expect(pathogen.life).toBe(0)
    expect(source.pending?.actionRewards?.[2]).toBeGreaterThan(0)
  })
})

