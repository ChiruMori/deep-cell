import { describe, expect, it } from 'vitest'
import { defaultDefinitions, LIMITS, PATHOGEN } from '../src/game/definitions'
import { performAbilities, resolveAntibodies } from '../src/game/abilities'
import { collect, distance, kill, makeAntibody, makeSample, reward, rewardAction } from '../src/game/mechanics'
import { movementActionRewards, observe } from '../src/game/perception'
import { createWorld, resolveCollisions, spawnCell, stepWorld } from '../src/game/world'

const random = () => 0.5

function setup() {
  const world = createWorld(defaultDefinitions(), 'easy', undefined, random)
  const cell = spawnCell(world, world.definitions[2], 300, 300, random)
  world.cells = [cell]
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

  it('B 释放时预判横移目标，飞行方向固定，跨边界命中后停止目标移动', () => {
    const { world, cell } = setup()
    cell.x = 970
    const target = spawnCell(world, PATHOGEN, 30, 300, random)
    target.vy = 34
    world.cells.push(target)
    act(world, cell, 0, 1)
    const antibody = world.antibodies[0]
    expect(antibody.vy).toBeGreaterThan(0)
    const direction = antibody.vy / antibody.vx
    for (let i = 0; i < 12 && target.antibodyBound === 0; i++) {
      target.y += target.vy * LIMITS.dt
      resolveAntibodies(world)
      expect(antibody.vy / antibody.vx).toBeCloseTo(direction)
    }
    expect(target.antibodyBound).toBeGreaterThan(0)
    expect(target.vy).toBe(0)
    expect(world.metrics.roles['immune-b'].hits).toBe(1)
  })

  it('两个 B 不对同一飞行中的拦截目标齐射，错过后可重新瞄准', () => {
    const { world, cell } = setup()
    const partner = spawnCell(world, world.definitions[2], 305, 320, random)
    const target = spawnCell(world, PATHOGEN, 360, 300, random)
    world.cells.push(partner, target)
    act(world, cell, 0, 1)
    act(world, partner, 0, 1)
    expect(world.antibodies).toHaveLength(1)
    expect(partner.nutrient).toBe(70)
    target.y += 100
    for (let i = 0; i < 15; i++) resolveAntibodies(world)
    target.y -= 100
    act(world, partner, 0, 1)
    expect(world.antibodies).toHaveLength(2)
  })

  it('静止抗体可被跨边界推动', () => {
    const { world, cell } = setup()
    cell.x = LIMITS.width - 1
    const entity = makeAntibody(world, cell, null)
    entity.x = 0
    world.antibodies = [entity]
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

function act(world: ReturnType<typeof createWorld>, cell: ReturnType<typeof spawnCell>, ...abilities: number[]) {
  cell.actions = [1, 0, ...abilities]
  cell.pending = makeSample(cell, [], cell.actions)
  performAbilities(world, cell, cell.infected ? world.infectedDefinition : cell.typeId === PATHOGEN.id
    ? PATHOGEN : world.definitions.find(item => item.id === cell.typeId)!, random)
}

describe('资源循环与能力反馈', () => {
  it('寿命耗尽也会收集当前样本并计入死亡反馈', () => {
    const { world, cell } = setup()
    cell.life = 0.01
    cell.pending = makeSample(cell, [0], [0, 0, 1])
    rewardAction(world, cell, 2, 1)
    world.cells = [cell]
    stepWorld(world, random)
    expect(world.stats.deaths).toBeGreaterThan(0)
    expect(world.samples.some(sample => sample.typeId === cell.typeId)).toBe(true)
  })
  it('无需求时只补库，直供按缺口扣减，不能给病菌、宿主或满储备者', () => {
    const { world, cell } = setup()
    const producer = spawnCell(world, world.definitions[0], 325, 300, random)
    const infected = spawnCell(world, world.definitions[3], 330, 300, random)
    infected.infected = true
    infected.nutrient = 1
    const pathogen = spawnCell(world, PATHOGEN, 335, 300, random)
    cell.nutrient = 120
    world.cells.push(producer, infected, pathogen)
    act(world, producer, 1, 0)
    expect(producer.nutrient).toBe(100)
    expect(producer.pending!.actionRewards![2]).toBeLessThan(0)
    cell.nutrient = 90
    act(world, producer, 1, 0)
    expect(cell.nutrient).toBeGreaterThan(90)
    expect(cell.nutrient).toBeLessThanOrEqual(120)
    expect(producer.nutrient + cell.nutrient).toBeCloseTo(190)
    expect(producer.pending!.actionRewards![2]).toBeGreaterThan(0)
    world.trainingBatchSize = 0
    producer.decisionTime = 1
    const before = producer.nutrient
    stepWorld(world, random)
    expect(producer.nutrient).toBeCloseTo(before + world.definitions[0].productionRate * LIMITS.dt)
  })

  it('组合能力在同一次决策内不会重复填充同一个缺口或扣掉未送出的养料', () => {
    const { world, cell } = setup()
    const d = world.definitions[0]
    d.canCarry = true
    const source = spawnCell(world, d, 330, 300, random)
    world.cells.push(source)
    source.cargo = 40
    cell.nutrient = 90
    act(world, source, 1, 1, 0)
    expect(cell.nutrient).toBe(120)
    expect(source.nutrient + source.cargo).toBe(110)
    expect(source.pending!.actionRewards![3]).toBe(0)
  })

  it('库存过低时先攒够一批再装载，危急免疫细胞可优先获救', () => {
    const { world, cell } = setup()
    const source = spawnCell(world, world.definitions[0], 325, 300, random)
    const carrier = spawnCell(world, world.definitions[3], 340, 300, random)
    world.cells.push(source, carrier)
    source.nutrient = 28
    act(world, source, 1, 0)
    expect(source.nutrient).toBe(28)
    cell.nutrient = 2
    act(world, source, 1, 0)
    expect(source.nutrient).toBe(24)
    expect(cell.nutrient).toBe(6)
    expect(carrier.cargo).toBe(0)
  })

  it('运输者跨边界装货，独立于生存储备，走到急需者身边才能交付', () => {
    const { world, cell } = setup()
    const producer = spawnCell(world, world.definitions[0], 990, 300, random)
    const carrier = spawnCell(world, world.definitions[3], 12, 300, random)
    const t = spawnCell(world, world.definitions[1], 335, 300, random)
    t.nutrient = 5
    world.cells.push(producer, carrier, t)
    expect(observe(world, carrier).direction.x).toBeLessThan(0)
    act(world, producer, 1, 0)
    const cargo = carrier.cargo
    expect(cargo).toBeGreaterThan(0)
    expect(cargo + producer.nutrient).toBeCloseTo(100)
    act(world, carrier, 1)
    expect(carrier.cargo).toBe(cargo)
    carrier.x = 210
    expect(observe(world, carrier).direction.x).toBeGreaterThan(0)
    carrier.x = 320
    act(world, carrier, 0)
    expect(t.nutrient).toBe(5)
    expect(carrier.pending!.actionRewards![2]).toBeLessThan(0)
    act(world, carrier, 1)
    expect(t.nutrient).toBeGreaterThan(5)
    expect(carrier.cargo + t.nutrient).toBeCloseTo(cargo + 5)
    expect(carrier.nutrient).toBe(90)
    expect(carrier.pending!.actionRewards![2]).toBeGreaterThan(0)
    expect(cell.nutrient).toBe(70)
  })

  it('免疫分裂要保留生存储备，分裂扣成本，子代重置冷却且不复制货物', () => {
    const { world, cell } = setup()
    const d = world.definitions[2]
    cell.cooldown = 0
    cell.nutrient = d.splitCost + d.nutrientRate * 45
    act(world, cell, 1, 0)
    expect(world.cells).toHaveLength(1)
    cell.nutrient = 120
    act(world, cell, 1, 0)
    expect(world.cells).toHaveLength(2)
    expect(world.cells[1].cooldown).toBeGreaterThan(0)
    expect(world.cells[1].cargo).toBe(0)
    expect(cell.nutrient + world.cells[1].nutrient).toBeCloseTo(120 - d.splitCost)
  })

  it('抗体在结算时仅训练来源的释放动作，过期不会重复收样', () => {
    const { world, cell } = setup()
    const target = spawnCell(world, PATHOGEN, 350, 300, random)
    world.cells.push(target)
    act(world, cell, 0, 1, 1)
    const sample = cell.pending!
    sample.actionRewards![4] = 0.5
    collect(world, cell)
    expect(world.samples).not.toContain(sample)
    world.antibodies[0].life = 0.01
    world.cells = []
    resolveAntibodies(world)
    resolveAntibodies(world)
    expect(world.samples).toEqual([sample])
    expect(sample.actionRewards![3]).toBeLessThan(-0.4)
    expect(sample.actionRewards![4]).toBe(0.5)
    expect(sample.actionRewards![2]).toBe(0)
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

  it('训练批次期间不把模拟反馈暂存到下一批样本', () => {
    const { world, cell } = setup()
    world.training = true
    reward(world, cell, 1)
    rewardAction(world, cell, 0, 0.5)
    expect(cell.deferredReward).toBe(0)
    expect(cell.pending).toBeNull()
  })

  it('同一扇区有友军遮挡也能感知威胁，运输者和病菌均有避险方向', () => {
    const { world, cell } = setup()
    const carrier = spawnCell(world, world.definitions[3], 280, 300, random)
    const pathogen = spawnCell(world, PATHOGEN, 320, 300, random)
    world.cells.push(carrier)
    const before = observe(world, carrier).inputs
    world.cells.push(pathogen)
    expect(observe(world, carrier).inputs).not.toEqual(before)
    expect(observe(world, carrier).direction.x).toBeLessThan(0)
    expect(observe(world, pathogen).direction.x).toBeGreaterThan(0)
    expect(observe(world, cell).direction.x).toBeGreaterThan(0)
    world.cells = [carrier, pathogen]
    expect(observe(world, pathogen).direction.x).toBeLessThan(0)
    carrier.x = 700
    expect(observe(world, pathogen).direction).toEqual({ x: 0, y: 0 })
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
    expect(movementActionRewards({ x: 1, y: -1 }, [1, 0])).toEqual([1, 1])
    expect(movementActionRewards({ x: -1, y: 1 }, [1, 0])).toEqual([-1, -1])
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
    performAbilities(world, source, bCell, random)
    expect(world.antibodies).toHaveLength(1)
    expect(source.nutrient).toBe(80 - bCell.antibodyCost)
    expect(source.abilityCooldown).toBe(LIMITS.antibodyCooldown)
    performAbilities(world, source, bCell, random)
    expect(world.antibodies).toHaveLength(1)
    expect(source.nutrient).toBe(80 - bCell.antibodyCost)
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
    pathogen.life = 1
    world.cells = [source, pathogen]
    performAbilities(world, source, tCell, random)
    expect(pathogen.life).toBe(0)
    expect(source.pending?.actionRewards?.[2]).toBeGreaterThan(0)
  })
})



describe('免疫协作与主动感染', () => {
  it('T 跳过更近的友军，优先清除被标记的宿主，避免误杀', () => {
    const { world, cell } = setup()
    const t = spawnCell(world, world.definitions[1], 275, 300, random)
    const host = spawnCell(world, world.definitions[0], 350, 300, random)
    host.infected = true
    host.life = world.infectedDefinition.lifespan
    world.cells.push(t, host)
    act(world, t, 0, 1)
    expect(world.stats.killed).toBe(0)
    expect(t.nutrient).toBe(70)
    act(world, cell, 0, 1)
    for (let i = 0; i < 16; i++) resolveAntibodies(world)
    expect(host.antibodyBound).toBeGreaterThan(0)
    act(world, t, 0, 1)
    expect(host.life).toBeGreaterThan(0)
    const partner = spawnCell(world, world.definitions[1], 280, 300, random)
    world.cells.push(partner)
    act(world, partner, 0, 1)
    expect(world.metrics.roles['immune-t'].assists).toBe(1)
    expect(host.life).toBe(0)
    expect(cell.life).toBeGreaterThan(0)
    expect(world.stats.killed).toBe(1)
    expect(t.pending!.actionRewards![3]).toBeGreaterThan(0)
    expect(world.effects.filter(effect => effect.kind === 'death')).toHaveLength(1)
    kill(world, host, 'killed')
    expect(world.stats.deaths).toBe(1)
  })

  it('病菌不能靠接触被动感染，主动感染后收集成功样本并清空宿主货物', () => {
    const { world } = setup()
    const carrier = spawnCell(world, world.definitions[3], 300, 300, random)
    carrier.cargo = 32
    const pathogen = spawnCell(world, PATHOGEN, 315, 300, random)
    world.cells = [carrier, pathogen]
    world.trainingBatchSize = 0
    carrier.decisionTime = pathogen.decisionTime = 1
    stepWorld(world, random)
    expect(carrier.infected).toBe(false)
    world.trainingBatchSize = 256
    act(world, pathogen, 1)
    expect(carrier.infected).toBe(true)
    expect(carrier.cargo).toBe(0)
    expect(pathogen.life).toBe(0)
    expect(world.samples.find(s => s.typeId === PATHOGEN.id)?.actionRewards![2]).toBeGreaterThan(0)
    expect(world.effects).toHaveLength(0)
  })

  it('困难开局的外缘病菌仍位于无菌区外，每种默认细胞的输入输出长度与模型匹配', () => {
    let seed = 42
    const rng = () => ((seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296)
    const world = createWorld(defaultDefinitions(), 'hard', undefined, rng)
    const pathogens = world.cells.filter(c => c.typeId === PATHOGEN.id)
    expect(pathogens).toHaveLength(LIMITS.initialPathogens)
    expect(pathogens.every(c => distance(c, world.safeZone) > world.safeZone.radius)).toBe(true)
    expect(pathogens.some(c => distance(c, world.safeZone) < world.safeZone.radius + 17)).toBe(true)
    for (const cell of world.cells) {
      const { inputs, options } = observe(world, cell)
      expect(inputs).toHaveLength(world.models[cell.typeId].shape[0])
      expect(options.length + 3).toBe(world.models[cell.typeId].shape.at(-1))
    }
  })

  it('宿主养料不足时不能释放，达到类型上限后不能继续分裂', () => {
    const { world, cell } = setup()
    world.difficulty = 'hard'
    cell.infected = true
    cell.nutrient = LIMITS.hostSpawnCost
    cell.cooldown = 0
    const ally = spawnCell(world, world.definitions[0], 330, 300, random)
    world.cells.push(ally)
    act(world, cell, 1)
    expect(world.cells).toHaveLength(2)
    ally.cooldown = 0
    for (let i = 1; i < 12; i++) world.cells.push(spawnCell(world, world.definitions[0], 350, 300, random))
    act(world, ally, 0, 1)
    expect(world.stats.born).toBe(0)
  })

  it('普通和困难宿主不自动复制，释放需要可见易感者、动作、冷却和养料', () => {
    const { world, cell } = setup()
    world.difficulty = 'hard'
    world.trainingBatchSize = 0
    cell.infected = true
    cell.infectedTime = 6.99
    cell.cooldown = 0
    cell.decisionTime = 1
    stepWorld(world, random)
    act(world, cell, 1)
    expect(world.cells).toHaveLength(1)
    const target = spawnCell(world, world.definitions[0], 350, 300, random)
    world.cells.push(target)
    act(world, cell, 0)
    cell.antibodyBound = 1
    act(world, cell, 1)
    cell.antibodyBound = 0
    world.difficulty = 'easy'
    act(world, cell, 1)
    expect(world.cells).toHaveLength(2)
    world.difficulty = 'normal'
    const before = cell.nutrient
    act(world, cell, 1)
    act(world, cell, 1)
    expect(world.cells).toHaveLength(3)
    expect(cell.nutrient).toBeLessThan(before)
  })
})
