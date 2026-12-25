import { describe, expect, it } from 'vitest'
import { performAbilities } from '../src/game/abilities'
import { defaultDefinitions, inputNames, LIMITS, outputNames, PATHOGEN } from '../src/game/definitions'
import { definitionOf, distance, makeSample } from '../src/game/mechanics'
import { canSplit, observe } from '../src/game/perception'
import type { Cell, Difficulty, World } from '../src/game/types'
import { createWorld, spawnCell, stepWorld } from '../src/game/world'

const fixed = () => 0.5

function scenario(difficulty: Difficulty = 'normal') {
  const world = createWorld(defaultDefinitions(), difficulty, undefined, fixed)
  world.cells = []
  function add(index: number, x: number) {
    const cell = spawnCell(world, world.definitions[index] ?? PATHOGEN, x, 300, fixed)
    world.cells.push(cell)
    return cell
  }
  return { world, add }
}

function act(world: World, cell: Cell, ...actions: string[]) {
  const d = definitionOf(world, cell)
  cell.actions = outputNames(d).map(name => Number(actions.includes(name)))
  cell.pending = makeSample(cell, observe(world, cell).inputs, cell.actions)
  performAbilities(world, cell, d, fixed)
}

describe('运输者接续', () => {
  it('默认运输者可以边配送边分裂，分裂只消耗生存储备，后代不复制货物', () => {
    const { world, add } = scenario()
    const carrier = add(3, 100)
    const t = add(1, 130)
    const d = world.definitions[3]
    carrier.cargo = 40
    carrier.cooldown = 0
    t.nutrient = 90
    expect(outputNames(d)).toContain('分裂')
    act(world, carrier, '配送养料', '分裂')
    const child = world.cells[2]
    expect(t.nutrient).toBe(120)
    expect(carrier.cargo).toBe(10)
    expect(child.cargo).toBe(0)
    expect(carrier.nutrient).toBe(child.nutrient)
    expect(carrier.nutrient + child.nutrient).toBeCloseTo(d.nutrientInitial - d.splitCost)
    expect(child.cooldown).toBe(d.cooldown)
    expect(canSplit(world, carrier, d)).toBe(false)
    expect(world.metrics.roles.transporter).toMatchObject({ deliveries: 1, splits: 1 })
  })

  it('空车缺养时先补生存储备，再装货，不能把货舱用作分裂储备', () => {
    const { world, add } = scenario()
    const carrier = add(3, 5)
    const producer = add(0, 990)
    carrier.nutrient = 12
    act(world, producer, '分配养料')
    expect(carrier.nutrient).toBe(52)
    expect(carrier.cargo).toBe(0)
    act(world, producer, '分配养料')
    expect(carrier.cargo).toBe(36)
    expect(producer.nutrient + carrier.cargo + carrier.nutrient).toBe(112)
    carrier.cooldown = 0
    expect(canSplit(world, carrier, world.definitions[3])).toBe(false)
  })

  it('带货的运输者缺养时会转向补给，储备足够时返回配送路线', () => {
    const { world, add } = scenario()
    const carrier = add(3, 100)
    add(1, 200).nutrient = 5
    add(0, 20)
    carrier.cargo = 32
    carrier.nutrient = 15
    expect(observe(world, carrier).direction.x).toBe(-1)
    carrier.nutrient = 80
    expect(observe(world, carrier).direction.x).toBe(1)
  })

  it('生产者减员时可积累分裂储备，仍能紧急直供', () => {
    const { world, add } = scenario()
    const producer = add(0, 100)
    const t = add(1, 130)
    producer.cooldown = 0
    producer.nutrient = 66
    act(world, producer, '分配养料')
    expect(producer.nutrient).toBe(66)
    t.nutrient = 5
    act(world, producer, '分配养料', '分裂')
    expect(producer.nutrient).toBe(26)
    expect(t.nutrient).toBe(45)
    expect(world.stats.born).toBe(0)
  })

  it('运输者满员时不能分裂，空位由有储备且主动选择分裂的个体填补', () => {
    const { world, add } = scenario()
    for (let i = 0; i < 16; i++) add(3, 20 * i)
    const carrier = world.cells[0]
    carrier.cooldown = 0
    act(world, carrier, '分裂')
    expect(world.stats.born).toBe(0)
    world.cells[1].infected = true
    act(world, carrier)
    expect(world.stats.born).toBe(0)
    act(world, carrier, '分裂')
    expect(world.stats.born).toBe(1)
  })
})

describe('持续对抗', () => {
  it.each(['easy', 'normal', 'hard'] as const)('%s 定期补充，普通和困难在外缘开局', level => {
    let seed = 22
    const rng = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296)
    const world = createWorld(defaultDefinitions(), level, undefined, rng, PATHOGEN, 0)
    const enemies = world.cells.filter(c => c.typeId === PATHOGEN.id)
    const edge = enemies.filter(c => Math.abs(distance(c, world.safeZone) - world.safeZone.radius - 16) < 0.1)
    if (level === 'easy') expect(edge).toHaveLength(0)
    else expect(edge.length).toBeGreaterThan(0)
    world.cells = []
    for (let i = 0; i < 12.1 / LIMITS.dt; i++) stepWorld(world, rng)
    expect(world.cells).toHaveLength(level === 'hard' ? 2 : 1)
    expect(world.cells.every(c => c.typeId === PATHOGEN.id)).toBe(true)
  })

  it.each([true, false])('普通攻击按寿命比例削减，冷却结束才可补击，宿主为 %s', infected => {
    const { world, add } = scenario()
    const t = add(1, 995)
    const target = add(infected ? 0 : -1, 15)
    target.infected = infected
    const life = definitionOf(world, target).lifespan
    target.life = life
    act(world, t, '攻击')
    const damage = life - target.life
    expect(damage).toBeCloseTo(life * LIMITS.strikeDamage)
    expect(target.life).toBeGreaterThan(0)
    expect(world.stats.killed).toBe(0)
    expect(world.effects.map(effect => effect.kind)).toEqual(['strike'])
    expect(t.pending?.actionRewards?.[3]).toBeGreaterThan(0)
    const remaining = t.nutrient
    act(world, t, '攻击')
    expect(t.nutrient).toBe(remaining)
    expect(target.life).toBeCloseTo(life - damage)
    world.trainingBatchSize = 0
    t.decisionTime = target.decisionTime = 5
    for (let i = 0; i < 2 / LIMITS.dt; i++) stepWorld(world, fixed)
    target.life = damage
    act(world, t, '攻击')
    expect(target.life).toBe(0)
    expect(world.metrics.roles['immune-t']).toMatchObject({ strikes: 2, kills: 1 })
    expect(world.stats.deaths).toBe(1)
  })

  it('抗体缩短限制时间和留场时间，标记扩大射程并增强攻击，仍受视野限制', () => {
    const { world, add } = scenario()
    const t = add(1, 100)
    const target = add(-1, 180)
    target.antibodyBound = LIMITS.antibodyLock
    expect(target.antibodyBound).toBeLessThan(5)
    expect(world.definitions[2].antibodyLifespan).toBeLessThan(8)
    world.definitions[1].vision = 60
    act(world, t, '攻击')
    expect(target.life).toBe(PATHOGEN.lifespan)
    world.definitions[1].vision = 110
    act(world, t, '攻击')
    expect(target.life).toBeGreaterThan(0)
    expect(target.life).toBeLessThan(PATHOGEN.lifespan * (1 - LIMITS.strikeDamage))
  })
})

describe('双向机动', () => {
  it('局部目标和危险方向同时保留，移动提示仍优先避险', () => {
    const { world, add } = scenario()
    const carrier = add(3, 100)
    const producer = add(0, 220)
    producer.vx = 10
    add(-1, 160)
    const { inputs, direction } = observe(world, carrier)
    const names = inputNames(world.definitions[3])
    expect(inputs[names.indexOf('目标横向')]).toBe(1)
    expect(inputs[names.indexOf('避险横向')]).toBe(-1)
    expect(inputs[names.indexOf('目标径向速度')]).toBeGreaterThan(0)
    expect(direction.x).toBe(-1)
    expect(outputNames(world.infectedDefinition).at(-1)).toBe('冲刺')
    expect(outputNames(PATHOGEN).at(-1)).toBe('冲刺')
  })

  function pursuit(range: number, dash = true) {
    const { world, add } = scenario()
    const carrier = add(3, 970)
    const producer = add(0, 970 + range)
    producer.decisionTime = 5
    // 稳定输出向右下移动，不触发其他动作。只保留两个相关个体，不触发自动换轮。
    world.definitions = [world.definitions[0], world.definitions[3]]
    for (let i = 0; i < 8; i++) {
      const idle = spawnCell(world, world.definitions[0], 420, 40 * i, fixed)
      idle.decisionTime = 5
      world.cells.push(idle)
    }
    const model = world.models.transporter
    model.layers.at(-1)!.biases = [20, 20, -20, -20, dash ? 20 : -20]
    return { world, carrier, producer }
  }

  it.each([true, false])('冲刺=%s 时，奖励来自下次决策前相对目标的位置，近处过冲没有收益', dash => {
    function score(range: number) {
      const { world, carrier, producer } = pursuit(range, dash)
      producer.y += range
      stepWorld(world, fixed)
      const sample = carrier.pending!
      const d = definitionOf(world, carrier)
      const speed = Math.hypot(carrier.vx, carrier.vy)
      expect(speed).toBeCloseTo(d.speedMax * (dash ? LIMITS.dashMultiplier : 1))
      expect(carrier.nutrient).toBeCloseTo(d.nutrientInitial - d.nutrientRate * LIMITS.dt - (dash ? LIMITS.dashCost : 0))
      expect(sample.actionRewards!.at(-1)).toBe(0)
      for (let i = 0; i < 10; i++) stepWorld(world, fixed)
      expect(world.samples.filter(s => s === sample)).toHaveLength(1)
      if (dash) {
        expect(carrier.dashCooldown).toBeGreaterThan(0)
        expect(world.metrics.roles.transporter.dashes).toBe(1)
      }
      return sample.actionRewards!.at(-1)! * (dash ? 1 : -1)
    }
    expect(score(90)).toBeGreaterThan(0)
    expect(score(20)).toBeLessThan(0)
  })

  it('相同初始距离下目标远离或靠近会改变冲刺收益', () => {
    function chase(velocity: number) {
      const { world, carrier, producer } = pursuit(39)
      producer.y += 39
      producer.vx = producer.vy = velocity
      stepWorld(world, fixed)
      const sample = carrier.pending!
      for (let i = 0; i < 10; i++) stepWorld(world, fixed)
      return sample.actionRewards!.at(-1)!
    }
    expect(chase(20)).toBeGreaterThan(0)
    expect(chase(-20)).toBeLessThan(0)
  })

  it('仅观察时病菌也能冲刺，养料不足不能透支，抗体中断移动', () => {
    const { world, add } = scenario()
    const pathogen = add(-1, 100)
    const target = add(0, 220)
    target.decisionTime = 5
    world.trainingBatchSize = 0
    world.models.pathogen.layers.at(-1)!.biases = [20, 20, -20, 20]
    pathogen.nutrient = LIMITS.dashCost
    stepWorld(world, fixed)
    expect(pathogen.dashCooldown).toBe(0)
    pathogen.decisionTime = 0
    pathogen.nutrient = 50
    stepWorld(world, fixed)
    expect(pathogen.dashCooldown).toBeGreaterThan(0)
    pathogen.antibodyBound = 1
    const { x, y } = pathogen
    stepWorld(world, fixed)
    expect([pathogen.x, pathogen.y]).toEqual([x, y])
    expect(pathogen.pending).toBeNull()
    expect(world.samples).toEqual([])
  })

  it('途中目标失效时不把机动结果归到新目标', () => {
    const { world, carrier, producer } = pursuit(100)
    stepWorld(world, fixed)
    const sample = carrier.pending!
    producer.infected = true
    for (let i = 0; i < 10; i++) stepWorld(world, fixed)
    expect(sample.actionRewards!.at(-1)).toBe(0)
  })
})

describe('低密度补充', () => {
  it('普通模式仅在对手稀少且存在易感者时额外补充一只，保持距离并等待其主动感染', () => {
    const { world, add } = scenario()
    const target = add(0, 690)
    target.decisionTime = 1
    world.trainingBatchSize = 0
    world.roundTime = 8.95
    stepWorld(world, fixed)
    expect(world.cells.filter(c => c.typeId === PATHOGEN.id)).toHaveLength(2)
    expect(world.cells.slice(1).every(c => distance(c, world.safeZone) > world.safeZone.radius
      && distance(c, target) > LIMITS.infectionRange)).toBe(true)
    expect(world.metrics.roles.pathogen.reinforcements).toBe(1)
    expect(world.stats.infected).toBe(0)
    stepWorld(world, fixed)
    expect(world.cells).toHaveLength(3)
    add(-1, 240)
    world.roundTime = 17.95
    stepWorld(world, fixed)
    expect(world.cells).toHaveLength(5)
    expect(world.metrics.roles.pathogen.reinforcements).toBe(1)
  })

  it('人口满员不增加病菌，简单模式只执行固定的定时补充', () => {
    const { world, add } = scenario('easy')
    add(0, 620)
    world.trainingBatchSize = 0
    world.roundTime = 8.95
    stepWorld(world, fixed)
    expect(world.cells).toHaveLength(2)
    world.difficulty = 'hard'
    while (world.cells.length < LIMITS.population) add(0, world.cells.length * 4).decisionTime = 1
    world.roundTime = 11.95
    stepWorld(world, fixed)
    expect(world.cells).toHaveLength(LIMITS.population)
  })
})

it('冲刺和释放冷却精确到步，不因浮点残差额外等待一次决策', () => {
  const { world, add } = scenario()
  const cell = add(3, 100)
  cell.dashCooldown = LIMITS.dashCooldown
  cell.cooldown = LIMITS.hostSpawnInterval
  cell.decisionTime = 10
  world.trainingBatchSize = 0
  for (let i = 0; i < LIMITS.dashCooldown / LIMITS.dt; i++) stepWorld(world, fixed)
  expect(cell.dashCooldown).toBe(0)
  for (let i = 0; i < (LIMITS.hostSpawnInterval - LIMITS.dashCooldown) / LIMITS.dt; i++) stepWorld(world, fixed)
  expect(cell.cooldown).toBe(0)
})
