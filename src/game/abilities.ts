import { LIMITS, strategyId } from './definitions'
import { count } from './diagnostics'
import { addEvent, collect, definitionOf, displacement, distance, enqueue, isEnemy, kill, makeAntibody,
  makeCell, reward, rewardAction, rewardSampleAction, wrapCoordinate } from './mechanics'
import { canSplit, opportunities } from './perception'
import { transfer } from './supply'
import type { Antibody, Cell, CellDefinition, World } from './types'

function split(world: World, cell: Cell, d: CellDefinition, random: () => number) {
  const angle = random() * Math.PI * 2
  const offset = d.radius * 2.2
  const child = makeCell(world, d, cell.x + Math.cos(angle) * offset, cell.y + Math.sin(angle) * offset, random)
  cell.nutrient = child.nutrient = (cell.nutrient - d.splitCost) / 2
  cell.cooldown = child.cooldown = d.cooldown
  world.cells.push(child)
  world.stats.born++
  count(world, d.id, 'splits')
}

function infect(world: World, source: Cell, target: Cell, random: () => number) {
  const previous = definitionOf(world, target)
  count(world, previous.id, 'infected')
  reward(world, target, -2)
  collect(world, target)
  target.infected = true
  target.infectedTime = 0
  target.life = world.infectedDefinition.lifespan * (0.9 + random() * 0.2)
  target.nutrient = Math.min(target.nutrient, world.infectedDefinition.nutrientCapacity)
  target.cooldown = LIMITS.hostIncubation
  target.strikeCooldown = target.abilityCooldown = target.dashCooldown = 0
  target.dashTrial = undefined
  target.cargo = target.decisionTime = target.vx = target.vy = target.deferredReward = 0
  target.inputs = []
  target.outputs = []
  target.actions = []
  // 先将结果记在感染动作上，再收集消失的病菌，避免把成功奖励丢到下一次决策。
  rewardAction(world, source, 2, 2)
  collect(world, source)
  source.life = 0
  world.stats.infected++
  count(world, source.typeId, 'infections')
  addEvent(world, `${previous.name} 被感染`)
}

function spawn(world: World, source: Cell, target: Cell, random: () => number) {
  const delta = displacement(source, target)
  const angle = Math.atan2(delta.y, delta.x)
  world.cells.push(makeCell(world, world.pathogenDefinition,
    source.x + Math.cos(angle) * 26, source.y + Math.sin(angle) * 26, random))
  source.nutrient -= LIMITS.hostSpawnCost
  source.cooldown = LIMITS.hostSpawnInterval
  rewardAction(world, source, 2, 1)
  count(world, strategyId(source), 'spawned')
}

function strike(world: World, cell: Cell, d: CellDefinition, target: Cell) {
  const marked = target.antibodyBound > 0
  const victim = definitionOf(world, target)
  // 按配置寿命扣除固定比例，避免按剩余寿命衰减导致无法补刀。
  const damage = victim.lifespan * (marked ? LIMITS.markedDamage : LIMITS.strikeDamage)
  cell.nutrient -= d.killCost
  cell.strikeCooldown = LIMITS.strikeCooldown
  count(world, d.id, 'strikes')
  if (target.life > damage) {
    target.life -= damage
    world.effects.push({ kind: 'strike', time: world.time, x: target.x, y: target.y, radius: victim.radius })
    return marked ? 0.9 : 0.6
  }
  kill(world, target, 'killed')
  count(world, d.id, 'kills')
  if (marked) count(world, d.id, 'assists')
  return marked ? 2 : 1.5
}

export function performAbilities(world: World, cell: Cell, d: CellDefinition, random: () => number,
  options = opportunities(world, cell, d)): void {
  if (cell.antibodyBound > 0 || cell.life <= 0) return
  options.forEach((option, offset) => {
    const index = offset + 2
    const enabled = Boolean(cell.actions[index])
    if (!option.target) {
      if (enabled) rewardAction(world, cell, index, -0.08)
      return
    }
    // 同一决策中补给、分裂和战斗都可能改变可用储备，执行时不能透支。
    if (option.kind === 'split' && !canSplit(world, cell, d)) return
    if (option.kind === 'kill' && (option.target.life <= 0 || cell.nutrient <= d.killCost)) return
    if (option.kind === 'antibody' && (option.target.life <= 0 || cell.nutrient <= d.antibodyCost)) return
    count(world, d.id, option.kind + 'Ready')
    if (!enabled) return rewardAction(world, cell, index, -0.75)
    switch (option.kind) {
      case 'supply':
      case 'deliver':
        return rewardAction(world, cell, index, transfer(world, cell, option.target, option.kind === 'supply'))
      case 'split':
        split(world, cell, d, random)
        return rewardAction(world, cell, index, 1)
      case 'kill':
        return rewardAction(world, cell, index, strike(world, cell, d, option.target))
      case 'antibody':
        cell.nutrient -= d.antibodyCost
        cell.abilityCooldown = LIMITS.antibodyCooldown
        world.antibodies.push(makeAntibody(world, cell, cell.pending, option.target, index))
        count(world, d.id, 'shots')
        return rewardAction(world, cell, index, -0.04)
      case 'infect': return infect(world, cell, option.target, random)
      case 'spawn': return spawn(world, cell, option.target, random)
    }
  })
}

export function resolveAntibodies(world: World): void {
  for (const antibody of world.antibodies) {
    antibody.life -= LIMITS.dt
    if (antibody.flight <= 0) continue
    const dt = Math.min(antibody.flight, LIMITS.dt)
    antibody.x = wrapCoordinate(antibody.x + antibody.vx * dt, LIMITS.width)
    antibody.y = wrapCoordinate(antibody.y + antibody.vy * dt, LIMITS.height)
    antibody.flight -= dt
    if (antibody.flight <= 0) antibody.vx = antibody.vy = 0
  }
  resolveAntibodyContacts(world)
}

export function resolveAntibodyContacts(world: World): void {
  for (const antibody of world.antibodies) {
    if (antibody.life <= 0) {
      settleAntibody(world, antibody, -0.4)
      continue
    }
    const target = world.cells.find(cell => cell.life > 0 && isEnemy(cell) && cell.antibodyBound <= 0
      && distance(cell, antibody) <= definitionOf(world, cell).radius + LIMITS.antibodyRadius)
    if (target) {
      target.dashTrial = undefined
      target.antibodyBound = LIMITS.antibodyLock
      target.vx = target.vy = 0
      target.decisionTime = 0
      reward(world, target, -0.8)
      settleAntibody(world, antibody, 1.5)
      antibody.life = 0
    }
  }
  world.antibodies = world.antibodies.filter(antibody => antibody.life > 0)
}

function settleAntibody(world: World, antibody: Antibody, amount: number) {
  const sample = antibody.sourceSample
  const source = world.cells.find(c => c.id === antibody.sourceCellId)
  count(world, antibody.sourceTypeId, amount > 0 ? 'hits' : 'misses')
  world.stats.reward += amount
  if (source) source.lifetimeReward += amount
  if (!sample || !world.trainingBatchSize) return
  // 按发射时记录的输出下标归因，不能把延迟命中算到同次冲刺上。
  if (antibody.sourceAction >= 0) rewardSampleAction(sample, antibody.sourceAction, amount)
  if (source?.pending !== sample) enqueue(world, sample)
}
