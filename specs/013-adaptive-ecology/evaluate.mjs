// 在仓库根目录执行 node specs/013-adaptive-ecology/evaluate.mjs 300 normal
// 同步 Worker 消除等待时间。实际协调、更新和校验均走游戏代码。
import { createServer } from 'vite'

const batches = Number(process.argv[2] ?? 300)
const difficulty = process.argv[3] ?? 'normal'
const trainSeed = Number(process.argv[4] ?? 42)
if (!Number.isInteger(batches) || batches < 1 || !['easy', 'normal', 'hard'].includes(difficulty)) {
  throw Error('请指定正整数批次和有效难度')
}
const server = await createServer({
  configFile: false, server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
const load = name => server.ssrLoadModule('/src/game/' + name + '.ts')
const { createWorld, stepWorld } = await load('world')
const { defaultDefinitions, PATHOGEN, LIMITS, strategyId } = await load('definitions')
const { trainNetworks } = await load('network')
const { Trainer } = await load('trainer')
await server.close()

function seeded(seed) {
  return () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296)
}

const random = seeded(trainSeed)
const world = createWorld(defaultDefinitions(), difficulty, undefined, random, PATHOGEN, 512)
const initial = world.models
const training = {}
const trainer = new Trainer(() => ({
  postMessage({ models, samples }) {
    for (const sample of samples) {
      const totals = training[sample.typeId] ??= { samples: 0, effective: 0, signals: 0 }
      const signals = sample.actionRewards?.filter(Boolean).length ?? 0
      totals.samples++
      totals.effective += Number(signals > 0)
      totals.signals += signals
    }
    this.onmessage({ data: { models: trainNetworks(models, samples) } })
  },
  terminate() {},
}), () => {})

function observe(models, level) {
  const result = { at75: {}, at180: {}, carriers: [], lateDelivery: [], alive: {}, perSeed: [] }
  for (const seed of [101, 202, 303, 404, 505]) {
    const rng = seeded(seed)
    const test = createWorld(defaultDefinitions(), level, models, rng, PATHOGEN, 0)
    let delivered = 0
    for (let i = 1; i <= 180 / LIMITS.dt; i++) {
      stepWorld(test, rng)
      if (i === 75 / LIMITS.dt) aggregate(result.at75, test)
      if (i === 150 / LIMITS.dt) delivered = test.metrics.roles.transporter?.delivered ?? 0
    }
    aggregate(result.at180, test)
    const population = {}
    for (const role of Object.keys(models)) {
      const alive = test.cells.filter(cell => strategyId(cell) === role).length
      population[role] = alive
      result.alive[role] = (result.alive[role] ?? 0) + alive
      if (role === 'transporter') result.carriers.push(alive)
    }
    result.perSeed.push({ seed, population, infected: test.stats.infected, killed: test.stats.killed })
    result.lateDelivery.push((test.metrics.roles.transporter?.delivered ?? 0) - delivered)
  }
  return result
}

function aggregate(totals, test) {
  for (const [role, counters] of Object.entries(test.metrics.roles)) {
    const total = totals[role] ??= {}
    for (const [key, value] of Object.entries(counters)) total[key] = (total[key] ?? 0) + value
  }
}

const print = data => console.log(JSON.stringify(data, (_, v) => typeof v === 'number' ? +v.toFixed(4) : v))
let completed = 0
while (completed < batches) {
  stepWorld(world, random)
  const previous = world.models
  trainer.maybeTrain(world)
  if (world.time > (completed + 1) * 120) throw Error('批次未正常推进')
  if (previous !== world.models) completed++
}
trainer.dispose()
for (const [id, model] of Object.entries(world.models)) {
  training[id] = { ...training[id], gen: model.generation, loss: model.history.at(-1)?.loss }
}
print({ batches, difficulty, trainSeed, training, round: world.round, time: world.time })
print({ trained: observe(world.models, difficulty) })
if (!process.argv.includes('--trained-only')) {
  print({ initial: observe(initial, difficulty) })
  print({ initialEnemies: observe({ ...world.models, pathogen: initial.pathogen, infected: initial.infected }, difficulty) })
  for (const level of ['easy', 'normal', 'hard']) {
    if (level !== difficulty) print({ [level]: observe(world.models, level) })
  }
}
