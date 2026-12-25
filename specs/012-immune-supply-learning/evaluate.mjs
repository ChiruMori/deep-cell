// 在仓库根目录运行 node specs/012-immune-supply-learning/evaluate.mjs 100
// 本地加载项目的 TS 模块。同步 Worker 只消除线程等待时间，批次选择、训练、结果校验仍走项目逻辑。
import { createServer } from 'vite'

const server = await createServer({
  configFile: false, server: { middlewareMode: true, watch: null, hmr: false },
  optimizeDeps: { noDiscovery: true },
})
const load = name => server.ssrLoadModule('/src/game/' + name + '.ts')
const { createWorld, stepWorld } = await load('world')
const { defaultDefinitions, PATHOGEN, LIMITS } = await load('definitions')
const { trainNetworks } = await load('network')
const { snapshot } = await load('diagnostics')
const { Trainer } = await load('trainer')
await server.close()

function seeded(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed / 4294967296
  }
}

function evaluate(models) {
  const totals = {}
  for (const seed of [101, 202, 303, 404, 505]) {
    const random = seeded(seed)
    const test = createWorld(defaultDefinitions(), 'hard', models, random, PATHOGEN, 0)
    for (let i = 0; i < 75 / LIMITS.dt; i++) stepWorld(test, random)
    for (const [role, counters] of Object.entries(test.metrics.roles)) {
      const total = totals[role] ??= {}
      for (const [key, value] of Object.entries(counters)) total[key] = (total[key] ?? 0) + value
    }
  }
  return totals
}

const random = seeded(42)
const world = createWorld(defaultDefinitions(), 'hard', undefined, random, PATHOGEN, 512)
const initial = world.models
const trainer = new Trainer(() => ({
  postMessage({ models, samples }) {
    this.onmessage({ data: { models: trainNetworks(models, samples) } })
  },
  terminate() {},
}), () => {})
const limit = Number(process.argv[2] ?? 100)
if (!Number.isInteger(limit) || limit < 1) throw Error('请指定正整数批次')
const print = data => console.log(JSON.stringify(data, (_, v) => typeof v === 'number' ? +v.toFixed(4) : v))
print({ batches: 0, observation: evaluate(world.models) })
let batches = 0
while (batches < limit) {
  stepWorld(world, random)
  const previous = world.models
  trainer.maybeTrain(world)
  if (world.time > (batches + 1) * 120) throw Error('批次未正常推进')
  if (previous === world.models) continue
  batches++
  if (batches === limit || [25, 100, 500].includes(batches)) {
    print({ batches, training: snapshot(world), observation: evaluate(world.models) })
  }
}
// 对手保持初始权重，再观察已训练玩家。避免将双方共同演化造成的差异归因给单方。
print({ batches, initialOpponents: evaluate({ ...world.models, pathogen: initial.pathogen, infected: initial.infected }) })
trainer.dispose()
