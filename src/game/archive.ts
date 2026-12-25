import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate'
import { z } from 'zod'
import { definitionErrors, definitionSchema, INFECTED_DEFINITION, infectedSettingsSchema, isTrainingBatchSize, networkShape, PATHOGEN, pathogenSettingsSchema } from './definitions'
import { MAX_TRAINING_HISTORY } from './network'
import type { Experiment, Network, TrainingBatchSize, World } from './types'

const finite = z.number().finite()
export const networkSchema = z.object({
  shape: z.array(z.number().int().min(1).max(128)).min(3).max(6),
  layers: z.array(z.object({ weights: z.array(z.array(finite).max(128)).max(128), biases: z.array(finite).max(128) })).max(5),
  generation: z.number().int().nonnegative().max(1e9),
  history: z.array(z.object({ generation: z.number().int().nonnegative(), before: finite.nonnegative().nullable().optional(), active: z.number().int().nonnegative().optional(), loss: finite.nonnegative().nullable(), samples: z.number().int().nonnegative() })).max(MAX_TRAINING_HISTORY),
})

const manifestSchema = z.object({
  version: z.literal(2), definitions: z.array(definitionSchema).min(1).max(6), difficulty: z.enum(['easy', 'normal', 'hard']),
  pathogen: pathogenSettingsSchema,
  infectedDefinition: infectedSettingsSchema,
  trainingBatchSize: z.number().refine(isTrainingBatchSize),
  progress: z.object({
    round: z.number().int().min(1), roundTime: finite.nonnegative(), time: finite.nonnegative(),
    stats: z.object({ born: finite.nonnegative(), infected: finite.nonnegative(), killed: finite.nonnegative(), deaths: finite.nonnegative(), reward: finite }),
    samples: z.array(z.object({
      typeId: z.string().min(1), inputs: z.array(finite).max(128), actions: z.array(z.number().int().min(0).max(1)).max(128),
      actionRewards: z.array(finite).max(128).optional(), reward: finite,
    })).max(32_768),
  }),
})

export function modelMatches(model: Network, shape: number[]): boolean {
  return JSON.stringify(model.shape) === JSON.stringify(shape) && model.layers.length === shape.length - 1
    && model.layers.every((layer, i) => layer.weights.length === shape[i + 1] && layer.biases.length === shape[i + 1]
      && layer.weights.every(row => row.length === shape[i]))
}

export function exportExperiment(world: World): Uint8Array {
  const files: Record<string, Uint8Array> = {
    'experiment.json': strToU8(JSON.stringify({
      version: 2, definitions: world.definitions, difficulty: world.difficulty,
      pathogen: pathogenSettingsSchema.parse(world.pathogenDefinition), infectedDefinition: infectedSettingsSchema.parse(world.infectedDefinition),
      trainingBatchSize: world.trainingBatchSize,
      progress: {
        round: world.round, roundTime: world.roundTime, time: world.time, stats: world.stats,
        samples: [...world.trainingSamples, ...world.samples],
      },
    })),
  }
  ;[...world.definitions, world.pathogenDefinition, world.infectedDefinition].forEach((d, index) => {
    files[`weights/${index}.json`] = strToU8(JSON.stringify(world.models[d.id]))
  })
  return zipSync(files, { level: 6 })
}

export function importExperiment(bytes: Uint8Array): Experiment {
  if (bytes.byteLength > 32_000_000) throw new Error('存档不能超过 32 MB')
  let total = 0
  const files = unzipSync(bytes, { filter: file => {
    total += file.originalSize
    if (total > 80_000_000) throw new Error('存档解压后超过 80 MB')
    return file.name === 'experiment.json' || /^weights\/[0-7]\.json$/.test(file.name)
  } })
  if (!files['experiment.json']) throw new Error('存档缺少实验配置')
  const manifest = manifestSchema.parse(JSON.parse(strFromU8(files['experiment.json'])))
  const errors = definitionErrors(manifest.definitions)
  if (errors.length) throw new Error(errors.join('，'))
  const pathogenDefinition = { ...PATHOGEN, ...manifest.pathogen }
  const infectedDefinition = { ...INFECTED_DEFINITION, ...manifest.infectedDefinition }
  const trainingBatchSize = manifest.trainingBatchSize as TrainingBatchSize
  const models: Record<string, Network> = {}
  for (const [index, d] of [...manifest.definitions, pathogenDefinition, infectedDefinition].entries()) {
    const content = files[`weights/${index}.json`]
    if (!content) throw new Error(`存档缺少 ${d.name} 的模型`)
    const model = networkSchema.parse(JSON.parse(strFromU8(content)))
    if (!modelMatches(model, networkShape(d))) throw new Error(`${d.name} 的网络形状不匹配`)
    models[d.id] = model
  }
  for (const sample of manifest.progress.samples) {
    const shape = models[sample.typeId]?.shape
    if (!shape || sample.inputs.length !== shape[0] || sample.actions.length !== shape[shape.length - 1]
      || (sample.actionRewards && sample.actionRewards.length !== sample.actions.length)) {
      throw new Error('训练样本与策略不匹配')
    }
  }
  return { ...manifest, infectedDefinition, pathogenDefinition, trainingBatchSize, models }
}
