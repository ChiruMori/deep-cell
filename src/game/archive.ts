import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate'
import { z } from 'zod'
import { definitionErrors, definitionSchema, INFECTED_DEFINITION, infectedSettingsSchema, isTrainingBatchSize, LIMITS, networkShape, PATHOGEN, pathogenSettingsSchema } from './definitions'
import { INFECTED } from './types'
import { createNetwork } from './network'
import type { Experiment, Network, TrainingBatchSize, World } from './types'

const finite = z.number().finite()
export const networkSchema = z.object({
  shape: z.array(z.number().int().min(1).max(128)).min(3).max(6),
  layers: z.array(z.object({ weights: z.array(z.array(finite).max(128)).max(128), biases: z.array(finite).max(128) })).max(5),
  generation: z.number().int().nonnegative().max(1e9),
  history: z.array(z.object({ generation: z.number().int().nonnegative(), loss: finite.nullable(), samples: z.number().int().nonnegative() })).max(100),
})

const manifestSchema = z.object({
  version: z.literal(1), definitions: z.array(definitionSchema).min(1).max(6), difficulty: z.enum(['easy', 'normal', 'hard']),
  pathogen: pathogenSettingsSchema.optional(),
  infectedDefinition: infectedSettingsSchema.optional(),
  trainingBatchSize: z.number().refine(isTrainingBatchSize).optional(),
})

export function modelMatches(model: Network, shape: number[]): boolean {
  return JSON.stringify(model.shape) === JSON.stringify(shape) && model.layers.length === shape.length - 1
    && model.layers.every((layer, i) => layer.weights.length === shape[i + 1] && layer.biases.length === shape[i + 1]
      && layer.weights.every(row => row.length === shape[i]))
}

export function exportExperiment(world: World): Uint8Array {
  const files: Record<string, Uint8Array> = {
    'experiment.json': strToU8(JSON.stringify({
      version: 1, definitions: world.definitions, difficulty: world.difficulty,
      pathogen: pathogenSettingsSchema.parse(world.pathogenDefinition), infectedDefinition: infectedSettingsSchema.parse(world.infectedDefinition),
      trainingBatchSize: world.trainingBatchSize,
    })),
  }
  ;[...world.definitions, world.pathogenDefinition, world.infectedDefinition].forEach((d, index) => {
    files[`weights/${index}.json`] = strToU8(JSON.stringify(world.models[d.id]))
  })
  return zipSync(files, { level: 6 })
}

export function importExperiment(bytes: Uint8Array): Experiment {
  if (bytes.byteLength > 5_000_000) throw new Error('存档不能超过 5 MB')
  let total = 0
  const files = unzipSync(bytes, { filter: file => {
    total += file.originalSize
    if (total > 10_000_000) throw new Error('存档解压后过大')
    return file.name === 'experiment.json' || /^weights\/[0-7]\.json$/.test(file.name)
  } })
  if (!files['experiment.json']) throw new Error('存档缺少实验配置')
  const manifest = manifestSchema.parse(JSON.parse(strFromU8(files['experiment.json'])))
  const errors = definitionErrors(manifest.definitions)
  if (errors.length) throw new Error(errors.join('，'))
  const pathogenDefinition = { ...PATHOGEN, ...manifest.pathogen }
  const infectedDefinition = { ...INFECTED_DEFINITION, ...manifest.infectedDefinition }
  const trainingBatchSize = (manifest.trainingBatchSize ?? LIMITS.batch) as TrainingBatchSize
  const models: Record<string, Network> = {}
  for (const [index, d] of [...manifest.definitions, pathogenDefinition].entries()) {
    const content = files[`weights/${index}.json`]
    if (!content) throw new Error(`存档缺少 ${d.name} 的模型`)
    const model = networkSchema.parse(JSON.parse(strFromU8(content)))
    if (!modelMatches(model, networkShape(d))) throw new Error(`${d.name} 的网络形状不匹配`)
    models[d.id] = model
  }
  if (new Set(Object.values(models).map(model => model.generation)).size !== 1) throw new Error('模型代数不一致')
  const infectedContent = files[`weights/${manifest.definitions.length + 1}.json`]
  if (infectedContent) {
    const model = networkSchema.parse(JSON.parse(strFromU8(infectedContent)))
    if (!modelMatches(model, networkShape(infectedDefinition))) throw new Error('感染者的网络形状不匹配')
    models[INFECTED] = model
  } else {
    models[INFECTED] = createNetwork(infectedDefinition)
    const generation = Math.min(...Object.values(models).map(model => model.generation))
    models[INFECTED].generation = generation
  }
  if (new Set(Object.values(models).map(model => model.generation)).size !== 1) throw new Error('模型代数不一致')
  return { ...manifest, infectedDefinition, pathogenDefinition, trainingBatchSize, models }
}
