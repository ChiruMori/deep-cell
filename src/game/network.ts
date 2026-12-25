import { networkShape } from './definitions'
import type { CellDefinition, DenseLayer, Network, Sample } from './types'

/** 网络模型保留的最近训练代数，训练、存档校验和检查器必须共用这个上限。 */
export const MAX_TRAINING_HISTORY = 1000
export const TRAINING_EXPLORATION_FLOOR = 0.08
const LEARNING_RATE = 0.012
const TARGET_SCALE = 0.32
const TRAINING_EPOCHS = 4

export function actionProbability(probability: number, trainingEnabled: boolean): number {
  if (!trainingEnabled) return probability
  return Math.max(TRAINING_EXPLORATION_FLOOR, Math.min(1 - TRAINING_EXPLORATION_FLOOR, probability))
}

/**
 * 训练期只把环境方向作为有限的采样提示，模型输出始终保留主要权重。
 * 观察模式不使用提示，避免画布掩盖模型真正学到的策略。
 */
export function guidedActionProbability(probability: number, guidance: number, trainingEnabled: boolean): number {
  const bounded = actionProbability(probability, trainingEnabled)
  if (!trainingEnabled || Math.abs(guidance) < 0.05) return bounded
  const strength = Math.min(0.65, Math.abs(guidance) * 0.65)
  const target = guidance > 0 ? 1 : 0
  return actionProbability(bounded * (1 - strength) + target * strength, true)
}

export function createNetwork(definition: CellDefinition, random = Math.random): Network {
  const shape = networkShape(definition)
  const layers = shape.slice(1).map((size, index) => ({
    weights: Array.from({ length: size }, () => Array.from({ length: shape[index] },
      () => (random() * 2 - 1) * Math.sqrt(6 / (shape[index] + size)))),
    biases: Array(size).fill(0) as number[],
  }))
  return { shape, layers, generation: 0, history: [] }
}

export function forward(model: Network, inputs: number[]): number[][] {
  const activations = [inputs]
  model.layers.forEach((layer, index) => {
    const previous = activations[index]
    const isOutput = index === model.layers.length - 1
    activations.push(layer.weights.map((weights, node) => {
      const sum = weights.reduce((total, weight, i) => total + weight * (previous[i] ?? 0), layer.biases[node])
      return isOutput ? 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, sum)))) : Math.tanh(sum)
    }))
  })
  return activations
}

type TrainingTargets = { values: number[][]; active: boolean[][]; activeCount: number }

function outputAdvantages(batch: Sample[], outputCount: number): number[][] {
  return Array.from({ length: outputCount }, (_, outputIndex) => {
    const outcomes = batch.map(sample => sample.reward + (sample.actionRewards?.[outputIndex] ?? 0))
    const baseline = outcomes.reduce((sum, value) => sum + value, 0) / outcomes.length
    const variance = outcomes.reduce((sum, value) => sum + (value - baseline) ** 2, 0) / outcomes.length
    if (variance < 1e-9) return outcomes.map(() => 0)
    const scale = Math.sqrt(variance)
    return outcomes.map(value => Math.max(-2, Math.min(2, (value - baseline) / scale)))
  })
}

function buildTargets(batch: Sample[], outputCount: number): TrainingTargets {
  const advantages = outputAdvantages(batch, outputCount)
  const values = batch.map((sample, sampleIndex) => Array.from({ length: outputCount }, (_, outputIndex) => {
    const advantage = advantages[outputIndex][sampleIndex]
    const action = sample.actions[outputIndex] ? 1 : 0
    return clamp(0.5 + (action ? 1 : -1) * TARGET_SCALE * advantage, 0.05, 0.95)
  }))
  const active = batch.map((_, sampleIndex) => Array.from({ length: outputCount }, (_, outputIndex) =>
    advantages[outputIndex][sampleIndex] !== 0))
  return { values, active, activeCount: active.flat().filter(Boolean).length }
}

function gradientForSample(model: Network, sample: Sample, targets: number[], active: boolean[]): DenseLayer[] {
  const activations = forward(model, sample.inputs)
  const outputs = activations[activations.length - 1]
  let delta = outputs.map((probability, index) => active[index] ? probability - targets[index] : 0)
  const layers: DenseLayer[] = Array(model.layers.length)
  for (let layer = model.layers.length - 1; layer >= 0; layer--) {
    layers[layer] = {
      weights: delta.map(value => activations[layer].map(input => clampGradient(value * input))),
      biases: delta.map(clampGradient),
    }
    if (layer > 0) {
      delta = activations[layer].map((activation, node) => {
        const error = model.layers[layer].weights.reduce((sum, row, output) => sum + row[node] * delta[output], 0)
        return error * (1 - activation * activation)
      })
    }
  }
  return layers
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value))
}

function clampGradient(value: number): number {
  return clamp(value, -1, 1)
}

function applyGradient(model: Network, gradient: DenseLayer[]): void {
  model.layers.forEach((layer, layerIndex) => {
    layer.weights.forEach((row, output) => row.forEach((_, input) => {
      row[input] -= LEARNING_RATE * gradient[layerIndex].weights[output][input]
    }))
    layer.biases.forEach((_, output) => { layer.biases[output] -= LEARNING_RATE * gradient[layerIndex].biases[output] })
  })
}

function binaryCrossEntropy(probability: number, target: number): number {
  const clipped = clamp(probability, 1e-7, 1 - 1e-7)
  return -target * Math.log(clipped) - (1 - target) * Math.log(1 - clipped)
}

function behaviorLoss(model: Network, batch: Sample[], targets: TrainingTargets): number {
  if (!targets.activeCount) return 0
  let total = 0
  batch.forEach((sample, sampleIndex) => {
    const outputs = forward(model, sample.inputs)[model.layers.length]
    outputs.forEach((probability, outputIndex) => {
      if (targets.active[sampleIndex][outputIndex]) total += binaryCrossEntropy(probability, targets.values[sampleIndex][outputIndex])
    })
  })
  return Math.max(0, total / targets.activeCount)
}

export function trainNetworks(models: Record<string, Network>, samples: Sample[]): Record<string, Network> {
  const next = structuredClone(models)
  for (const [id, model] of Object.entries(next)) {
    const batch = samples.filter(sample => sample.typeId === id)
    if (!batch.length) continue
    const targets = buildTargets(batch, model.shape[model.shape.length - 1])
    for (let epoch = 0; epoch < TRAINING_EPOCHS; epoch++) {
      batch.forEach((sample, sampleIndex) => {
        applyGradient(model, gradientForSample(model, sample, targets.values[sampleIndex], targets.active[sampleIndex]))
      })
    }
    model.generation++
    model.history.push({ generation: model.generation, loss: behaviorLoss(model, batch, targets), samples: batch.length })
    model.history = model.history.slice(-MAX_TRAINING_HISTORY)
  }
  return next
}
