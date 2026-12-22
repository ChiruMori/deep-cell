import { networkShape } from './definitions'
import type { CellDefinition, DenseLayer, Network, Sample } from './types'

/** 网络模型保留的最近训练代数，训练、存档校验和检查器必须共用这个上限。 */
export const MAX_TRAINING_HISTORY = 1000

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
      const sum = weights.reduce((total, weight, i) => total + weight * previous[i], layer.biases[node])
      return isOutput ? 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, sum)))) : Math.tanh(sum)
    }))
  })
  return activations
}

function gradients(model: Network, sample: Sample, baseline: number[]): { layers: DenseLayer[]; loss: number } {
  const activations = forward(model, sample.inputs)
  const outputs = activations[activations.length - 1]
  const targets = outputs.map((_, index) => {
    const outcome = sample.reward + (sample.actionRewards?.[index] ?? 0)
    const advantage = Math.max(-1, Math.min(1, outcome - baseline[index]))
    const target = outputs[index] - (outputs[index] - sample.actions[index]) * advantage * 0.2
    return Math.max(0, Math.min(1, target))
  })
  let delta = outputs.map((p, i) => Math.max(-1, Math.min(1, p - targets[i])) / outputs.length)
  const layers: DenseLayer[] = Array(model.layers.length)
  for (let layer = model.layers.length - 1; layer >= 0; layer--) {
    layers[layer] = { weights: delta.map(d => activations[layer].map(a => Math.max(-1, Math.min(1, d * a)))), biases: [...delta] }
    if (layer > 0) {
      delta = activations[layer].map((a, j) => {
        const error = model.layers[layer].weights.reduce((sum, row, k) => sum + row[j] * delta[k], 0)
        return error * (1 - a * a)
      })
    }
  }
  const loss = outputs.reduce((sum, p, i) => {
    const probability = Math.max(1e-7, Math.min(1 - 1e-7, p))
    return sum - targets[i] * Math.log(probability) - (1 - targets[i]) * Math.log(1 - probability)
  }, 0) / outputs.length
  return { layers, loss }
}

function applyGradient(model: Network, gradient: DenseLayer[]): void {
  model.layers.forEach((layer, l) => {
    layer.weights.forEach((row, i) => row.forEach((_, j) => { row[j] -= 0.025 * gradient[l].weights[i][j] }))
    layer.biases.forEach((_, i) => { layer.biases[i] -= 0.025 * gradient[l].biases[i] })
  })
}

export function trainNetworks(models: Record<string, Network>, samples: Sample[]): Record<string, Network> {
  const next = structuredClone(models)
  for (const [id, model] of Object.entries(next)) {
    const batch = samples.filter(sample => sample.typeId === id)
    if (!batch.length) continue
    const baseline = Array.from({ length: model.shape[model.shape.length - 1] }, (_, outputIndex) =>
      batch.reduce((sum, sample) => sum + sample.reward + (sample.actionRewards?.[outputIndex] ?? 0), 0) / batch.length)
    let loss = 0
    // 用策略自身的批次均值消除不同角色的奖励尺度差异，BCE 保证 loss 可直接解释。
    for (let epoch = 0; epoch < 4; epoch++) {
      for (const sample of batch) {
        const result = gradients(model, sample, baseline)
        applyGradient(model, result.layers)
        if (epoch === 3) loss += result.loss
      }
    }
    model.generation++
    model.history.push({ generation: model.generation, loss: batch.length ? loss / batch.length : null, samples: batch.length })
    model.history = model.history.slice(-MAX_TRAINING_HISTORY)
  }
  return next
}
