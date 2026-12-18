import { networkShape } from './definitions'
import type { CellDefinition, DenseLayer, Network, Sample } from './types'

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

// 伯努利策略梯度。奖励决定已执行动作的概率增减，误差通过全部隐藏层反传。
function gradients(model: Network, sample: Sample): { layers: DenseLayer[]; loss: number } {
  const activations = forward(model, sample.inputs)
  const outputs = activations[activations.length - 1]
  const rewards = outputs.map((_, index) => Math.max(-4, Math.min(4,
    sample.reward + (sample.actionRewards?.[index] ?? 0))))
  let delta = outputs.map((p, i) => (p - sample.actions[i]) * rewards[i] / outputs.length)
  const layers: DenseLayer[] = Array(model.layers.length)
  for (let layer = model.layers.length - 1; layer >= 0; layer--) {
    layers[layer] = { weights: delta.map(d => activations[layer].map(a => d * a)), biases: [...delta] }
    if (layer > 0) {
      delta = activations[layer].map((a, j) => {
        const error = model.layers[layer].weights.reduce((sum, row, k) => sum + row[j] * delta[k], 0)
        return error * (1 - a * a)
      })
    }
  }
  const loss = -outputs.reduce((sum, p, i) =>
    sum + rewards[i] * Math.log(Math.max(1e-7, sample.actions[i] ? p : 1 - p)), 0) / outputs.length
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
    let loss = 0
    // 小批量重复四次，使用训练副本，主线程旧模型在此期间完全不变。
    for (let epoch = 0; epoch < 4; epoch++) {
      for (const sample of batch) {
        const result = gradients(model, sample)
        applyGradient(model, result.layers)
        if (epoch === 3) loss += result.loss
      }
    }
    model.generation++
    model.history.push({ generation: model.generation, loss: batch.length ? loss / batch.length : null, samples: batch.length })
    model.history = model.history.slice(-100)
  }
  return next
}
