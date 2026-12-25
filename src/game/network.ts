import { networkShape } from './definitions'
import type { CellDefinition, DenseLayer, Network, Sample } from './types'

/** 网络模型保留的最近训练代数，训练、存档校验和检查器必须共用这个上限。 */
export const MAX_TRAINING_HISTORY = 1000
export const TRAINING_EXPLORATION_FLOOR = 0.08
const LEARNING_RATE = 0.025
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

type Target = { value: number; weight: number }
type Example = { sample: Sample; targets: (Target | null)[] }

// 正结果复现该动作，负结果改选另一项。没有动作证据时不生成 0.5 伪标签。
// 总奖励仅用于观察，不能用一次饥饿或存活决定所有能力的开关。
function buildExamples(batch: Sample[], outputCount: number) {
  let active = 0
  let weight = 0
  const examples = batch.map(sample => {
    const targets = Array.from({ length: outputCount }, (_, index) => {
      const feedback = sample.actionRewards?.[index] ?? 0
      if (!feedback) return null
      const importance = Math.min(2, Math.abs(feedback))
      active++
      weight += importance
      const action = sample.actions[index]
      return { value: feedback > 0 ? action : 1 - action, weight: importance }
    })
    return { sample, targets }
  }).filter(example => example.targets.some(Boolean))
  return { examples, active, weight }
}

function gradientForSample(model: Network, { sample, targets }: Example): DenseLayer[] {
  const activations = forward(model, sample.inputs)
  const outputs = activations[activations.length - 1]
  let delta = outputs.map((probability, index) => {
    const target = targets[index]
    return target ? target.weight * (probability - target.value) : 0
  })
  const layers: DenseLayer[] = Array(model.layers.length)
  for (let layer = model.layers.length - 1; layer >= 0; layer--) {
    layers[layer] = {
      // 与 forward 对缺位输入的补零规则一致，避免短样本让其余权重变成 NaN。
      weights: delta.map((value, node) => model.layers[layer].weights[node].map((_, input) =>
        clampGradient(value * (activations[layer][input] ?? 0)))),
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

function behaviorLoss(model: Network, { examples, weight }: ReturnType<typeof buildExamples>): number | null {
  if (!weight) return null
  let total = 0
  for (const { sample, targets } of examples) {
    const outputs = forward(model, sample.inputs)[model.layers.length]
    targets.forEach((target, index) => {
      if (target) total += target.weight * binaryCrossEntropy(outputs[index], target.value)
    })
  }
  return total / weight
}

export function trainNetworks(models: Record<string, Network>, samples: Sample[]): Record<string, Network> {
  const next = structuredClone(models)
  for (const [id, model] of Object.entries(next)) {
    const batch = samples.filter(sample => sample.typeId === id)
    if (!batch.length) continue
    const batchTargets = buildExamples(batch, model.shape[model.shape.length - 1])
    const before = behaviorLoss(model, batchTargets)
    for (let epoch = 0; epoch < TRAINING_EPOCHS; epoch++) {
      // 交替顺序，减少按时间收集样本时尾部场景对权重的偏置。
      for (const example of batchTargets.examples) applyGradient(model, gradientForSample(model, example))
      batchTargets.examples.reverse()
    }
    model.generation++
    model.history.push({ generation: model.generation, before, active: batchTargets.active,
      loss: behaviorLoss(model, batchTargets), samples: batch.length })
    model.history = model.history.slice(-MAX_TRAINING_HISTORY)
  }
  return next
}
