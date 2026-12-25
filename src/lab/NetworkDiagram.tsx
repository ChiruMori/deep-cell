import type { Network } from '../game/types'

export function NetworkDiagram({ model, inputs, outputs }: { model: Network; inputs: string[]; outputs: string[] }) {
  const width = 360
  const height = 190
  const layers = model.shape.map((size, layerIndex) => {
    const count = Math.min(size, layerIndex === 0 || layerIndex === model.shape.length - 1 ? 6 : 8)
    return Array.from({ length: count }, (_, index) => ({
      x: 24 + layerIndex * (width - 48) / (model.shape.length - 1),
      y: (index + 1) * height / (count + 1),
      index: count === 1 ? 0 : Math.round(index * (size - 1) / (count - 1)),
    }))
  })
  const weight = (layer: number, from: number, to: number) => model.layers[layer]?.weights[to]?.[from] ?? 0
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="network-diagram" aria-label="神经网络权重图">
      {layers.slice(0, -1).flatMap((layer, index) => layer.flatMap(node => layers[index + 1].map(next => {
        const value = weight(index, node.index, next.index)
        return <line key={`${index}-${node.index}-${next.index}`} x1={node.x} y1={node.y} x2={next.x} y2={next.y} stroke={value >= 0 ? '#90caa0' : '#d68991'} strokeOpacity={0.2 + Math.min(.6, Math.abs(value) * .2)} strokeWidth={0.45 + Math.min(2.3, Math.abs(value) * .6)} />
      })))}
      {layers.map((layer, index) => layer.map((node, i) => <g key={`${index}-${i}`}><circle cx={node.x} cy={node.y} r="5" fill={index === 0 ? '#e0b674' : index === layers.length - 1 ? '#81bda1' : '#7799a0'} /><title>{index === 0 ? inputs[node.index] ?? `输入 ${node.index + 1}` : index === layers.length - 1 ? outputs[node.index] ?? `输出 ${node.index + 1}` : `第 ${index} 层节点 ${node.index + 1}`}</title></g>))}
    </svg>
  )
}
