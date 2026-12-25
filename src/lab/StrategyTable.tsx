import { strategyId } from '../game/definitions'
import type { World } from '../game/types'

export function StrategyTable({ world }: { world: World }) {
  const roles = [...world.definitions, world.pathogenDefinition, world.infectedDefinition]
  const queued = new Map<string, number>()
  for (const sample of world.samples) queued.set(sample.typeId, (queued.get(sample.typeId) ?? 0) + 1)
  return <table className="strategy-table" aria-label="策略训练明细">
    <thead><tr><th>策略</th><th>存活</th><th>训练代</th><th>待训练</th><th>上批样本</th><th>上批 BCE</th></tr></thead>
    <tbody>{roles.map(role => {
      const model = world.models[role.id]
      const last = model.history[model.history.length - 1]
      const alive = world.cells.filter(cell => strategyId(cell) === role.id).length
      return <tr key={role.id}>
        <th scope="row" title={role.name}><i style={{ backgroundColor: role.color }} />{role.name}</th>
        <td>{alive}</td><td>{model.generation}</td><td>{queued.get(role.id) ?? 0}</td>
        <td>{last?.samples ?? '—'}</td><td>{last?.loss?.toPrecision(3) ?? '—'}</td>
      </tr>
    })}</tbody>
  </table>
}
