import { NetworkDiagram } from './NetworkDiagram'
import { inputNames, outputNames, PATHOGEN, strategyId } from '../game/definitions'
import { MAX_TRAINING_HISTORY } from '../game/network'
import type { Cell, TrainingPoint, World } from '../game/types'

export function Inspector({ world, cell }: { world: World | null; cell: Cell | null }) {
  if (!world || !cell) return <section className="right-panel panel-scroll"><header className="panel-title"><div><span className="eyebrow">细胞观察站</span><h2>个体检查器</h2></div></header><div className="empty-inspector"><div className="empty-orbit">◎</div><strong>选择一个细胞</strong><span>在画布上点击任意个体<br />检查状态、输入与神经网络</span><div className="inspect-hint"><span>Ⅰ</span><p>生命周期与养料<br /><span>实时观察个体状态</span></p></div><div className="inspect-hint"><span>Ⅱ</span><p>策略网络与权重<br /><span>查看全连接决策结构</span></p></div><div className="inspect-hint"><span>Ⅲ</span><p>训练世代与损失<br /><span>追踪策略学习轨迹</span></p></div></div></section>
  const definition = cell.infected ? world.infectedDefinition : cell.typeId === PATHOGEN.id ? world.pathogenDefinition : world.definitions.find(item => item.id === cell.typeId)!
  const model = world.models[strategyId(cell)]
  const inputs = inputNames(definition)
  const outputs = outputNames(definition)
  const latest = model.history[model.history.length - 1]
  const history = model.history.filter(point => point.loss !== null)
  return <section className="right-panel panel-scroll"><header className="panel-title"><div><span className="eyebrow">个体检查器 · #{cell.id.toString().padStart(4, '0')}</span><h2>细胞状态</h2></div><span className="live-dot" /></header>
    <div className="inspector-cell"><span className="large-cell" style={{ color: cell.infected ? '#ed8290' : definition.color }}>✳</span><div><strong>{definition.name}{cell.infected ? ' · 已感染' : ''}</strong><small>{cell.typeId === PATHOGEN.id ? '外源病原体 · 有限寿命' : `存活 ${cell.age.toFixed(0)} 秒`}</small></div></div>
    <div className="meter-block"><div><span>剩余寿命</span><strong>{`${Math.max(0, cell.life).toFixed(0)}s`}</strong></div><div className="meter-track"><i style={{ width: `${Math.max(0, cell.life / definition.lifespan * 100)}%`, background: definition.color }} /></div></div>
    <div className="meter-block"><div><span>养料储备</span><strong>{cell.nutrient.toFixed(0)} <small>/ {definition.nutrientCapacity}</small></strong></div><div className="meter-track"><i style={{ width: `${Math.max(0, cell.nutrient / definition.nutrientCapacity * 100)}%`, background: '#c6a76f' }} /></div></div>
    <div className="mini-grid"><Metric label="生命" value={cell.life.toFixed(0)} /><Metric label="养料" value={cell.nutrient.toFixed(0)} /><Metric label="感知" value={`${cell.inputs.length || inputs.length} 路`} /><Metric label="训练代" value={`第 ${model.generation} 代`} /></div>
    <div className="history-list">
      <span>冲刺恢复 <b>{cell.dashCooldown.toFixed(1)}s</b></span>
      {definition.canKill && <span>攻击冷却 <b>{cell.strikeCooldown.toFixed(1)}s</b></span>}
      {definition.canAntibody && <span>抗体冷却 <b>{cell.abilityCooldown.toFixed(1)}s</b></span>}
      {definition.canCarry && <span>货舱养料 <b>{cell.cargo.toFixed(1)}</b></span>}
    </div>
    <div className="section-caption">感知输入 <span>INPUT · {inputs.length}</span></div><div className="signal-list">{inputs.map((name, index) => <div key={name}><span>{name}</span><div><i style={{ width: `${Math.max(3, Math.abs(cell.inputs[index] ?? 0) * 100)}%` }} /></div><b>{(cell.inputs[index] ?? 0).toFixed(2)}</b></div>)}</div>
    <div className="section-caption">动作请求 <span>OUTPUT · {outputs.length}</span></div><div className="output-pills">{outputs.map((name, index) => <span key={name} className={cell.actions[index] ? 'active-output' : ''}>{name}<b>{cell.actions[index] ? '开' : '待机'}</b></span>)}</div>
    <div className="section-caption">策略网络 <span>全连接 · {model.shape.join(' — ')}</span></div><NetworkDiagram model={model} inputs={inputs} outputs={outputs} />
    <div className="section-caption">行为损失 <span>最近 {Math.min(MAX_TRAINING_HISTORY, history.length)} 代</span></div><small style={{ display: 'block', color: '#75857c', fontSize: 8, lineHeight: 1.5, margin: '-3px 0 7px' }}>有反馈动作的加权 BCE，按本批训练后预测计算。无信号批次不绘制。结合交付、清除与感染判断效果。</small>
    {latest && <div className="history-list">
      <span>本批 BCE <b>{latest.loss === null ? '无有效反馈' : `${latest.before?.toPrecision(3) ?? '—'} → ${latest.loss.toPrecision(3)}`}</b></span>
      <span>反馈项 <b>{latest.active ?? '—'}</b></span>
    </div>}
    <LossChart points={history} />
    <div className="history-list"><span>感染 <b>{cell.infected ? `${cell.infectedTime.toFixed(0)}s` : '否'}</b></span><span>抗体限制 <b>{cell.antibodyBound > 0 ? `${cell.antibodyBound.toFixed(1)}s` : '否'}</b></span><span>行为冷却 <b>{cell.cooldown.toFixed(1)}s</b></span><span>最近奖励 <b>{cell.pending ? (cell.pending.reward + (cell.pending.actionRewards ?? []).reduce((sum, value) => sum + value, 0)).toFixed(2) : '已收集'}</b></span></div>
  </section>
}

function Metric({ label, value }: { label: string; value: string }) { return <div><span>{label}</span><strong>{value}</strong></div> }

function LossChart({ points }: { points: TrainingPoint[] }) {
  const values = points.slice(-MAX_TRAINING_HISTORY)
  if (!values.length) return <div className="chart-empty">等待完成首轮训练</div>
  const losses = values.map(point => point.loss ?? 0)
  const min = Math.min(0, ...losses)
  const max = Math.max(1e-7, ...losses)
  const y = (value: number) => 8 + (max - value) / (max - min || 1) * 52
  const coords = losses.map((loss, index) => `${36 + index / Math.max(1, losses.length - 1) * 258},${y(loss)}`).join(' ')
  return <svg className="loss-chart" viewBox="0 0 300 72" role="img" aria-label={`最近 ${values.length} 代训练损失曲线，纵轴为损失值`}>
    {[0, 0.5, 1].map((ratio, index) => {
      const value = max - ratio * (max - min)
      const lineY = 8 + ratio * 52
      return <g key={index}><line x1="34" x2="298" y1={lineY} y2={lineY} stroke="rgba(190,210,200,.12)" /><text x="30" y={lineY + 3} textAnchor="end" fill="#8a9b9c" fontSize="8">{max < 0.01 && value ? value.toExponential(0) : value.toFixed(2)}</text></g>
    })}
    <polyline points={coords} fill="none" stroke="#96cba4" strokeWidth="1.7" vectorEffect="non-scaling-stroke" />
    <text x="36" y="70" fill="#8a9b9c" fontSize="7">第 {values[0].generation} 代</text>
    <text x="298" y="70" textAnchor="end" fill="#8a9b9c" fontSize="7">第 {values[values.length - 1].generation} 代</text>
    <text x="4" y="38" fill="#8a9b9c" fontSize="8" transform="rotate(-90 4 38)">损失</text>
  </svg>
}
