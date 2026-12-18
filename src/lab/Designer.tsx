import { useState } from 'react'
import { Plus, Trash2 } from 'lucide-react'
import { LIMITS, nextCellStyle, networkShape } from '../game/definitions'
import { CELL_STYLES, type CellDefinition, type CellStyle } from '../game/types'
import { cellSvg } from './cell-art'

interface Props { definitions: CellDefinition[]; pathogenDefinition: CellDefinition; infectedDefinition: CellDefinition; activeId: string; setActiveId: (id: string) => void; onChange: (next: CellDefinition[]) => void; onPathogenChange: (next: CellDefinition) => void; onInfectedChange: (next: CellDefinition) => void; disabled?: boolean }

const styleNames: Record<CellStyle, string> = {
  orbit: '轨道', petal: '花瓣', lattice: '晶格', crystal: '晶体', spore: '孢子', star: '星芒',
}

export function Designer({ definitions, pathogenDefinition, infectedDefinition, activeId, setActiveId, onChange, onPathogenChange, onInfectedChange, disabled = false }: Props) {
  const [expanded, setExpanded] = useState(true)
  const active = definitions.find(item => item.id === activeId) ?? definitions[0]
  if (!active) return null
  const update = (patch: Partial<CellDefinition>) => onChange(definitions.map(item => item.id === active.id ? { ...item, ...patch } : item))
  const inputCount = networkShape(active)[0]
  const shape = networkShape(active)
  const outputCount = shape[shape.length - 1]
  const total = shape.reduce((sum, count) => sum + count, 0)

  return (
    <section className="left-panel panel-scroll">
      <header className="panel-title"><div><span className="eyebrow">细胞设计</span><h2>谱系与基因型</h2></div><span className="count-pill">{definitions.length} / {LIMITS.types}</span></header>
      {disabled && <p className="notice-line">实验已创建。重置实验后可继续编辑细胞设计。</p>}
      <fieldset className="designer-controls" disabled={disabled}>
      <details className="pathogen-editor"><summary><span>病原体设置</span><small>能力与免疫规则固定</small></summary>
        <label className="field-label">名称<input maxLength={20} value={pathogenDefinition.name} onChange={event => onPathogenChange({ ...pathogenDefinition, name: event.target.value })} /></label>
        <label className="field-label color-field">识别色<input aria-label="病原体颜色" type="color" value={pathogenDefinition.color} onChange={event => onPathogenChange({ ...pathogenDefinition, color: event.target.value })} /></label>
        <StylePicker value={pathogenDefinition.style} color={pathogenDefinition.color} onChange={style => onPathogenChange({ ...pathogenDefinition, style })} ariaLabel="病原体贴图样式" />
        <div className="field-grid">
          <NumberField label="病原体半径" value={pathogenDefinition.radius} min={4} max={18} step={1} unit="px" onChange={radius => onPathogenChange({ ...pathogenDefinition, radius })} />
          <NumberField label="病原体视野" value={pathogenDefinition.vision} min={30} max={240} step={5} unit="px" onChange={vision => onPathogenChange({ ...pathogenDefinition, vision })} />
          <NumberField label="病原体最低速度" value={pathogenDefinition.speedMin} min={0} max={60} step={1} unit="px/s" onChange={speedMin => onPathogenChange({ ...pathogenDefinition, speedMin })} />
          <NumberField label="病原体最高速度" value={pathogenDefinition.speedMax} min={0} max={90} step={1} unit="px/s" onChange={speedMax => onPathogenChange({ ...pathogenDefinition, speedMax })} />
        </div>
      </details>
      <details className="pathogen-editor"><summary><span>感染宿主设置</span><small>独立策略网络与有限寿命</small></summary>
        <label className="field-label">名称<input maxLength={20} value={infectedDefinition.name} onChange={event => onInfectedChange({ ...infectedDefinition, name: event.target.value })} /></label>
        <label className="field-label color-field">识别色<input aria-label="感染宿主颜色" type="color" value={infectedDefinition.color} onChange={event => onInfectedChange({ ...infectedDefinition, color: event.target.value })} /></label>
        <StylePicker value={infectedDefinition.style} color={infectedDefinition.color} onChange={style => onInfectedChange({ ...infectedDefinition, style })} ariaLabel="感染宿主贴图样式" />
        <div className="field-grid">
          <NumberField label="感染宿主半径" value={infectedDefinition.radius} min={4} max={18} step={1} unit="px" onChange={radius => onInfectedChange({ ...infectedDefinition, radius })} />
          <NumberField label="感知范围" value={infectedDefinition.vision} min={30} max={240} step={5} unit="px" onChange={vision => onInfectedChange({ ...infectedDefinition, vision })} />
          <NumberField label="感染宿主感知方向" value={infectedDefinition.visionDirections} min={4} max={24} step={1} unit="向" onChange={visionDirections => onInfectedChange({ ...infectedDefinition, visionDirections })} />
          <NumberField label="最低速度" value={infectedDefinition.speedMin} min={0} max={60} step={1} unit="px/s" onChange={speedMin => onInfectedChange({ ...infectedDefinition, speedMin })} />
          <NumberField label="最高速度" value={infectedDefinition.speedMax} min={0} max={90} step={1} unit="px/s" onChange={speedMax => onInfectedChange({ ...infectedDefinition, speedMax })} />
          <NumberField label="感染后寿命" value={infectedDefinition.lifespan} min={10} max={600} step={5} unit="s" onChange={lifespan => onInfectedChange({ ...infectedDefinition, lifespan })} />
        </div>
      </details>
      </fieldset>
      <div className="type-list">
        {definitions.map(item => <button key={item.id} className={`type-choice ${item.id === active.id ? 'selected' : ''}`} onClick={() => setActiveId(item.id)}>
          <span className="type-dot" style={{ background: item.color }} /> <span className="type-name">{item.name}</span><span className="type-shape">{item.visionDirections}↓ {networkShape(item).join(' · ')}</span>
        </button>)}
        {definitions.length < LIMITS.types && <button className="add-type" onClick={() => { const id = crypto.randomUUID(); onChange([...definitions, { ...definitions[0], id, name: `新细胞 ${definitions.length + 1}`, style: nextCellStyle(definitions), differentiationTargets: [] }]); setActiveId(id) }}><Plus size={15} /> 创建细胞类型</button>}
      </div>
      <fieldset className="designer-controls" disabled={disabled}>
      <div className="editor-heading"><div><span className="eyebrow">类型属性</span><strong>{active.name}</strong></div>{definitions.length > 1 && <button className="icon-button danger-quiet" aria-label="删除细胞类型" onClick={() => { const next = definitions.filter(item => item.id !== active.id); onChange(next); setActiveId(next[0].id) }}><Trash2 size={15} /></button>}</div>
      <label className="field-label">名称<input maxLength={20} value={active.name} onChange={e => update({ name: e.target.value })} /></label>
      <label className="field-label color-field">识别色<input aria-label="细胞颜色" type="color" value={active.color} onChange={e => update({ color: e.target.value })} /></label>
      <StylePicker value={active.style} color={active.color} unavailable={definitions.filter(item => item.id !== active.id).map(item => item.style)} onChange={style => update({ style })} ariaLabel="细胞类型贴图样式" />
      <div className="field-grid">
        <NumberField label="细胞半径" value={active.radius} min={4} max={18} step={1} unit="px" onChange={radius => update({ radius })} />
        <NumberField label="感知范围" value={active.vision} min={30} max={240} step={5} unit="px" onChange={vision => update({ vision })} />
        <NumberField label="感知方向" value={active.visionDirections} min={4} max={24} step={1} unit="向" onChange={visionDirections => update({ visionDirections })} />
        <NumberField label="生命上限" value={active.lifespan} min={10} max={600} step={5} unit="s" onChange={lifespan => update({ lifespan })} />
        <NumberField label="行为冷却" value={active.cooldown} min={1} max={30} step={1} unit="s" onChange={cooldown => update({ cooldown })} />
        <NumberField label="初始养料" value={active.nutrientInitial} min={1} max={200} step={1} unit="" onChange={nutrientInitial => update({ nutrientInitial })} />
        <NumberField label="养料容量" value={active.nutrientCapacity} min={10} max={300} step={5} unit="" onChange={nutrientCapacity => update({ nutrientCapacity })} />
        <NumberField label="养料消耗" value={active.nutrientRate} min={-10} max={10} step={0.1} unit="/s" onChange={nutrientRate => update({ nutrientRate })} />
        <NumberField label="生产速率" value={active.productionRate} min={0} max={15} step={0.5} unit="/s" onChange={productionRate => update({ productionRate })} />
        <NumberField label="传递能力" value={active.transferRate} min={1} max={40} step={1} unit="/次" onChange={transferRate => update({ transferRate })} />
        <NumberField label="分裂成本" value={active.splitCost} min={5} max={100} step={1} unit="" onChange={splitCost => update({ splitCost })} />
        <NumberField label="最低速度" value={active.speedMin} min={0} max={60} step={1} unit="px/s" onChange={speedMin => update({ speedMin })} />
        <NumberField label="最高速度" value={active.speedMax} min={0} max={90} step={1} unit="px/s" onChange={speedMax => update({ speedMax })} />
      </div>
      <div className="section-caption">行为能力</div>
      <Toggle label="主动生产养料" checked={active.canProduce} onChange={canProduce => update({ canProduce })} />
      <Toggle label="向友方传递养料" checked={active.canTransfer} onChange={canTransfer => update({ canTransfer })} />
      <Toggle label="消耗养料分裂" checked={active.canSplit} onChange={canSplit => update({ canSplit })} />
      <Toggle label="分化为其他类型" checked={active.canDifferentiate} onChange={canDifferentiate => update({ canDifferentiate })} />
      {active.canDifferentiate && <div className="target-list">{definitions.filter(item => item.id !== active.id).map(item => <Toggle key={item.id} label={item.name} checked={active.differentiationTargets.includes(item.id)} onChange={checked => update({ differentiationTargets: checked ? [...active.differentiationTargets, item.id] : active.differentiationTargets.filter(id => id !== item.id) })} />)}</div>}
      <label className="field-label">病菌免疫策略<select value={active.immunity} onChange={e => update({ immunity: e.target.value as CellDefinition['immunity'] })}><option value="susceptible">易感染 · 感染后停止行动</option><option value="resistant">屏障 · 阻挡病菌接触</option><option value="killer">杀伤 · 清除病菌与感染者</option></select></label>
      <button className="section-toggle" onClick={() => setExpanded(!expanded)} aria-expanded={expanded}><span><span className="eyebrow">神经网络</span><strong>全连接策略脑</strong></span><span className="neuron-budget">{total} / {LIMITS.neurons} 节点</span></button>
      {expanded && <div className="network-editor"><div className="network-ends"><span>输入 <b>{inputCount}</b></span><span>输出 <b>{outputCount}</b></span></div><div className="layer-list">{active.hiddenLayers.map((size, index) => <div className="layer-row" key={index}><span>隐层 {index + 1}</span><input aria-label={`隐层 ${index + 1} 节点`} type="number" min={1} max={32} value={size} onChange={e => update({ hiddenLayers: active.hiddenLayers.map((count, layer) => layer === index ? Number(e.target.value) : count) })} /></div>)}</div><div className="layer-actions"><button disabled={active.hiddenLayers.length >= 4} onClick={() => update({ hiddenLayers: [...active.hiddenLayers, 8] })}><Plus size={13} /> 添加层</button>{active.hiddenLayers.length > 1 && <button onClick={() => update({ hiddenLayers: active.hiddenLayers.slice(0, -1) })}><Trash2 size={13} /> 移除末层</button>}</div><p>各层全连接 · 形状变化会重建该类型模型</p></div>}
      </fieldset>
    </section>
  )
}

function StylePicker({ value, color, unavailable = [], onChange, ariaLabel }: { value: CellStyle; color: string; unavailable?: CellStyle[]; onChange: (style: CellStyle) => void; ariaLabel: string }) {
  return <div className="art-picker" role="group" aria-label={ariaLabel}>{CELL_STYLES.map(style => <button key={style} className={value === style ? 'art-choice selected' : 'art-choice'} aria-label={`样式 ${styleNames[style]}`} title={unavailable.includes(style) && value !== style ? '其他细胞类型正在使用' : styleNames[style]} disabled={unavailable.includes(style) && value !== style} onClick={() => onChange(style)}><img src={`data:image/svg+xml,${encodeURIComponent(cellSvg(style, color))}`} /></button>)}</div>
}

function NumberField({ label, value, min, max, step, unit, onChange }: { label: string; value: number; min: number; max: number; step: number; unit: string; onChange: (value: number) => void }) {
  return <label className="field-label">{label}<span className="input-unit"><input type="number" value={value} min={min} max={max} step={step} onChange={e => onChange(Number(e.target.value))} /><small>{unit}</small></span></label>
}

function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (checked: boolean) => void }) {
  return <label className="toggle-row"><span>{label}</span><input type="checkbox" checked={checked} onChange={e => onChange(e.target.checked)} /></label>
}
