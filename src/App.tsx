import { useEffect, useMemo, useRef, useState } from 'react'
import { Activity, Bug, CirclePause, CirclePlay, Download, Dna, Gauge, Leaf, RotateCcw, Shield, Upload, Waves } from 'lucide-react'
import { DIFFICULTIES, defaultDefinitions, definitionErrors, infectedDefinitionErrors, INFECTED_DEFINITION, LIMITS, PATHOGEN, pathogenDefinitionErrors } from './game/definitions'
import { exportExperiment, importExperiment } from './game/archive'
import { reportWindow } from './game/diagnostics'
import { Trainer } from './game/trainer'
import { createWorld, stepWorld } from './game/world'
import { INFECTED, TRAINING_BATCH_SIZES, type Cell, type Difficulty, type TrainingBatchSize, type World } from './game/types'
import { Designer } from './lab/Designer'
import { Inspector } from './lab/Inspector'
import { WorldCanvas } from './lab/WorldCanvas'
import { StrategyTable } from './lab/StrategyTable'

function makeTrainer(onUpdate: () => void) {
  return new Trainer(() => new Worker(new URL('./workers/training.worker.ts', import.meta.url), { type: 'module' }), onUpdate)
}

function App() {
  const [definitions, setDefinitions] = useState(defaultDefinitions)
  const [pathogenDefinition, setPathogenDefinition] = useState(() => structuredClone(PATHOGEN))
  const [infectedDefinition, setInfectedDefinition] = useState(() => structuredClone(INFECTED_DEFINITION))
  const [activeType, setActiveType] = useState('producer')
  const [difficulty, setDifficulty] = useState<Difficulty>('normal')
  const [trainingBatchSize, setTrainingBatchSize] = useState<TrainingBatchSize>(LIMITS.batch)
  const [world, setWorld] = useState<World | null>(null)
  const [running, setRunning] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [revision, setRevision] = useState(0)
  const [notice, setNotice] = useState('')
  const trainer = useRef<Trainer | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const selected = world?.cells.find(cell => cell.id === selectedId) ?? null
  const errors = useMemo(() => [...definitionErrors(definitions), ...pathogenDefinitionErrors(pathogenDefinition), ...infectedDefinitionErrors(infectedDefinition)], [definitions, pathogenDefinition, infectedDefinition])

  useEffect(() => () => trainer.current?.dispose(), [])

  useEffect(() => {
    if (!running || !world) return
    const timer = window.setInterval(() => {
      for (let i = 0; i < speed; i++) stepWorld(world)
      trainer.current?.maybeTrain(world)
      reportWindow(world)
      setRevision(value => value + 1)
    }, LIMITS.tickMs)
    return () => window.clearInterval(timer)
  }, [running, speed, world])

  function start() {
    if (world) {
      if (!trainer.current) trainer.current = makeTrainer(() => setRevision(value => value + 1))
      setRunning(true)
      setNotice(`实验继续演化 · 从第 ${world.round} 轮、T+ ${world.time.toFixed(1)}s 继续`)
      return
    }
    trainer.current?.dispose()
    const next = createWorld(definitions, difficulty, undefined, Math.random, pathogenDefinition, trainingBatchSize, infectedDefinition)
    trainer.current = makeTrainer(() => setRevision(value => value + 1))
    setWorld(next)
    setSelectedId(null)
    setRunning(true)
    setNotice('新一轮细胞实验已开始')
  }

  function stop() {
    if (world) reportWindow(world, console.info, 'pause')
    setRunning(false)
    setNotice('实验已暂停，细胞状态与模型已保留')
  }

  function changeTrainingFrequency(value: TrainingBatchSize) {
    setTrainingBatchSize(value)
    if (!world) return
    reportWindow(world, console.info, 'change')
    world.trainingBatchSize = value
    if (value === 0) trainer.current?.cancel(world)
    setRevision(current => current + 1)
    setNotice(value === 0 ? '训练已关闭，模拟继续运行且当前模型保持不变' : '训练频率已更新')
  }

  function restart() {
    setRunning(false)
    trainer.current?.dispose()
    trainer.current = null
    setWorld(null)
    setSelectedId(null)
    setNotice('实验已重置，可以调整细胞设计后重新开始')
  }

  function save() {
    if (!world) return
    const blob = new Blob([exportExperiment(world)], { type: 'application/zip' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `cell-lab-gen${Object.values(world.models)[0].generation}.zip`
    anchor.click()
    URL.revokeObjectURL(url)
    setNotice('实验配置与所有模型已打包下载')
  }

  async function restore(file?: File) {
    if (!file) return
    try {
      const experiment = importExperiment(new Uint8Array(await file.arrayBuffer()))
      trainer.current?.dispose()
      const next = createWorld(experiment.definitions, experiment.difficulty, experiment.models, Math.random,
        experiment.pathogenDefinition, experiment.trainingBatchSize, experiment.infectedDefinition)
      next.round = experiment.progress.round
      next.roundTime = experiment.progress.roundTime
      next.time = experiment.progress.time
      next.metrics.since = next.time
      next.stats = structuredClone(experiment.progress.stats)
      next.samples = structuredClone(experiment.progress.samples)
      next.trainingSamples = []
      setDefinitions(experiment.definitions)
      setPathogenDefinition(experiment.pathogenDefinition)
      setInfectedDefinition(experiment.infectedDefinition)
      setActiveType(experiment.definitions[0].id)
      setDifficulty(experiment.difficulty)
      setTrainingBatchSize(experiment.trainingBatchSize)
      setWorld(next)
      setSelectedId(null)
      setRunning(false)
      trainer.current = makeTrainer(() => setRevision(value => value + 1))
      setNotice(`存档已恢复至第 ${next.round} 轮，模型、损失历史与待训练样本已保留，场景重新生成并保持暂停`)
    } catch (error) {
      setNotice(error instanceof Error ? `导入失败，当前实验未更改 · ${error.message}` : '导入失败，当前实验未更改')
    } finally {
      if (fileInput.current) fileInput.current.value = ''
    }
  }

  const playerCells = world?.cells.filter(cell => !cell.infected && cell.typeId !== PATHOGEN.id) ?? []
  const pathogens = world?.cells.filter(cell => cell.infected || cell.typeId === PATHOGEN.id).length ?? 0
  const sampleCount = world?.samples.length ?? 0
  const generations = world ? Object.values(world.models).map(model => model.generation) : []
  const generationRange = generations.length ? `${Math.min(...generations)}–${Math.max(...generations)}` : ''

  return (
    <main className="laboratory-shell">
      <header className="topbar"><a className="brand" href="#top" aria-label="细胞实验室主页"><span className="brand-emblem"><Dna size={20} /></span><span>细胞<span className="brand-light">·</span>演化实验室<small>NEURAL CELL LABORATORY</small></span></a><div className="topbar-center"><span className="status-indicator" />{running ? 'LIVE SIMULATION' : world ? 'SIMULATION PAUSED' : 'DESIGN YOUR ECOSYSTEM'}</div><div className="top-actions"><button className="subtle-button" onClick={() => fileInput.current?.click()}><Upload size={15} />导入实验</button><input ref={fileInput} type="file" accept=".zip,application/zip" hidden aria-label="选择实验存档" onChange={event => void restore(event.target.files?.[0])} /><button className="export-button" onClick={save} disabled={!world}><Download size={15} />导出实验</button></div></header>

      <section className="hero-row"><div><span className="eyebrow">人工生命 · 策略学习 · 自组织系统</span><h1>让生命<span>自己找到</span>答案。</h1><p>设计细胞的基因与神经网络。然后，观察它们如何在局部感知和行动反馈中学会生存。</p></div><div className="hero-stamp"><div className="stamp-orbit"><span /><i /><b /></div><span>自主演化<br />正在发生</span></div></section>

      <section className="experiment-toolbar"><div className="experiment-label"><span className="eyebrow">实验设置</span><strong>{world ? `第 ${world.round} 轮 · ${DIFFICULTIES[world.difficulty].name}环境` : '构建你的第一个生态系统'}</strong></div><div className="difficulty-picker" aria-label="游戏难度">{(['easy', 'normal', 'hard'] as const).map(level => <button key={level} className={difficulty === level ? 'difficulty-option active' : 'difficulty-option'} disabled={Boolean(world)} onClick={() => setDifficulty(level)}><i />{DIFFICULTIES[level].name}<small>每 {DIFFICULTIES[level].interval} 秒补充{DIFFICULTIES[level].hostSpawn ? ' · 宿主释放' : ''}</small></button>)}</div><label className="training-rate">训练频率<select aria-label="训练频率" value={trainingBatchSize} onChange={event => changeTrainingFrequency(Number(event.target.value) as TrainingBatchSize)}><option value={0}>关闭 · 仅观察</option>{TRAINING_BATCH_SIZES.map((size, index) => <option key={size} value={size}>{['高频', '标准', '低频'][index]} · {size} 条</option>)}</select></label><div className="run-controls">{running ? <button className="pause-button" onClick={stop}><CirclePause size={18} />暂停实验</button> : <button className="start-button" disabled={errors.length > 0} onClick={start}><CirclePlay size={18} />{world ? '继续演化' : '开始实验'}<span>↗</span></button>}{world && <button className="icon-button" aria-label="重置实验" title="重置实验，保留细胞设计" onClick={restart}><RotateCcw size={16} /></button>}{world && <div className="speed-picker" aria-label="模拟速度">{[1, 2, 4].map(value => <button key={value} className={speed === value ? 'selected' : ''} onClick={() => setSpeed(value)}>{value}×</button>)}</div>}</div></section>

      {errors.length > 0 && <div className="validation-banner" role="alert">设计需要调整 · {errors[0]}</div>}
      {notice && <div className="notice-line" role="status">{notice}</div>}

      <section className="workspace-grid" aria-label="细胞实验工作区">
        <Designer definitions={definitions} pathogenDefinition={pathogenDefinition} infectedDefinition={infectedDefinition} activeId={activeType} setActiveId={setActiveType} onChange={setDefinitions} onPathogenChange={setPathogenDefinition} onInfectedChange={setInfectedDefinition} disabled={Boolean(world)} />

        <section className="center-workspace"><div className="world-heading"><div><span className="eyebrow">模拟空间 · 1000 × 720</span><h2>{world ? `生态系统 · 第 ${world.round} 轮` : '等待生命注入'}</h2></div><span className={`world-state ${running ? 'is-live' : ''}`}><i />{running ? '模拟中' : world ? '已暂停' : '待启动'}</span></div><div className="world-frame"><WorldCanvas world={world} revision={revision} selected={selectedId} onSelect={(cell: Cell) => setSelectedId(cell.id)} />{!world && <div className="world-placeholder"><div className="placeholder-ring"><Waves size={25} /></div><strong>一切生命，始于一个念头。</strong><span>完成左侧基因设计，然后启动你的实验。</span><div className="zone-legend"><i />无菌萌生区 <i className="pathogen-legend" />病原体活动区</div></div>}<div className="canvas-scale"><span>0</span><i /><span>1000 px</span></div><div className="canvas-coordinate">{world ? `T+ ${world.time.toFixed(1)}s` : '待机 · 00:00'}</div></div>
          {world && <div className="world-legend" role="group" aria-label="画布图例">
            <span className="key-cargo">养料交付</span><span className="key-dash">冲刺</span>
            <span className="key-bound">抗体限制</span><span className="key-strike">受伤</span>
          </div>}
          <div className="world-stats"><Stat icon={<Leaf size={16} />} label="存活细胞" value={playerCells.length.toString().padStart(2, '0')} detail={`累计诞生 ${world?.stats.born ?? 0}`} tone="green" /><Stat icon={<Bug size={15} />} label="病菌与宿主" value={pathogens.toString().padStart(2, '0')} detail={`累计感染 ${world?.stats.infected ?? 0}`} tone="rose" /><Stat icon={<Shield size={15} />} label="成功清除" value={(world?.stats.killed ?? 0).toString().padStart(2, '0')} detail="免疫防御" tone="blue" /><Stat icon={<Activity size={15} />} label="训练样本" value={world?.training ? '训练中' : world?.trainingBatchSize === 0 ? '仅观察' : `${sampleCount} / ${world?.trainingBatchSize ?? trainingBatchSize}`} detail={world?.training ? '模拟继续运行' : world?.trainingBatchSize === 0 ? '关闭采样与训练' : '样本充足的策略分批训练'} tone="gold" /></div>
          <div className="training-footer"><div><span className="eyebrow">神经网络集群</span><strong>{world?.training ? '本批策略正在后台训练' : world?.trainingBatchSize === 0 ? '训练关闭 · 仅观察' : `策略代数 ${generationRange || '0'}`}</strong><small>{world?.training ? '旧模型继续推理 · 新样本留给下一批' : world?.trainingBatchSize === 0 ? '模拟继续运行 · 样本不再采集 · 权重保持不变' : `全局奖励 ${world?.stats.reward.toFixed(1) ?? '0.0'} · 各策略模型独立更新`}</small></div><div className="cluster-nodes">{definitions.map(item => <span key={item.id} title={`${item.name} · 第 ${world?.models[item.id]?.generation ?? 0} 代`} style={{ '--node-color': item.color } as React.CSSProperties} />)}<span title={`病原体模型 · 第 ${world?.models[PATHOGEN.id]?.generation ?? 0} 代`} className="pathogen-node" /><span title={`感染宿主模型 · 第 ${world?.models[INFECTED]?.generation ?? 0} 代`} className="pathogen-node" /></div>{world?.training && <div className="training-progress" />}</div>
          {world && <StrategyTable world={world} />}
          {world?.events.length ? <div className="event-stream"><span className="eyebrow">生态观察记录</span>{world.events.slice(0, 3).map((event, index) => <div key={`${event.time}-${index}`}><span>{event.time.toFixed(0)}s</span>{event.text}</div>)}</div> : <div className="event-stream quiet-stream"><span className="eyebrow">生态观察记录</span><p>实验启动后，这里将记录新生、感染与免疫事件。</p></div>}
        </section>

        <Inspector world={world} cell={selected} />
      </section>

      <footer className="footer-line"><span>人工生命研究记录 · 001</span><span><Gauge size={13} /> 固定步长 <b>50 ms</b><i />神经决策 <b>0.5 s</b><i />后台训练 <b>{trainingBatchSize === 0 ? '关闭' : '开启'}</b></span><span>为观察者保留，为生命留白。</span></footer>
    </main>
  )
}

function Stat({ icon, label, value, detail, tone }: { icon: React.ReactNode; label: string; value: string; detail: string; tone: string }) {
  return <div className={`stat-card ${tone}`}><div className="stat-icon">{icon}</div><div className="stat-copy"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div></div>
}

export default App
