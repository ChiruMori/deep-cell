import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { Inspector } from '../src/lab/Inspector'
import App from '../src/App'
import { defaultDefinitions } from '../src/game/definitions'
import { exportExperiment } from '../src/game/archive'
import { createWorld } from '../src/game/world'

describe('实验室交互', () => {
  it('检查器显示实际输出反馈、货舱和取样后的输入节点', () => {
    const world = createWorld(defaultDefinitions(), 'hard')
    const cell = world.cells.find(c => c.typeId === 'transporter')!
    cell.cargo = 25
    cell.dashCooldown = 2.6
    world.models.transporter.history = [{ generation: 1, samples: 16, before: 0.693, loss: 0.00015, active: 12 }]
    render(<Inspector cell={cell} world={world} />)
    expect(screen.getByText('25.0')).toBeInTheDocument()
    expect(screen.getByText('2.6s')).toBeInTheDocument()
    expect(screen.getByText('冲刺', { selector: 'span' })).toBeInTheDocument()
    expect(screen.getByText('0.693 → 0.000150')).toBeInTheDocument()
    expect(screen.getByLabelText('神经网络权重图').querySelectorAll('title')[5].textContent).toBe('分裂条件')
  })
  it('显示三档补充与宿主规则，训练表注明每类存活、代数和真实批量', async () => {
    const user = userEvent.setup()
    render(<App />)
    expect(screen.getByRole('button', { name: /简单.*9 秒/ })).toBeEnabled()
    expect(screen.getByRole('button', { name: /普通.*宿主/ })).toBeEnabled()
    expect(screen.getByRole('button', { name: /困难.*6 秒/ })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: /运输者/ }))
    expect(screen.getByLabelText('消耗养料分裂')).toBeChecked()
    expect(screen.getByText(/冲刺消耗 1 养料/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /开始实验/ }))
    expect(screen.getByLabelText('画布图例')).toHaveTextContent('受伤')
    const table = within(screen.getByRole('table', { name: '策略训练明细' }))
    expect(table.getAllByRole('row')).toHaveLength(7)
    expect(table.getByRole('columnheader', { name: '上批样本' })).toBeVisible()
    expect(table.getByRole('row', { name: /宿主/ })).toBeVisible()
  })
  it('创建实验后锁定设计与难度，暂停后保留世界', async () => {
    const user = userEvent.setup(); render(<App />); const name = screen.getByDisplayValue('生产者'); expect(name).toBeEnabled()
    await user.click(screen.getByRole('button', { name: /开始实验/ })); expect(name).toBeDisabled(); expect(screen.getByRole('button', { name: /简单/ })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: /暂停实验/ })); expect(screen.getByRole('button', { name: /继续演化/ })).toBeEnabled(); expect(name).toBeDisabled(); expect(screen.getByRole('button', { name: /重置实验/ })).toBeEnabled()
  })
  it('实验运行期间可关闭训练并切换为仅观察', async () => {
    const user = userEvent.setup(); render(<App />); await user.click(screen.getByRole('button', { name: /开始实验/ })); const frequency = screen.getByLabelText('训练频率'); await user.selectOptions(frequency, '0')
    expect(frequency).toHaveValue('0'); expect(screen.getByText('训练关闭 · 仅观察')).toBeInTheDocument(); expect(screen.getByText('模拟继续运行 · 样本不再采集 · 权重保持不变')).toBeInTheDocument()
  })
  it('实验开始后可切换类型查看只读配置，并可查看宿主参数', async () => {
    const user = userEvent.setup(); render(<App />); await user.click(screen.getByRole('button', { name: /开始实验/ })); await user.click(screen.getByRole('button', { name: /生产者/ }))
    expect(screen.getByDisplayValue('生产者')).toBeDisabled(); const settings = screen.getByText('宿主设置').closest('details')!; await user.click(screen.getByText('宿主设置')); expect(within(settings).getByDisplayValue('宿主')).toBeDisabled(); expect(within(settings).getByLabelText('宿主颜色')).toBeDisabled()
  })
  it('允许开始前编辑细胞名称和行为冷却', async () => {
    const user = userEvent.setup(); render(<App />); const name = screen.getByDisplayValue('生产者'); await user.clear(name); await user.type(name, '守护细胞'); expect(name).toHaveValue('守护细胞'); const cooldown = screen.getByLabelText(/行为冷却/); await user.clear(cooldown); await user.type(cooldown, '12'); expect(cooldown).toHaveValue(12)
  })
  it('病菌基础参数可编辑且不暴露能力开关', async () => {
    const user = userEvent.setup(); render(<App />); const settings = screen.getByText('病菌设置').closest('details')!; await user.click(screen.getByText('病菌设置')); const name = screen.getByDisplayValue('病菌'); await user.clear(name); await user.type(name, '高速病菌'); expect(name).toHaveValue('高速病菌'); expect(settings.querySelectorAll('input[type="checkbox"]')).toHaveLength(0)
  })
  it('默认加载四类贴图不同的细胞并允许继续创建类型', () => {
    render(<App />); expect(screen.getByText('4 / 6')).toBeInTheDocument(); expect(screen.getByRole('button', { name: /创建细胞类型/ })).toBeInTheDocument(); expect(screen.getByRole('button', { name: /运输者/ })).toBeInTheDocument()
  })
  it('导入后继续演化保留原有时间、轮次和样本，不重新创建世界', async () => {
    const user = userEvent.setup()
    const world = createWorld(defaultDefinitions(), 'easy', undefined, () => 0.5)
    world.round = 7
    world.time = 23.4
    world.roundTime = 8.2
    world.samples = [{ typeId: 'producer', inputs: Array(world.models.producer.shape[0]).fill(0), actions: [1, 0, 0, 0, 1], actionRewards: [0, 0, 0, 0, 1], reward: 0.5 }]
    render(<App />)
    const input = screen.getByLabelText('选择实验存档')
    await user.upload(input, new File([exportExperiment(world)], 'restore.zip', { type: 'application/zip' }))
    expect(screen.getByText(/T\+ 23\.4s/)).toBeInTheDocument()
    expect(screen.getByText(/1 \/ 512/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /继续演化/ }))
    await waitFor(() => expect(screen.getByText(/T\+ 23\.[5-9]s/)).toBeInTheDocument(), { timeout: 1000 })
    expect(screen.getByText(/[1-9][0-9]* \/ 512/)).toBeInTheDocument()
  })
})
