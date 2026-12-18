import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import App from '../src/App'

describe('实验室交互', () => {
  it('创建实验后锁定设计与难度，暂停后保留世界', async () => {
    const user = userEvent.setup()
    render(<App />)

    const name = screen.getByDisplayValue('原初干细胞')
    expect(name).toBeEnabled()
    await user.click(screen.getByRole('button', { name: /开始实验/ }))

    expect(name).toBeDisabled()
    expect(screen.getByRole('button', { name: /简单/ })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: /暂停实验/ }))
    expect(screen.getByRole('button', { name: /继续演化/ })).toBeEnabled()
    expect(name).toBeDisabled()
    expect(screen.getByRole('button', { name: /重置实验/ })).toBeEnabled()
  })

  it('实验开始后可切换类型查看只读配置，并可查看感染宿主参数', async () => {
    const user = userEvent.setup()
    render(<App />)
    await user.click(screen.getByRole('button', { name: /开始实验/ }))
    await user.click(screen.getByRole('button', { name: /光合生产者/ }))
    expect(screen.getByDisplayValue('光合生产者')).toBeDisabled()
    const infectedSettings = screen.getByText('感染宿主设置').closest('details')!
    await user.click(screen.getByText('感染宿主设置'))
    expect(within(infectedSettings).getByDisplayValue('感染宿主')).toBeDisabled()
    expect(within(infectedSettings).getByLabelText('感染宿主颜色')).toBeDisabled()
  })

  it('允许开始前编辑细胞名称', async () => {
    const user = userEvent.setup()
    render(<App />)
    const name = screen.getByDisplayValue('原初干细胞')
    await user.clear(name)
    await user.type(name, '守护细胞')
    expect(name).toHaveValue('守护细胞')
  })

  it('允许配置行为冷却时间', async () => {
    const user = userEvent.setup()
    render(<App />)
    const cooldown = screen.getByLabelText(/行为冷却/)
    await user.clear(cooldown)
    await user.type(cooldown, '12')
    expect(cooldown).toHaveValue(12)
  })

  it('病原体基础参数可编辑，但设置面板不暴露能力开关', async () => {
    const user = userEvent.setup()
    render(<App />)
    const settings = screen.getByText('病原体设置').closest('details')!
    await user.click(screen.getByText('病原体设置'))
    const name = screen.getByDisplayValue('病原体')
    await user.clear(name)
    await user.type(name, '高速病原体')
    await user.selectOptions(screen.getByLabelText('训练频率'), '1024')
    expect(name).toHaveValue('高速病原体')
    expect(settings.querySelectorAll('input[type="checkbox"]')).toHaveLength(0)
    expect(screen.getByLabelText('训练频率')).toHaveValue('1024')
  })

  it('创建六类细胞时依次分配空闲贴图并禁止重复选择', async () => {
    const user = userEvent.setup()
    render(<App />)
    const addType = screen.getByRole('button', { name: /创建细胞类型/ })
    await user.click(addType)
    await user.click(addType)
    await user.click(addType)
    expect(screen.getByText('6 / 6')).toBeInTheDocument()
    const styles = within(screen.getByRole('group', { name: '细胞类型贴图样式' }))
    expect(styles.getByRole('button', { name: '样式 星芒' })).toBeEnabled()
    expect(styles.getByRole('button', { name: '样式 轨道' })).toBeDisabled()
    expect(screen.queryByRole('button', { name: /创建细胞类型/ })).not.toBeInTheDocument()
  })
})
