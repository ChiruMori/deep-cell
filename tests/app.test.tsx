import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import App from '../src/App'

describe('实验室交互', () => {
  it('创建实验后锁定设计与难度，暂停后保留世界', async () => {
    const user = userEvent.setup()
    render(<App />)

    const name = screen.getByLabelText('名称')
    expect(name).toBeEnabled()
    await user.click(screen.getByRole('button', { name: /开始实验/ }))

    expect(name).toBeDisabled()
    expect(screen.getByRole('button', { name: /简单/ })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: /暂停实验/ }))
    expect(screen.getByRole('button', { name: /继续演化/ })).toBeEnabled()
    expect(name).toBeDisabled()
    expect(screen.getByRole('button', { name: /重置实验/ })).toBeEnabled()
  })

  it('允许开始前编辑细胞名称', async () => {
    const user = userEvent.setup()
    render(<App />)
    const name = screen.getByLabelText('名称')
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
})
