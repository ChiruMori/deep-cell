import { describe, expect, it, vi } from 'vitest'
import { defaultDefinitions, PATHOGEN } from '../src/game/definitions'
import { createWorld, spawnCell, stepWorld } from '../src/game/world'
import { kill } from '../src/game/mechanics'
import { count, reportWindow } from '../src/game/diagnostics'
import { drawDash, drawEffect } from '../src/lab/cell-art'

describe('清除动画与窗口诊断', () => {
  it('普通命中显示短暂冲击环，冲刺尾迹沿运动方向绘制', () => {
    const context = new Proxy({ arc: vi.fn(), rotate: vi.fn(), stroke: vi.fn() }, {
      get: (obj, key) => Reflect.get(obj, key) ?? vi.fn(),
    })
    const canvas = context as unknown as CanvasRenderingContext2D
    drawEffect(canvas, { kind: 'strike', time: 0, x: 2, y: 200, radius: 7 }, 0.2)
    expect(context.arc.mock.calls.length).toBeGreaterThanOrEqual(2)
    drawDash(canvas, 200, 100, 7, '#a7b2fb', 1.4)
    expect(context.rotate).toHaveBeenCalledWith(1.4)
    expect(context.stroke).toHaveBeenCalled()
  })

  it('只对免疫击杀播放放大淡出，动画跨边界、到期回收且不参与模拟', () => {
    const world = createWorld(defaultDefinitions(), 'hard', undefined, () => 0.5, PATHOGEN, 0)
    const victim = spawnCell(world, PATHOGEN, 1, 300)
    const other = spawnCell(world, PATHOGEN, 50, 300)
    world.cells = [victim, other]
    kill(world, other, 'starved')
    kill(world, victim, 'killed')
    expect(world.effects).toHaveLength(1)
    const effect = world.effects[0]
    const context = new Proxy({ globalAlpha: 1, arc: vi.fn() }, {
      get: (object, key) => Reflect.get(object, key) ?? vi.fn(),
    })
    const draw = (time: number) => drawEffect(context as unknown as CanvasRenderingContext2D, effect, time)
    draw(0)
    const initial = context.arc.mock.calls[0][2]
    expect(context.arc.mock.calls.length).toBeGreaterThan(1)
    context.arc.mockClear()
    draw(0.3)
    expect(context.arc.mock.calls[0][2]).toBeGreaterThan(initial)
    expect(context.globalAlpha).toBeGreaterThan(0)
    expect(context.globalAlpha).toBeLessThan(1)
    for (let i = 0; i < 25; i++) stepWorld(world)
    expect(world.effects).toHaveLength(0)
    expect(world.cells).toHaveLength(0)
  })

  it('补给只绘制最短跨边路径，短暂暂停不刷屏，切换训练时结清窗口', () => {
    const world = createWorld(defaultDefinitions(), 'hard')
    const context = new Proxy({ lineTo: vi.fn() }, { get: (obj, key) => Reflect.get(obj, key) ?? vi.fn() })
    drawEffect(context as unknown as CanvasRenderingContext2D,
      { time: 0, x: 995, y: 100, kind: 'supply', dx: 30, dy: 0 }, 0.1)
    expect(context.lineTo.mock.calls).toEqual([[1025, 100], [25, 100]])
    const log = vi.fn()
    world.time = 6
    count(world, 'pathogen', 'infections')
    reportWindow(world, log, 'pause')
    expect(log).not.toHaveBeenCalled()
    world.time = 11
    reportWindow(world, log, 'change')
    expect(log).toHaveBeenCalledTimes(1)
    expect(world.metrics.roles).toEqual({})
    world.time = 13
    reportWindow(world, log, 'change')
    expect(log).toHaveBeenCalledTimes(1)
    expect(world.metrics.since).toBe(13)
  })

  it('窗口只输出一次可复制摘要，含代数、有效信号和角色事件，计数不跨窗口', () => {
    const world = createWorld(defaultDefinitions(), 'hard')
    const log = vi.fn()
    count(world, 'immune-t', 'received', 24)
    world.models['immune-t'].history = [{ generation: 1, samples: 16, active: 8, before: 0.69, loss: 0.51 }]
    world.time = 10
    reportWindow(world, log)
    expect(log).not.toHaveBeenCalled()
    world.time = 30
    reportWindow(world, log)
    reportWindow(world, log)
    expect(log).toHaveBeenCalledTimes(1)
    const first = JSON.parse(log.mock.calls[0][0].replace('[deep-cell] ', ''))
    expect(first.roles['immune-t']).toMatchObject({ received: 24, active: 8, loss: 0.51 })
    expect(first).toMatchObject({ difficulty: 'hard', seconds: 30 })
    expect(log.mock.calls[0][0]).not.toContain('weights')
    world.time += 120
    reportWindow(world, log)
    expect(log).toHaveBeenCalledTimes(2)
    expect(log.mock.calls[1][0]).not.toContain('"received":24')
  })
})
