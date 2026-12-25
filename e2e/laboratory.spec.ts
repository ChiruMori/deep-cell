import { expect, test } from '@playwright/test'

test('配置并运行一场细胞实验', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: /让生命/ })).toBeVisible()
  await expect(page.getByLabel('细胞实验画布')).toBeVisible()
  await page.getByRole('button', { name: /开始实验/ }).click()
  await expect(page.getByRole('button', { name: /暂停实验/ })).toBeVisible()
  const cellName = page.getByRole('textbox').nth(1)
  await expect(cellName).toBeDisabled()
  await page.getByRole('button', { name: /生产者/ }).click()
  await expect(cellName).toBeDisabled()
  await page.getByLabel('训练频率').selectOption('0')
  await expect(page.getByText('训练关闭 · 仅观察')).toBeVisible()
  const canvas = page.locator('canvas')
  const firstFrame = await canvas.screenshot()
  const firstTime = await page.locator('.canvas-coordinate').textContent()
  await expect.poll(() => page.locator('.canvas-coordinate').textContent()).not.toBe(firstTime)
  await expect.poll(async () => (await canvas.screenshot()).equals(firstFrame)).toBe(false)
  await page.getByRole('button', { name: /暂停实验/ }).click()
  await expect(page.getByRole('button', { name: /继续演化/ })).toBeEnabled()
  const pausedTime = await page.locator('.canvas-coordinate').textContent()
  await page.waitForTimeout(200)
  await expect(page.locator('.canvas-coordinate')).toHaveText(pausedTime!)
  await expect(cellName).toBeDisabled()
  await page.getByRole('button', { name: /继续演化/ }).click()
  await expect.poll(() => page.locator('.canvas-coordinate').textContent()).not.toBe(pausedTime)
})


test('困难模式通过真实 Worker 训练，并输出一条可复制的首窗诊断', async ({ page }) => {
  await page.addInitScript(() => {
    let seed = 42
    Math.random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296)
  })
  const reports: string[] = []
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('console', message => {
    if (message.text().startsWith('[deep-cell] ')) reports.push(message.text())
  })
  await page.goto('/')
  await page.getByRole('button', { name: /困难/ }).click()
  await page.getByRole('button', { name: /开始实验/ }).click()
  await page.getByRole('button', { name: '4×' }).click()
  await expect.poll(() => reports.length, { timeout: 20_000 }).toBe(1)
  await page.getByRole('button', { name: /暂停实验/ }).click()
  const report = JSON.parse(reports[0].slice('[deep-cell] '.length))
  expect(report.difficulty).toBe('hard')
  expect(report.seconds).toBeGreaterThanOrEqual(30)
  expect(report.roles.producer.gen).toBeGreaterThan(0)
  expect(report.roles['immune-t'].active).toBeGreaterThan(0)
  expect(report.roles.transporter.delivered).toBeGreaterThan(0)
  expect(reports).toHaveLength(1)
  expect(errors).toEqual([])
})
