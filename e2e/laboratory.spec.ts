import { expect, test } from '@playwright/test'

test('配置并运行一场细胞实验', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: /让生命/ })).toBeVisible()
  await expect(page.getByLabel('细胞实验画布')).toBeVisible()
  await page.getByRole('button', { name: /开始实验/ }).click()
  await expect(page.getByRole('button', { name: /暂停实验/ })).toBeVisible()
  await expect(page.getByLabel('名称')).toBeDisabled()
  await page.getByRole('button', { name: /暂停实验/ }).click()
  await expect(page.getByRole('button', { name: /继续演化/ })).toBeEnabled()
})
