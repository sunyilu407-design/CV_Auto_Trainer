import { test, expect } from '@playwright/test'

// 登录页冒烟：使用 page.route 模拟 /api，不需要启动后端。
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.clear())
})

test('未登录时显示登录表单', async ({ page }) => {
  await page.goto('/')
  await expect(page.locator('input[type="password"]')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'CV Auto Trainer' })).toBeVisible()
})

test('登录失败时显示后端返回的错误信息', async ({ page }) => {
  await page.route('**/api/auth/login', (route) =>
    route.fulfill({ json: { code: 1, msg: 'bad credentials' } }),
  )
  await page.goto('/')
  await page.locator('input').first().fill('admin')
  await page.locator('input[type="password"]').fill('wrong')
  await page.locator('button[type="submit"]').click()
  await expect(page.getByText('bad credentials')).toBeVisible()
  await expect(page.locator('input[type="password"]')).toBeVisible()
})

test('登录成功后离开登录页', async ({ page }) => {
  await page.route('**/api/auth/login', (route) =>
    route.fulfill({ json: { code: 0, msg: 'ok', data: { token: 't', username: 'admin', role: 'admin' } } }),
  )
  // 只拦截后端接口（路径以 /api/ 开头），不要误伤 Vite 的 /src/api/*.ts 源码请求
  await page.route(
    (url) => url.pathname.startsWith('/api/'),
    (route) => {
      if (route.request().url().includes('/api/auth/login')) return route.fallback()
      return route.fulfill({ json: { code: 0, msg: 'ok', data: {} } })
    },
  )
  await page.goto('/')
  await page.locator('input').first().fill('admin')
  await page.locator('input[type="password"]').fill('secret')
  await page.locator('button[type="submit"]').click()
  await expect(page.locator('input[type="password"]')).toHaveCount(0)
})
