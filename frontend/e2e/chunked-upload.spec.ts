import { test, expect, type Page, type Route } from '@playwright/test'

// 在 Vite dev server 页面上下文里直接调用 filesApi，后端全部用 page.route 模拟。
const MB = 1024 * 1024

interface Calls {
  init: number
  status: number
  puts: number[]
  complete: number
  upload: number
}

async function mockBackend(page: Page, opts: { failChunk?: number } = {}) {
  const calls: Calls = { init: 0, status: 0, puts: [], complete: 0, upload: 0 }
  const received = new Set<number>()
  let totalChunks = 3
  let failing = opts.failChunk !== undefined

  const ok = (route: Route, data: unknown) => route.fulfill({ json: { code: 0, msg: 'ok', data } })

  await page.route((u) => u.pathname.startsWith('/api/files/'), async (route) => {
    const url = new URL(route.request().url())
    const method = route.request().method()
    const p = url.pathname
    if (p === '/api/files/chunked/init' && method === 'POST') {
      calls.init++
      const body = route.request().postDataJSON() as { total_size: number; chunk_size: number }
      totalChunks = Math.ceil(body.total_size / body.chunk_size)
      return ok(route, { upload_id: 'a'.repeat(32), total_chunks: totalChunks })
    }
    const chunk = p.match(/\/chunk\/(\d+)$/)
    if (chunk && method === 'PUT') {
      const i = Number(chunk[1])
      calls.puts.push(i)
      if (failing && i === opts.failChunk) return route.fulfill({ status: 500, body: 'boom' })
      received.add(i)
      return ok(route, { index: i })
    }
    if (p.endsWith('/complete') && method === 'POST') {
      calls.complete++
      return ok(route, { path: '/uploads/t1/videos/v.mp4' })
    }
    if (p.startsWith('/api/files/chunked/') && method === 'GET') {
      calls.status++
      return ok(route, { received: [...received].sort(), total_chunks: totalChunks })
    }
    if (p === '/api/files/upload' && method === 'POST') {
      calls.upload++
      return ok(route, { path: '/uploads/t1/images/a.jpg' })
    }
    return route.fulfill({ status: 404, json: { detail: 'unmocked' } })
  })
  return { calls, stopFailing: () => { failing = false } }
}

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.clear())
  await page.goto('/')
})

test('分块上传：某块持续失败后可从断点续传，不重传已成功的块', async ({ page }) => {
  const { calls, stopFailing } = await mockBackend(page, { failChunk: 1 })

  const run = () =>
    page.evaluate(async () => {
      const { filesApi } = await import('/src/api/backend.ts')
      const file = new File([new Uint8Array(17 * 1024 * 1024)], 'v.mp4', { lastModified: 1 })
      try {
        const r = await filesApi.uploadChunked('t1', file, 'videos')
        return { ok: true, path: r.path }
      } catch (e) {
        return { ok: false, error: String(e) }
      }
    })

  const first = await run()
  expect(first.ok).toBe(false)
  expect(calls.puts).toEqual([0, 1, 1, 1]) // 块 0 成功；块 1 重试 3 次后放弃
  expect(calls.complete).toBe(0)

  stopFailing()
  calls.puts.length = 0
  const second = await run()
  expect(second).toEqual({ ok: true, path: '/uploads/t1/videos/v.mp4' })
  expect(calls.init).toBe(1) // 第二次没有重新 init，而是沿用同一会话
  expect(calls.status).toBe(1)
  expect(calls.puts).toEqual([1, 2]) // 只补传缺失的块
  expect(calls.complete).toBe(1)
})

test('uploadAuto：小文件走原接口，大文件走分块', async ({ page }) => {
  const { calls } = await mockBackend(page)
  const result = await page.evaluate(async (mb) => {
    const { filesApi, CHUNKED_UPLOAD_THRESHOLD } = await import('/src/api/backend.ts')
    await filesApi.uploadAuto('t1', new File([new Uint8Array(1024)], 'a.jpg'), 'images')
    const afterSmall = { threshold: CHUNKED_UPLOAD_THRESHOLD }
    await filesApi.uploadAuto('t1', new File([new Uint8Array(33 * mb)], 'big.mp4', { lastModified: 2 }), 'videos')
    return afterSmall
  }, MB)
  expect(result.threshold).toBe(32 * MB)
  expect(calls.upload).toBe(1)
  expect(calls.init).toBe(1)
  expect(calls.complete).toBe(1)
})
