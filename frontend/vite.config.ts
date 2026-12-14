import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'fs'
import path from 'path'

// Windows 下盘符大小写不一致（f:\ vs F:\）会导致 Rollup 将同一 store 打包两份，
// 用 realpathSync.native 统一为系统规范路径，彻底避免 Zustand store 重复实例化。
const canonicalRoot = fs.realpathSync.native(__dirname)

export default defineConfig({
  root: canonicalRoot,
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(canonicalRoot, './src'),
    },
  },
  server: {
    port: 5173,
    host: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
