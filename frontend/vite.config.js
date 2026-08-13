import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

// Vite config: inject backend URL via env, enable test via vitest.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const apiBase = env.VITE_API_BASE_URL || 'http://localhost:8000'

  return {
    plugins: [react()],
    server: {
      port: 5173,
      host: true,
      proxy: mode === 'development'
        ? {
            '/api': {
              target: apiBase,
              changeOrigin: true,
              rewrite: (p) => p.replace(/^\/api/, ''),
            },
          }
        : undefined,
    },
    build: {
      outDir: 'dist',
      sourcemap: false,
      target: 'es2020',
    },
    test: {
      globals: true,
      environment: 'jsdom',
      setupFiles: ['./src/test/setup.js'],
      include: ['src/**/*.test.{js,jsx,ts,tsx}'],
    },
  }
})
