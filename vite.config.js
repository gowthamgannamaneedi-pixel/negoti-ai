import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import gemini from './api/gemini.js'

// Runs api/gemini.js during `npm run dev`; on Vercel it is a serverless function.
const localApi = (mode) => ({
  name: 'local-api',
  configureServer(server) {
    process.env.GEMINI_API_KEY ||= loadEnv(mode, process.cwd(), '').GEMINI_API_KEY || ''
    server.middlewares.use('/api/gemini', async (req, res) => {
      let body = ''
      for await (const chunk of req) body += chunk
      try { req.body = JSON.parse(body || '{}') } catch { req.body = {} }
      res.status = (code) => { res.statusCode = code; return res }
      res.json = (data) => { res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(data)) }
      await gemini(req, res)
    })
  },
})

// https://vite.dev/config/
export default defineConfig(({ mode }) => ({
  plugins: [react(), localApi(mode)],
}))
