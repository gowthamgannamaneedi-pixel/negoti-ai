// Talks to Gemini from the server, so the API key never reaches the browser.
const MODELS = new Set(['gemini-2.5-flash'])
const MAX_CHARS = 60000
const PER_MINUTE = 15
const recent = new Map()

function tooMany(ip) {
  const now = Date.now()
  const calls = (recent.get(ip) || []).filter((t) => now - t < 60000)
  calls.push(now)
  if (recent.size > 5000) recent.clear()
  recent.set(ip, calls)
  return calls.length > PER_MINUTE
}

export default async function handler(req, res) {
  const fail = (status, message) => res.status(status).json({ error: { message } })
  if (req.method !== 'POST') return fail(405, 'Use POST')

  // Only the app's own pages may use the key.
  const { origin, host } = req.headers
  if (!origin || !URL.canParse(origin) || new URL(origin).host !== host) return fail(403, 'Not allowed')

  const ip = String(req.headers['x-forwarded-for'] || 'local').split(',')[0].trim()
  if (tooMany(ip)) return fail(429, 'Too many requests. Please wait a minute.')

  const key = process.env.GEMINI_API_KEY || process.env.VITE_GEMINI_API_KEY
  if (!key) return fail(503, 'The AI key is not set on the server.')

  const { model, systemPrompt, contents } = req.body || {}
  if (!MODELS.has(model) || typeof systemPrompt !== 'string' || !Array.isArray(contents) || !contents.length) return fail(400, 'Bad request')
  if (JSON.stringify(req.body).length > MAX_CHARS) return fail(413, 'The conversation is too long. Clear it and try again.')

  try {
    const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
      body: JSON.stringify({
        system_instruction: { parts: [{ text: systemPrompt }] },
        contents,
        generationConfig: { temperature: 0.75, maxOutputTokens: 2048, topP: 0.95 },
        safetySettings: ['HARASSMENT', 'HATE_SPEECH', 'SEXUALLY_EXPLICIT', 'DANGEROUS_CONTENT'].map((c) => ({ category: `HARM_CATEGORY_${c}`, threshold: 'BLOCK_NONE' })),
      }),
    })
    const data = await r.json().catch(() => ({}))
    if (r.ok) return res.status(200).json({ candidates: data.candidates, usageMetadata: data.usageMetadata })
    console.error('Gemini error', r.status, data?.error?.status)
    if (r.status === 429) return fail(429, 'The AI is busy. Please try again in a minute.')
    return fail(502, 'The AI service refused the request. Check the key on the server.')
  } catch {
    return fail(502, 'The AI service could not be reached.')
  }
}
