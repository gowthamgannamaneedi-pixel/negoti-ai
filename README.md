# NegotiAI

A sales negotiation assistant. It helps a sales person answer objections, suggest discounts and write proposals and
follow-up emails, and it remembers what each customer said before.

**Live demo: https://negoti-ai-rho.vercel.app**

## Features

- AI negotiation chat using the Gemini API
- Customer list with the history of each deal
- Memory timeline of what was agreed and discussed
- Runtime dashboard showing how each request was handled

## Built with

React, Vite, a Vercel function and the Gemini API.

## Run it locally

```bash
npm install
echo "GEMINI_API_KEY=your-key" > .env
npm run dev
```

The key stays on the server: the browser talks to `api/gemini.js`, which calls Gemini. On Vercel, set `GEMINI_API_KEY` in the
project settings. Never give it a `VITE_` name, because those values can end up in the public website.
