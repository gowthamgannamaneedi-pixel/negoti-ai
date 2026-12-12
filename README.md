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

React, Vite and the Gemini API.

## Run it locally

```bash
npm install
echo "VITE_GEMINI_API_KEY=your-key" > .env
npm run dev
```

`VITE_` values are visible to anyone who opens the site, so use a restricted key for demos only.
