# DentalAI Patient Frontend (React + Vite)

Local patient-facing conversational web UI that communicates exclusively with the local FastAPI backend (`http://127.0.0.1:8000`) via Vite's `/api` proxy — zero external AI APIs.

## Features
- Calm dental clinic conversational UI with persistent `localStorage` history & clear control
- Real-time backend status sidebar (RAG backend, clinic DB status, whether fine-tuned `LFM2.5-230M` weights are loaded)
- Prominent emergency warning banners for red-flag symptoms
- Expandable RAG/clinic source attribution cards
- Mobile-responsive layout

## Commands
```bash
cd frontend
npm install
npm run dev      # http://localhost:5173
npm run build    # production static build in dist/
```
