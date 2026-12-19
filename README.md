# LLM Service (Lab 1, Milestone M1)

A FastAPI backend that puts one reliable API in front of three free AI models (Gemini, Groq, NVIDIA). If one model fails, the next one answers. A small web page (light and dark theme) talks to it.

## Features
- `POST /chat`: answer streamed word by word (Server-Sent Events)
- `POST /extract`: messy text in, clean JSON out (`name`, `amount`, `currency`, `date`)
- Automatic fallback Gemini, then Groq, then NVIDIA, including timeouts and quota errors
- In-memory response cache (saved answers cost no quota)
- `GET /health` and `GET /status`; CORS limited to your Vercel site; keys only in environment variables
- Chat page with streaming, loading indicator, wake-up message, errors, clear button, and an Extract tab with JSON output
- Automated tests, benchmark script, Dockerfile, Docker Compose, `render.yaml`, GitHub Actions workflow

## Architecture
```
Browser (Vercel page) --HTTPS/SSE--> FastAPI on Render --> Gemini
                                        |  cache            \-> Groq   (if Gemini fails)
                                        |  fallback router   \-> NVIDIA (if Groq fails)
```

## Directory structure
```
main.py                 entry point (uvicorn main:app)
app/config.py           environment variables
app/main.py             API endpoints, request/response models
app/llm.py              providers + fallback router
app/cache.py            TTL cache
tests/                  pytest suite (mocked providers)
benchmark.py            real latency measurement
frontend/               chat page (public/index.html, build.js, vercel.json)
Dockerfile  docker-compose.yml  render.yaml  .env.example
```

## Technology stack
Python 3.12, FastAPI, httpx, Pydantic, pytest. Frontend: plain HTML, CSS and JavaScript. Hosting: Render (backend), Vercel (frontend).

## Installation and environment variables
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # paste your keys
```
| Variable | Meaning |
|---|---|
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY` | Provider keys (a provider without a key is skipped) |
| `GEMINI_MODEL`, `GROQ_MODEL`, `NVIDIA_MODEL` | Optional model overrides |
| `PROVIDER_ORDER` | Default `gemini,groq,nvidia` |
| `ALLOWED_ORIGINS` | Comma-separated sites allowed by CORS (your Vercel URL) |
| `CACHE_TTL_SECONDS`, `CACHE_MAX_ITEMS`, `COOLDOWN_SECONDS` | Cache and fallback tuning |

## Run the backend
```bash
uvicorn main:app --reload        # http://localhost:8000/docs
```
## Run the frontend
```bash
python -m http.server 3000 --directory frontend/public     # http://localhost:3000
```
(The page uses `frontend/public/config.js`, which points to `http://localhost:8000` locally.)

## API
| Endpoint | Body | Result |
|---|---|---|
| `POST /chat` | `{"message": "...", "history": [{"role","content"}], "provider": "groq"?, "use_cache": true}` | `text/event-stream` of `data: {json}` frames: `meta`, `token`, `fallback`, `reset`, `done`, `error` |
| `POST /extract` | `{"text": "..."}` | `{"data": {name, amount, currency, date}, "provider", "model", "cached", "latency_ms", "fallbacks"}` |
| `GET /health` | | `{"status": "ok"}` |
| `GET /status` | | providers (configured, cooling down) and cache stats |

Status codes: 200 OK, 422 invalid request, 503 no provider configured, 502 every provider failed (`/extract`; `/chat` sends an `error` event because the stream has already started).

## Provider fallback
Providers are tried in order. A provider that errors, times out (30 s), hits a quota (HTTP 429) or returns empty or invalid output is skipped and the next one is used. A failed provider is tried last for 60 seconds. If a model dies mid-answer, the server switches and sends `reset` so the page restarts the text.

## Caching
Key = endpoint + provider + normalised message (case and spacing ignored). Entries last 1 hour, at most 200. The cache is in memory, so it clears on restart or sleep.

## Benchmark results
`python benchmark.py --write-readme` fills the table below with real measurements.
<!-- BENCH:START -->
Measured 2026-12-17 against `http://localhost:8000`, average of 3 runs per provider.

| Provider | Model | Status | First word (s) | Full /chat (s) | /extract (s) | Error |
|---|---|---|---|---|---|---|
| gemini | gemini-2.5-flash | failure | - | - | - | All AI providers failed. Try again in a minute. |
| groq | openai/gpt-oss-120b | success | 3.19 | 3.39 | 3.23 | - |
| nvidia | nvidia/nemotron-3.5-lightning-30b-a3b | success | 4.53 | 4.87 | 6.39 | - |
<!-- BENCH:END -->

## Testing
```bash
pytest -q
```
The tests mock the three providers (no network, no keys). They cover startup, health, chat streaming, extract, each provider's request, fallback, cache, invalid requests, API failures, CORS, and a static check that the web page matches the backend. The page itself is not browser-tested.

Real integration test: put real keys in `.env`, run the server, then `python benchmark.py` and `curl -N -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{"message":"Hello"}'`.

## Docker
```bash
docker build -t llm-service . && docker run --rm -p 8000:8000 --env-file .env llm-service
docker compose up --build        # backend :8000 + page :3000
```

## Deploy on Render
Push to GitHub, then New, Web Service (or Blueprint using `render.yaml`). Free instance, Python runtime. Build: `pip install -r requirements.txt`. Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`. Add the three API keys and `ALLOWED_ORIGINS` under Environment. The free instance sleeps after 15 minutes; the first request then takes about a minute.

## Deploy on Vercel
Import the repo, set Root Directory to `frontend`, add environment variable `API_URL` = your Render URL, deploy. Then put the Vercel URL in `ALLOWED_ORIGINS` on Render.

## Screenshots
Add your own images to `docs/screenshots/` (chat in light and dark mode, extract tab) and link them here.

## Troubleshooting
- Page shows "Could not reach the server": wait a minute (Render waking up), or check `API_URL` and `ALLOWED_ORIGINS` (no trailing slash).
- Browser console CORS error: your exact Vercel URL is missing from `ALLOWED_ORIGINS`.
- "model not found": set `GEMINI_MODEL`, `GROQ_MODEL` or `NVIDIA_MODEL` to a current model.
- 503 "No LLM provider is configured": no API keys are set.
- Answers repeat instantly: that is the cache (send `"use_cache": false`).


---

# Lab 2 – Chat with Your Document (M2)

## Overview

Lab 2 extends the LLM Service with Retrieval-Augmented Generation (RAG). Users can upload or index a PDF document and ask questions based on its content.

## RAG Architecture

```text
PDF Document
     |
     v
PDF Parser
     |
     v
Text Chunking
(120 words, 30-word overlap)
     |
     v
Embedding Generation
     |
     v
FAISS Vector Store
     |
     +------------------+
     |                  |
     v                  v
 Vector Search      BM25 Search
     |                  |
     +--------+---------+
              |
              v
     Reciprocal Rank Fusion
              |
              v
       Top 20 Candidates
              |
              v
         Reranker
              |
              v
        Top 5 Chunks
              |
              v
       LLM Answer Generation
              |
              v
       Answer with Citations
```

## RAG Components

| Component | Implementation |
|---|---|
| PDF parsing | PyMuPDF |
| Chunking | 120 words with 30-word overlap |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | FAISS |
| Keyword retrieval | BM25 |
| Hybrid retrieval | Reciprocal Rank Fusion (RRF) |
| Reranking | Cross-Encoder |
| Final retrieval | Top 5 chunks from top 20 candidates |

## Document Question Answering API

### POST /answer

Accepts a question and retrieves relevant information from the indexed document.

Example request:

```json
{
  "question": "What are the three most important criteria for an effective network?"
}
```

The endpoint generates an answer using retrieved document content and provides page citations.

## Evaluation

The project includes 30 golden questions in:

`evaluation/golden_questions.json`

Run the evaluation:

```bash
python -m evaluation.evaluate
```

Run the first 10 questions:

```bash
python -m evaluation.evaluate --limit 10
```

Evaluation results are saved to:

`evaluation/results.json`

### Evaluation results

| Retrieval method | Keyword recall |
|---|---:|
| Baseline vector search | 93.70% |
| Improved hybrid retrieval and reranking | 94.54% |

Improvement: 0.83 percentage points.

*These are keyword coverage measurements from the evaluation run, not a measure of factual answer accuracy.*

## Automated Testing

Run the test suite:

```bash
pytest -q
```

GitHub Actions runs automated tests and a 10-question RAG evaluation.


