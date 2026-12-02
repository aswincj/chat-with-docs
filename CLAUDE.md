# Chat With Your Docs — CLAUDE.md

## Stack
- **Backend**: FastAPI + LlamaIndex + ChromaDB + Vertex AI (text-embedding-004) + Gemini (gemini-3.8-flash)
- **Frontend**: React + Vite + Tailwind CSS
- **Auth**: `gcloud auth print-access-token` (no service account key in repo)

## Running locally
```bash
# Backend
cd backend && .venv/bin/uvicorn main:app --port 8000

# Frontend
cd frontend && npm run dev
```

## Environment variables (backend/.env — never committed)
```
GCP_PROJECT=<your-project-id>
LLM_MODEL=gemini-3.8-flash          # optional override
EMBED_MODEL=text-embedding-004       # optional override
CORS_ORIGIN=http://localhost:5173    # optional, defaults to *
RELEVANCE_THRESHOLD=0.2              # optional, guardrail cutoff
```

## Architecture decisions
- **PDF extraction**: pymupdf (fitz) — pypdf produced binary junk that inflated Vertex token counts
- **Embeddings**: batched 8 chunks per Vertex AI call (20k token limit); chunks capped at 3000 chars after control-char stripping
- **Retrieval**: hybrid — dense cosine (ChromaDB) + BM25 fused with Reciprocal Rank Fusion (RRF); small collections (≤20 chunks) send all chunks to the LLM
- **Prompt**: allows light inference/comparison grounded in context; blocks outside knowledge
- **Confidence badge**: cosine similarity score from dense retrieval; thresholds High≥0.6 / Medium≥0.4 / Low<0.4
- **Sessions**: per-session ChromaDB collections; frontend persists sessions in localStorage

## What's gitignored
- `backend/.env` — GCP project ID and any overrides
- `backend/chroma_db/` — vector store data
- `backend/.venv/` — Python virtualenv
- `frontend/.env` — VITE_API_URL
