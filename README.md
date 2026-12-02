# DocChat — Chat With Your Documents

A fullstack RAG application that lets you upload documents and ask questions about them. Built with LlamaIndex, Gemini 3.8 Flash, and ChromaDB.

---

## Quick Setup

**Prerequisites:** Node 20+, Python 3.10+, GCP account with Vertex AI enabled

```bash
# 1. Clone and configure
cp .env.example .env              # already filled for GCP project my-first-project-ed25a
cp frontend/.env.example frontend/.env

# 2. Backend
cd backend
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000

# 3. Frontend (new terminal)
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Upload a PDF, DOCX, TXT, or MD file, then ask questions.

**Docker (requires ADC setup first):**
```bash
gcloud auth application-default login
gcloud auth application-default set-quota-project my-first-project-ed25a
docker compose up
```

**Run tests:**
```bash
cd backend
pip install -r requirements-dev.txt
pytest tests/ -v
```

---

## Architecture

```
Browser (React + Vite)
    │  REST + SSE streaming
    ▼
FastAPI backend (Python 3.13)
    │
    ├── Upload flow:
    │   File → text extraction (pypdf / docx2txt / plain) 
    │        → LlamaIndex chunker (800 tok / 150 overlap)
    │        → Vertex AI text-embedding-004 (768-dim)
    │        → ChromaDB (persistent, per-session collection)
    │
    └── Chat flow:
        Question → embed → ChromaDB cosine retrieval (top-5)
                 → relevance guardrail (score threshold)
                 → Gemini 3.8 Flash streaming
                 → SSE token stream to browser
```

**Per-session isolation:** each browser session gets its own UUID (stored in localStorage) which maps to a separate ChromaDB collection. Sessions survive page refreshes; a "New Chat" creates a new UUID and collection.

---

## Productionising on GCP

| Concern | Local | Production |
|---|---|---|
| Auth | `gcloud auth print-access-token` subprocess | Workload Identity on Cloud Run — no key files |
| Vector DB | ChromaDB (local disk) | Vertex AI Vector Search or AlloyDB pgvector |
| LLM | Gemini via REST | Same, but behind VPC Service Controls |
| Deployment | Docker Compose | Cloud Run (backend) + Firebase Hosting (frontend) |
| Secrets | `.env` file | Secret Manager |
| Sessions | In-memory dict | Firestore or Redis (session docs persist in vector DB already) |
| Observability | `logging` + `/metrics` endpoint | Cloud Logging + Cloud Monitoring custom metrics |
| Scaling | Single process | Cloud Run autoscaling; ChromaDB → managed vector DB for horizontal scale |

The main blocker to containerise right now is the `gcloud auth print-access-token` subprocess. That gets replaced with ADC + Workload Identity in Cloud Run, which is cleaner and more secure.

---

## RAG / LLM Decisions

### LLM: Gemini 3.8 Flash
I chose Gemini 3.8 Flash over GPT-4o and Claude Sonnet for one practical reason: I have GCP credits and no OpenAI/Anthropic billing set up. Beyond that, it's a strong choice — fast, cheap, 1M token context window, and the streaming API is well-documented. The tradeoff is vendor lock-in to GCP, but for a demo that runs on GCP infrastructure anyway, this is acceptable.

### Embedding: text-embedding-004
768-dimensional, strong MTEB benchmark scores, available on the same GCP project. I considered using a local model (sentence-transformers) to avoid the API round-trip, but the latency difference is minimal for a demo and I'd rather not ship a 400MB model binary.

### Vector DB: ChromaDB
I wanted zero-infra for this. ChromaDB runs in-process, persists to disk, and can be swapped for Pinecone or Vertex AI Vector Search by changing one class. The tradeoff: it doesn't scale horizontally and has no managed backups. Acceptable for a demo; noted in the productionising section.

### Orchestration: LlamaIndex
I considered LangChain but found LlamaIndex's retrieval abstractions cleaner for this use case. It handles chunking, embedding batching, and the retriever interface well. I'm using it only for the retrieval half — the LLM call is done directly via the streaming REST API because LlamaIndex's built-in streaming support for custom LLM classes requires more setup than it's worth here.

### Chunking: 800 tokens / 150 overlap
Standard starting point. The 150-token overlap prevents answers from being split across chunk boundaries. I'd move to semantic chunking (splitting on sentence boundaries rather than token count) with more time — it produces cleaner retrievals for prose documents.

### Retrieval: top-5 cosine similarity
Top-5 gives enough context without overwhelming the prompt. I haven't added a reranker (e.g., Cohere Rerank or a CrossEncoder), which would meaningfully improve precision — that's the next thing I'd add.

### Context management
History is capped at the last 8 messages to keep the prompt under control. The full document context (top-5 chunks × ~800 tokens) fits comfortably within Gemini's 1M context window, so I'm not doing any dynamic context compression.

### Prompt engineering
Strict instruction-following prompt: answer only from context, refuse if the answer isn't there. Tested with off-topic questions — the LLM respects it. I added a score-based guardrail upstream of the LLM as a belt-and-suspenders measure: if retrieved chunks score below 0.3 cosine similarity, the question is refused before the LLM is even called. This prevents hallucinations from low-quality retrievals and saves latency.

### Guardrails
Two layers:
1. **Retrieval score threshold** (`RELEVANCE_THRESHOLD=0.3`): blocks obviously off-topic questions before the LLM call.
2. **System prompt**: instructs the LLM to refuse if the answer isn't in the context.

What I skipped: input sanitisation for prompt injection, PII detection, toxicity filtering. These matter in production.

### Observability
Structured log lines for every upload and chat request (session ID, file, chunk count, retrieval scores, latency). A `/metrics` endpoint exposes a simple counter for uploads, chats, and guardrail blocks. In production I'd push these to Cloud Monitoring and add trace IDs for distributed tracing.

### Quality controls
Not implemented beyond the guardrail. With more time: answer confidence scoring, retrieval evaluation (RAGAS), A/B testing prompts.

---

## Key Technical Decisions

**Why custom LlamaIndex LLM/embedding classes instead of the official Vertex AI integrations?**
The official `llama-index-llms-vertex` and `llama-index-embeddings-vertex` packages require Application Default Credentials (ADC) with a quota project configured, and they make validation API calls at class construction time. My GCP setup uses `gcloud auth login` (user credentials) without ADC configured. Rather than add a setup step that breaks the "quick setup" goal, I wrote thin wrappers that call `gcloud auth print-access-token` — the same approach my existing `vgem` script uses. Tokens are cached for 1 hour. In Docker/Cloud Run this gets replaced with Workload Identity, which is strictly better.

**Why SSE streaming instead of WebSockets?**
SSE is simpler for a one-way server-to-client stream. The client only sends one message (the question); everything after is server output. WebSockets add handshake complexity for no gain here.

**Why per-session ChromaDB collections instead of one shared collection?**
Isolation. If two users upload different documents, their questions should only retrieve from their own documents. A shared collection with metadata filtering would work but requires careful filtering on every query. Separate collections is simpler and correct by default.

---

## Engineering Standards

**Followed:**
- Single-responsibility endpoints (upload, chat, health, metrics are separate)
- Environment-based configuration (`.env` for all tuneable values)
- Containerised with Docker Compose
- Meaningful log lines on every request with session ID, latency, and key metrics
- Tests for routing, validation, and guardrail behaviour
- `.gitignore` excludes secrets, vector DB, and virtual env

**Skipped (and why):**
- **Comprehensive test coverage:** I have tests for the critical paths (validation, guardrail, error responses) but not integration tests that hit real Vertex AI — those require credentials in CI, which I haven't wired up.
- **Auth/rate limiting:** Not in scope for a demo. In production: Firebase Auth or Supabase for user sessions, rate limiting on the `/chat` endpoint.
- **Input validation beyond format check:** No max file size enforcement, no PDF page limit, no question length cap.
- **Reranker:** Would improve retrieval quality meaningfully. Skipped for time.

---

## How I Used AI Tools

I used Claude Code as a pair programmer throughout this build. Here's specifically how:

- **Scaffolding:** Generated the initial FastAPI + Vite + Docker structure, which I then reshaped significantly — the original version used the official LlamaIndex Vertex classes, which broke on my credentials setup.
- **Debugging:** When LlamaIndex's `SimpleDirectoryReader` silently read DOCX as raw binary instead of text, I used Claude to identify the root cause (missing reader registration) and fix it by extracting text explicitly with `docx2txt`.
- **Boilerplate reduction:** React component structure, Tailwind styling, SSE parsing loop in the frontend.

**What I did NOT let AI do:**
- Architecture decisions (session isolation, streaming approach, guardrail design)
- Tech stack choices and their tradeoffs (explained above)
- This README — the reasoning here is mine

My rule with AI coding assistants: use them to write code I already know how to write but would take time, not to make decisions I haven't thought through. The diff review before accepting any change is non-negotiable.

---

## What I'd Do Differently With More Time

1. **Reranker:** Add a CrossEncoder reranker (or Cohere Rerank API) after initial retrieval. The difference in answer quality for ambiguous questions is significant.
2. **Semantic chunking:** Replace token-count chunking with sentence-boundary chunking. Keeps related ideas together and improves retrieval precision.
3. **Hybrid search:** Combine semantic search with BM25 keyword search and merge results. Handles exact-match queries (names, codes, dates) much better than pure embedding retrieval.
4. **Eval pipeline:** Set up RAGAS to measure faithfulness, answer relevance, and context precision against a golden QA set. Right now I'm eyeballing quality.
5. **Proper auth:** Firebase Auth so sessions are tied to users, not browser UUIDs. Documents persist across devices.
6. **Streaming backpressure:** The current SSE implementation buffers the full LLM response in one go from Gemini's streaming API. Under load, this needs proper async backpressure handling.
7. **Multi-file context in one upload:** Currently each file is a separate upload request. A drag-and-drop multi-file upload that batches them would be better UX.
