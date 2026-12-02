import os, json, time, logging, tempfile, subprocess, asyncio
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import httpx, docx2txt

import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.core.llms import CustomLLM, CompletionResponse, LLMMetadata
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.retrievers.bm25 import BM25Retriever

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PROJECT     = os.environ["GCP_PROJECT"]
LLM_MODEL   = os.environ.get("LLM_MODEL", "gemini-3.8-flash")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-004")
CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chroma_db")

LLM_URL        = f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/publishers/google/models/{LLM_MODEL}:generateContent"
LLM_STREAM_URL = f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/publishers/google/models/{LLM_MODEL}:streamGenerateContent?alt=sse"
EMBED_URL      = f"https://us-central1-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/us-central1/publishers/google/models/{EMBED_MODEL}:predict"

ALLOWED_EXTS = {".pdf", ".docx", ".txt", ".md"}
RELEVANCE_THRESHOLD = float(os.environ.get("RELEVANCE_THRESHOLD", "0.2"))

# Simple in-memory metrics
_metrics = {"uploads": 0, "chats": 0, "guardrail_blocks": 0, "errors": 0}

# --- Token cache (gcloud tokens are valid ~1h) ---
_tok_cache: dict = {"v": None, "exp": 0}

def _token() -> str:
    if _tok_cache["v"] and time.time() < _tok_cache["exp"] - 60:
        return _tok_cache["v"]
    tok = subprocess.check_output(["gcloud", "auth", "print-access-token"]).decode().strip()
    _tok_cache.update({"v": tok, "exp": time.time() + 3600})
    return tok


# --- Custom LlamaIndex classes (no ADC needed — uses gcloud token) ---
class VertexEmbedding(BaseEmbedding):
    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_DOCUMENT")[0]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed([query], "RETRIEVAL_QUERY")[0]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    # Override both sync and async batch — LlamaIndex's ingestion pipeline uses async path
    def get_text_embedding_batch(self, texts: list[str], show_progress: bool = False, **kwargs) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    async def aget_text_embedding_batch(self, texts: list[str], show_progress: bool = False, **kwargs) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        # Vertex AI limit: 250 instances per request — chunk into batches of 100
        # Strip control chars (pypdf injects binary junk) and cap at 3000 chars
        # 3000 chars ≈ 1500 Vertex tokens; keeps 8 chunks well under 20k limit
        import re
        def _clean(t: str) -> str:
            return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", t.strip())[:3000] or "."
        clean = [_clean(t) for t in texts]
        results = []
        # text-embedding-004 limit: 20k Vertex tokens/request
        # 800 LlamaIndex tokens ≈ 2100 Vertex tokens → max 8 chunks per batch
        for i in range(0, len(clean), 8):
            instances = [{"content": t, "task_type": task_type} for t in clean[i:i+100]]
            r = httpx.post(EMBED_URL, json={"instances": instances},
                           headers={"Authorization": f"Bearer {_token()}"}, timeout=60)
            if not r.is_success:
                logger.error(f"Vertex embed {r.status_code}: {r.text[:300]}")
            r.raise_for_status()
            results.extend(p["embeddings"]["values"] for p in r.json()["predictions"])
        return results


class GeminiLLM(CustomLLM):
    context_window: int = 128000
    num_output: int = 8192
    model_name: str = LLM_MODEL

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=self.context_window,
                           num_output=self.num_output, model_name=self.model_name)

    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": self.num_output}}
        r = httpx.post(LLM_URL, json=body,
                       headers={"Authorization": f"Bearer {_token()}"}, timeout=60)
        r.raise_for_status()
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        return CompletionResponse(text=text)

    def stream_complete(self, prompt: str, **kwargs: Any):
        raise NotImplementedError


Settings.llm = GeminiLLM()
Settings.embed_model = VertexEmbedding()
Settings.chunk_size = 800
Settings.chunk_overlap = 150
Settings.embed_batch_size = 100  # send 100 chunks per Vertex AI call

_node_parser = SentenceSplitter(chunk_size=Settings.chunk_size, chunk_overlap=Settings.chunk_overlap)

# --- Per-session state ---
_chroma = chromadb.PersistentClient(path=CHROMA_PATH)
_sessions: dict[str, dict] = {}

def get_session(session_id: str) -> dict:
    if session_id not in _sessions:
        col = _chroma.get_or_create_collection(f"s_{session_id[:16]}")
        # Rebuild BM25 nodes from persisted ChromaDB (survives server restarts)
        existing = col.get(include=["documents", "metadatas"])
        nodes = [
            TextNode(text=doc, metadata=meta or {})
            for doc, meta in zip(existing.get("documents") or [], existing.get("metadatas") or [])
            if doc and doc.strip()
        ]
        vs  = ChromaVectorStore(chroma_collection=col)
        sc  = StorageContext.from_defaults(vector_store=vs)
        idx = VectorStoreIndex.from_vector_store(vs)
        _sessions[session_id] = {
            "collection": col, "vector_store": vs,
            "storage_ctx": sc, "index": idx, "files": [], "nodes": nodes
        }
    return _sessions[session_id]


def _rrf_fuse(dense: list, session: dict, question: str, top_k: int = 5, K: int = 60) -> list:
    """Reciprocal Rank Fusion of dense + BM25 results."""
    # shortcut: rebuilds BM25 index on every call; fine for small doc sets
    bm25 = BM25Retriever.from_defaults(nodes=session["nodes"], similarity_top_k=top_k * 2)
    sparse = bm25.retrieve(question)
    scores: dict = {}
    for rank, n in enumerate(dense):
        nid = n.node.node_id
        scores.setdefault(nid, {"node": n, "s": 0.0})
        scores[nid]["s"] += 1 / (K + rank + 1)
    for rank, n in enumerate(sparse):
        nid = n.node.node_id
        scores.setdefault(nid, {"node": n, "s": 0.0})
        scores[nid]["s"] += 1 / (K + rank + 1)
    return [v["node"] for v in sorted(scores.values(), key=lambda x: x["s"], reverse=True)[:top_k]]


# --- Guardrail + prompt ---
_OFF_TOPIC_MSG = (
    "I can only answer questions about the documents you've uploaded. "
    "This question doesn't appear to be related to the content in your documents."
)

def _build_prompt(context: str, question: str, history: list[dict]) -> str:
    hist = "".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}\n"
        for m in history[-8:]
    )
    return (
        "You are a document Q&A assistant. Answer questions based on the provided document context.\n\n"
        "RULES:\n"
        "1. Base all answers on the context provided below.\n"
        "2. Light reasoning and inference from the context is allowed — e.g. summarising, comparing, or drawing conclusions that are clearly supported by the text.\n"
        "3. Do NOT introduce facts, opinions, or knowledge from outside the provided context.\n"
        "4. If the context does not contain enough information, respond with: "
        "\"I don't have enough information in the provided documents to answer that.\"\n\n"
        f"Document context:\n{context}\n\n"
        + (f"Conversation so far:\n{hist}\n" if hist else "")
        + f"User: {question}\nAssistant:"
    )


# --- Streaming ---
async def _stream_llm(prompt: str, sources: list[str], confidence: float):
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 8192}}
    token = _token()
    try:
        async with httpx.AsyncClient(timeout=90) as client:
            async with client.stream("POST", LLM_STREAM_URL, json=body,
                                     headers={"Authorization": f"Bearer {token}"}) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        try:
                            d = json.loads(line[5:].strip())
                            parts = d["candidates"][0]["content"].get("parts", [])
                            text = "".join(p.get("text", "") for p in parts)
                            if text:
                                yield f"data: {json.dumps({'type': 'token', 'text': text})}\n\n"
                        except (json.JSONDecodeError, KeyError, IndexError):
                            pass
    except Exception as e:
        _metrics["errors"] += 1
        logger.error(f"LLM stream error: {e}")
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
    yield f"data: {json.dumps({'type': 'done', 'sources': sources, 'confidence': round(confidence, 2)})}\n\n"


async def _refuse_stream(message: str):
    yield f"data: {json.dumps({'type': 'token', 'text': message})}\n\n"
    yield f"data: {json.dumps({'type': 'done', 'sources': []})}\n\n"


# --- App ---
app = FastAPI(title="DocChat", version="1.0.0")
app.add_middleware(CORSMiddleware,
                   allow_origins=[os.environ.get("CORS_ORIGIN", "*")],
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "model": LLM_MODEL, "embed_model": EMBED_MODEL}


@app.get("/metrics")
def metrics():
    return _metrics


@app.get("/session/{session_id}/files")
def session_files(session_id: str):
    return {"files": get_session(session_id)["files"]}


@app.post("/upload")
async def upload(file: UploadFile, x_session_id: str = Header(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(400, f"Unsupported format. Allowed: {', '.join(sorted(ALLOWED_EXTS))}")

    t0 = time.time()
    session = get_session(x_session_id)
    raw = await file.read()

    if ext == ".pdf":
        import fitz  # pymupdf — cleaner extraction than pypdf/SimpleDirectoryReader
        pdf = fitz.open(stream=raw, filetype="pdf")
        text = "\n".join(page.get_text() for page in pdf)
        docs = [Document(text=text, metadata={"file_name": file.filename})] if text.strip() else []
    elif ext == ".docx":
        import io
        text = docx2txt.process(io.BytesIO(raw))
        docs = [Document(text=text, metadata={"file_name": file.filename})] if text.strip() else []
    else:  # .txt / .md
        text = raw.decode("utf-8", errors="ignore")
        docs = [Document(text=text, metadata={"file_name": file.filename})] if text.strip() else []

    if not docs:
        raise HTTPException(422, "Could not extract text from file")

    nodes = _node_parser.get_nodes_from_documents(docs)
    session["nodes"].extend(nodes)
    VectorStoreIndex(nodes, storage_context=session["storage_ctx"])
    session["index"] = VectorStoreIndex.from_vector_store(session["vector_store"])
    if file.filename not in session["files"]:
        session["files"].append(file.filename)

    _metrics["uploads"] += 1
    duration = time.time() - t0
    logger.info(f"UPLOAD session={x_session_id[:8]} file={file.filename!r} chunks={len(nodes)} duration={duration:.2f}s")

    return {"filename": file.filename, "chunks": len(nodes), "files": session["files"]}


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []


@app.post("/chat")
async def chat(q: ChatRequest, x_session_id: str = Header(...)):
    session = get_session(x_session_id)
    if session["collection"].count() == 0:
        raise HTTPException(400, "No documents uploaded yet")

    t0 = time.time()
    loop = asyncio.get_event_loop()

    # Dense retrieval — score used for guardrail (cosine range 0-1)
    total = session["collection"].count()
    dense_retriever = session["index"].as_retriever(similarity_top_k=max(10, total))
    dense_nodes = await loop.run_in_executor(None, dense_retriever.retrieve, q.question)

    max_score = max((n.score or 0) for n in dense_nodes) if dense_nodes else 0
    logger.info(
        f"RETRIEVE session={x_session_id[:8]} q={q.question[:60]!r} "
        f"dense={len(dense_nodes)} max_score={max_score:.3f} threshold={RELEVANCE_THRESHOLD}"
    )

    # Guardrail: refuse off-topic questions before hitting the LLM
    if max_score < RELEVANCE_THRESHOLD:
        _metrics["guardrail_blocks"] += 1
        logger.info(f"GUARDRAIL blocked session={x_session_id[:8]} score={max_score:.3f}")
        return StreamingResponse(
            _refuse_stream(_OFF_TOPIC_MSG),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Use all chunks when collection is small; otherwise hybrid top-8
    total = session["collection"].count()
    if total <= 20:
        nodes = _rrf_fuse(dense_nodes, session, q.question, top_k=total) if session["nodes"] else dense_nodes
    else:
        nodes = _rrf_fuse(dense_nodes, session, q.question, top_k=8) if session["nodes"] else dense_nodes[:8]

    context = "\n\n---\n\n".join(n.get_content() for n in nodes)
    sources  = list({n.metadata.get("file_name", "") for n in nodes if n.metadata.get("file_name")})
    prompt   = _build_prompt(context, q.question, q.history)

    _metrics["chats"] += 1
    hybrid = "yes" if session["nodes"] else "no"
    logger.info(f"CHAT session={x_session_id[:8]} hybrid={hybrid} retrieval_ms={int((time.time()-t0)*1000)}")

    return StreamingResponse(
        _stream_llm(prompt, sources, max_score),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
