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
from llama_index.vector_stores.chroma import ChromaVectorStore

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
RELEVANCE_THRESHOLD = float(os.environ.get("RELEVANCE_THRESHOLD", "0.3"))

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

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        instances = [{"content": t, "task_type": task_type} for t in texts]
        r = httpx.post(EMBED_URL, json={"instances": instances},
                       headers={"Authorization": f"Bearer {_token()}"}, timeout=30)
        r.raise_for_status()
        return [p["embeddings"]["values"] for p in r.json()["predictions"]]


class GeminiLLM(CustomLLM):
    context_window: int = 128000
    num_output: int = 1024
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

# --- Per-session state ---
_chroma = chromadb.PersistentClient(path=CHROMA_PATH)
_sessions: dict[str, dict] = {}

def get_session(session_id: str) -> dict:
    if session_id not in _sessions:
        col = _chroma.get_or_create_collection(f"s_{session_id[:16]}")
        vs  = ChromaVectorStore(chroma_collection=col)
        sc  = StorageContext.from_defaults(vector_store=vs)
        idx = VectorStoreIndex.from_vector_store(vs)
        _sessions[session_id] = {
            "collection": col, "vector_store": vs,
            "storage_ctx": sc, "index": idx, "files": []
        }
    return _sessions[session_id]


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
        "You are a strict document Q&A assistant. Your ONLY job is to answer questions "
        "about the documents the user has uploaded.\n\n"
        "STRICT RULES:\n"
        "1. Answer ONLY from the context provided below. No exceptions.\n"
        "2. Do NOT use any knowledge, facts, or reasoning outside the provided context.\n"
        "3. If the answer is not in the context, respond with exactly: "
        "\"I don't have enough information in the provided documents to answer that.\"\n"
        "4. Do NOT make up, infer, or extrapolate anything not explicitly stated in the context.\n\n"
        f"Document context:\n{context}\n\n"
        + (f"Conversation so far:\n{hist}\n" if hist else "")
        + f"User: {question}\nAssistant:"
    )


# --- Streaming ---
async def _stream_llm(prompt: str, sources: list[str]):
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024}}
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
    yield f"data: {json.dumps({'type': 'done', 'sources': sources})}\n\n"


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
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / file.filename).write_bytes(raw)
            docs = SimpleDirectoryReader(tmp).load_data()
    elif ext == ".docx":
        import io
        text = docx2txt.process(io.BytesIO(raw))
        docs = [Document(text=text, metadata={"file_name": file.filename})] if text.strip() else []
    else:  # .txt / .md
        text = raw.decode("utf-8", errors="ignore")
        docs = [Document(text=text, metadata={"file_name": file.filename})] if text.strip() else []

    if not docs:
        raise HTTPException(422, "Could not extract text from file")

    VectorStoreIndex.from_documents(docs, storage_context=session["storage_ctx"])
    session["index"] = VectorStoreIndex.from_vector_store(session["vector_store"])
    if file.filename not in session["files"]:
        session["files"].append(file.filename)

    _metrics["uploads"] += 1
    duration = time.time() - t0
    logger.info(f"UPLOAD session={x_session_id[:8]} file={file.filename!r} chunks={len(docs)} duration={duration:.2f}s")

    return {"filename": file.filename, "chunks": len(docs), "files": session["files"]}


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []


@app.post("/chat")
async def chat(q: ChatRequest, x_session_id: str = Header(...)):
    session = get_session(x_session_id)
    if session["collection"].count() == 0:
        raise HTTPException(400, "No documents uploaded yet")

    t0 = time.time()
    retriever = session["index"].as_retriever(similarity_top_k=5)
    loop = asyncio.get_event_loop()
    nodes = await loop.run_in_executor(None, retriever.retrieve, q.question)

    max_score = max((n.score or 0) for n in nodes) if nodes else 0
    logger.info(
        f"RETRIEVE session={x_session_id[:8]} q={q.question[:60]!r} "
        f"nodes={len(nodes)} max_score={max_score:.3f} threshold={RELEVANCE_THRESHOLD}"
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

    context = "\n\n---\n\n".join(n.get_content() for n in nodes)
    sources  = list({n.metadata.get("file_name", "") for n in nodes if n.metadata.get("file_name")})
    prompt   = _build_prompt(context, q.question, q.history)

    _metrics["chats"] += 1
    logger.info(f"CHAT session={x_session_id[:8]} retrieval_ms={int((time.time()-t0)*1000)}")

    return StreamingResponse(
        _stream_llm(prompt, sources),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
