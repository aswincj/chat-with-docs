"""
API tests — exercises routing, validation, guardrail, and format rejection
without hitting Vertex AI (embedding calls are mocked).
"""
import sys, os, io
from unittest.mock import patch, MagicMock

os.environ.setdefault("GCP_PROJECT", "test-project")
os.environ.setdefault("CHROMA_PATH", "/tmp/test-chroma-docchat")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from fastapi.testclient import TestClient

FAKE_EMBEDDING = [0.1] * 768

def _mock_embed_response(_url, **_kw):
    m = MagicMock()
    m.raise_for_status = lambda: None
    m.json.return_value = {"predictions": [{"embeddings": {"values": FAKE_EMBEDDING}}]}
    return m


@pytest.fixture(scope="module")
def client():
    with patch("main._token", return_value="fake-token"), \
         patch("main.httpx.post", side_effect=_mock_embed_response):
        from main import app
        yield TestClient(app)


# ── basic endpoints ──────────────────────────────────────────────────────────

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "uploads" in r.json()


def test_session_files_empty(client):
    r = client.get("/session/new-session-id/files")
    assert r.status_code == 200
    assert r.json()["files"] == []


# ── upload ───────────────────────────────────────────────────────────────────

def test_upload_rejects_unsupported_format(client):
    r = client.post(
        "/upload",
        files={"file": ("photo.jpg", b"fake-image-data", "image/jpeg")},
        headers={"x-session-id": "test-session"},
    )
    assert r.status_code == 400
    assert "Unsupported" in r.json()["detail"]


def test_upload_txt_success(client):
    content = b"Artificial intelligence is transforming the world. This document is about AI and machine learning."
    with patch("main._token", return_value="fake-token"), \
         patch("main.httpx.post", side_effect=_mock_embed_response):
        r = client.post(
            "/upload",
            files={"file": ("notes.txt", content, "text/plain")},
            headers={"x-session-id": "test-upload-session"},
        )
    assert r.status_code == 200
    data = r.json()
    assert data["filename"] == "notes.txt"
    assert data["chunks"] >= 1
    assert "notes.txt" in data["files"]


def test_upload_empty_file_rejected(client):
    r = client.post(
        "/upload",
        files={"file": ("empty.txt", b"   ", "text/plain")},
        headers={"x-session-id": "test-session"},
    )
    assert r.status_code == 422


# ── chat ─────────────────────────────────────────────────────────────────────

def test_chat_no_docs_returns_400(client):
    r = client.post(
        "/chat",
        json={"question": "What is in my documents?"},
        headers={"x-session-id": "empty-session-xyz"},
    )
    assert r.status_code == 400
    assert "No documents" in r.json()["detail"]


def test_chat_missing_session_header(client):
    r = client.post("/chat", json={"question": "hello"})
    assert r.status_code == 422  # FastAPI rejects missing required header


def test_guardrail_blocks_off_topic(client):
    """
    When retrieved chunks have low similarity scores the guardrail fires
    before the LLM is called, returning the refusal message in the stream.
    """
    from llama_index.core.schema import NodeWithScore, TextNode

    low_score_node = NodeWithScore(
        node=TextNode(text="Some document content", metadata={"file_name": "doc.txt"}),
        score=0.05,  # below RELEVANCE_THRESHOLD (0.3)
    )

    with patch("main._token", return_value="fake-token"), \
         patch("main.httpx.post", side_effect=_mock_embed_response):
        # Pre-load a session with a fake doc
        from main import get_session, _chroma
        sess = get_session("guardrail-test-session")
        sess["collection"]  # ensure created

    with patch("main.get_session") as mock_gs, \
         patch("main._token", return_value="fake-token"):
        fake_session = {
            "collection": MagicMock(count=MagicMock(return_value=1)),
            "index": MagicMock(),
            "files": ["doc.txt"],
        }
        fake_retriever = MagicMock()
        fake_retriever.retrieve.return_value = [low_score_node]
        fake_session["index"].as_retriever.return_value = fake_retriever
        mock_gs.return_value = fake_session

        r = client.post(
            "/chat",
            json={"question": "What is the capital of France?"},
            headers={"x-session-id": "guardrail-test-session"},
        )

    assert r.status_code == 200
    body = r.text
    assert "only answer questions about" in body.lower() or "guardrail" in body.lower() or "documents" in body.lower()
