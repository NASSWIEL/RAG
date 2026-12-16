"""Tests for api.py."""
import sys
from http import HTTPStatus
from unittest.mock import MagicMock, patch

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

# Pre-mock heavy third-party packages so the module under test can be imported
for _pkg in [
    "requests",
    "llama_index",
    "llama_index.core",
    "llama_index.core.node_parser",
    "llama_index.llms",
    "llama_index.llms.gemini",
    "llama_index.readers",
    "llama_index.readers.file",
    "llama_index.embeddings",
    "llama_index.embeddings.huggingface",
]:
    sys.modules.setdefault(_pkg, MagicMock())

# Evict any stale mock of the module under test from a previous test file
sys.modules.pop("api", None)

import api  # noqa: E402


@pytest.fixture(autouse=True)
def reset_state():
    api._state["rag"] = None
    yield
    api._state["rag"] = None


@pytest.fixture
def mock_rag():
    rag = MagicMock()
    rag.query.return_value = "mocked answer"
    return rag


@pytest.fixture
def rag_cls(mock_rag):
    with patch("api.RAGEngine", return_value=mock_rag) as mock_cls:
        yield mock_cls


@pytest.fixture
def client(rag_cls):
    with TestClient(api.app) as c:
        yield c


# ---------------------------------------------------------------------------
# lifespan
# ---------------------------------------------------------------------------

def test_lifespan_builds_engine_with_pdf_url(client, rag_cls, mock_rag):
    rag_cls.assert_called_once_with(api.PDF_URL)
    assert api._state["rag"] is mock_rag


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

def test_health_not_ready_before_startup(monkeypatch):
    monkeypatch.delenv("RENDER_GIT_COMMIT", raising=False)
    result = api.health()
    assert result == {"status": "ok", "ready": False, "commit": "unknown"}


def test_health_ready_after_startup(client, monkeypatch):
    monkeypatch.delenv("RENDER_GIT_COMMIT", raising=False)
    response = client.get("/health")
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {"status": "ok", "ready": True, "commit": "unknown"}


def test_health_reports_commit_from_env(client, monkeypatch):
    monkeypatch.setenv("RENDER_GIT_COMMIT", "abc123")
    response = client.get("/health")
    assert response.json()["commit"] == "abc123"


def test_health_ready_false_when_state_cleared(client):
    api._state["rag"] = None
    response = client.get("/health")
    assert response.json()["ready"] is False


# ---------------------------------------------------------------------------
# /query
# ---------------------------------------------------------------------------

def test_query_returns_answer(client, mock_rag):
    response = client.post("/query", json={"question": "What is RAG?"})
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {"answer": "mocked answer"}
    mock_rag.query.assert_called_once_with("What is RAG?")


def test_query_empty_question_returns_400(client, mock_rag):
    response = client.post("/query", json={"question": ""})
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert response.json() == {"detail": "question must not be empty"}
    mock_rag.query.assert_not_called()


def test_query_whitespace_question_returns_400(client, mock_rag):
    response = client.post("/query", json={"question": "   \n\t"})
    assert response.status_code == HTTPStatus.BAD_REQUEST
    mock_rag.query.assert_not_called()


def test_query_missing_question_returns_422(client, mock_rag):
    response = client.post("/query", json={})
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    mock_rag.query.assert_not_called()
