"""Tests for main.py."""
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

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
sys.modules.pop("main", None)

import main  # noqa: E402

PDF_URL = "https://arxiv.org/pdf/2005.11401.pdf"


def _feed_input(monkeypatch, answers):
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(it))


def test_main_builds_rag_engine_with_pdf_url(monkeypatch):
    _feed_input(monkeypatch, ["q"])

    with patch("main.RAGEngine") as mock_engine_cls:
        main.main()

    mock_engine_cls.assert_called_once_with(PDF_URL)


def test_main_exits_on_lowercase_q_without_query(monkeypatch):
    _feed_input(monkeypatch, ["q"])

    with patch("main.RAGEngine") as mock_engine_cls:
        main.main()

    mock_engine_cls.return_value.query.assert_not_called()


def test_main_exits_on_uppercase_q_without_query(monkeypatch):
    _feed_input(monkeypatch, ["Q"])

    with patch("main.RAGEngine") as mock_engine_cls:
        main.main()

    mock_engine_cls.return_value.query.assert_not_called()


def test_main_queries_engine_and_prints_answer(monkeypatch, capsys):
    _feed_input(monkeypatch, ["What is RAG?", "q"])

    with patch("main.RAGEngine") as mock_engine_cls:
        mock_engine_cls.return_value.query.return_value = "Retrieval-Augmented Generation"
        main.main()

    mock_engine_cls.return_value.query.assert_called_once_with("What is RAG?")
    assert "Answer: Retrieval-Augmented Generation" in capsys.readouterr().out


# requests is a MagicMock here, so main.requests is replaced by a real exception class.
class _FakeRequestError(Exception):
    def __init__(self, response=None):
        super().__init__("download failed")
        self.response = response


_FAKE_REQUESTS = SimpleNamespace(RequestException=_FakeRequestError)


def test_main_reports_http_status_and_exits_on_download_error(monkeypatch, capsys):
    _feed_input(monkeypatch, ["q"])
    # A real 4xx Response is falsy; the status must still be reported.
    response = MagicMock(status_code=404)
    response.configure_mock(**{"__bool__.return_value": False})

    with patch("main.requests", _FAKE_REQUESTS), \
         patch("main.RAGEngine", side_effect=_FakeRequestError(response)), \
         pytest.raises(SystemExit) as exc_info:
        main.main()

    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert PDF_URL in err
    assert "HTTP 404" in err
    assert "Traceback" not in err


def test_main_reports_error_type_when_no_response(monkeypatch, capsys):
    _feed_input(monkeypatch, ["q"])

    with patch("main.requests", _FAKE_REQUESTS), \
         patch("main.RAGEngine", side_effect=_FakeRequestError()), \
         pytest.raises(SystemExit):
        main.main()

    assert f"Could not download PDF from {PDF_URL} (_FakeRequestError)." in capsys.readouterr().err
