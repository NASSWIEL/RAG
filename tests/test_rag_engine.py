"""Tests for rag_engine.py."""
import os
import sys
from unittest.mock import MagicMock, patch

# Pre-mock heavy third-party packages so the module under test (and the project
# modules it imports) can be imported without network or model downloads
for _pkg in [
    "requests",
    "llama_index",
    "llama_index.core",
    "llama_index.core.node_parser",
    "llama_index.readers",
    "llama_index.readers.file",
    "llama_index.embeddings",
    "llama_index.embeddings.huggingface",
    "anthropic",
]:
    sys.modules.setdefault(_pkg, MagicMock())

# Evict any stale mock of the module under test from a previous test file
sys.modules.pop("rag_engine", None)

import pytest  # noqa: E402

import rag_engine  # noqa: E402
from rag_engine import RAGEngine  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _patch_deps(monkeypatch, pdf_path="downloaded.pdf"):
    mocks = {
        "setup_advanced_text_processing": MagicMock(),
        "initialize_llm": MagicMock(),
        "generate_text": MagicMock(return_value="the answer"),
        "create_node_parser": MagicMock(),
        "load_pdf_from_url": MagicMock(return_value=pdf_path),
        "load_documents_from_pdf": MagicMock(return_value=["doc"]),
        "VectorStoreIndex": MagicMock(),
        "StorageContext": MagicMock(),
        "load_index_from_storage": MagicMock(),
        "Settings": MagicMock(),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(rag_engine, name, mock)
    return mocks


def _mark_complete(storage_dir, url):
    index_path = _bare_engine(storage_dir, url)._get_index_path()
    os.makedirs(index_path)
    with open(os.path.join(index_path, rag_engine._COMPLETE_MARKER), "w", encoding="utf-8"):
        pass
    return index_path


def _bare_engine(storage_dir, url="https://example.com/doc.pdf"):
    engine = RAGEngine.__new__(RAGEngine)
    engine.storage_dir = str(storage_dir)
    engine.pdf_url = url
    return engine


# ---------------------------------------------------------------------------
# Cache path
# ---------------------------------------------------------------------------

def test_cached_index_is_loaded_without_download(monkeypatch, tmp_path):
    url = "https://example.com/cached.pdf"
    mocks = _patch_deps(monkeypatch)
    index_path = _mark_complete(tmp_path, url)
    loaded_index = MagicMock()

    with patch.object(RAGEngine, "_load_index", return_value=loaded_index) as mock_load, \
         patch.object(RAGEngine, "_save_index") as mock_save:
        engine = RAGEngine(url, storage_dir=str(tmp_path))

    mock_load.assert_called_once_with(index_path)
    mock_save.assert_not_called()
    mocks["load_pdf_from_url"].assert_not_called()
    mocks["VectorStoreIndex"].from_documents.assert_not_called()
    assert engine.index is loaded_index
    loaded_index.as_retriever.assert_called_once_with(similarity_top_k=3)
    assert engine.retriever is loaded_index.as_retriever.return_value


def test_load_index_uses_storage_context(monkeypatch, tmp_path):
    mocks = _patch_deps(monkeypatch)
    engine = _bare_engine(tmp_path)

    result = engine._load_index("some/path")

    mocks["StorageContext"].from_defaults.assert_called_once_with(persist_dir="some/path")
    mocks["load_index_from_storage"].assert_called_once_with(
        mocks["StorageContext"].from_defaults.return_value
    )
    assert result is mocks["load_index_from_storage"].return_value


# ---------------------------------------------------------------------------
# First-run path
# ---------------------------------------------------------------------------

def test_first_run_builds_and_saves_index(monkeypatch, tmp_path):
    url = "https://example.com/files/My%20Report.pdf"
    pdf_file = tmp_path / "downloaded.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    mocks = _patch_deps(monkeypatch, pdf_path=str(pdf_file))

    with patch.object(RAGEngine, "_save_index") as mock_save:
        engine = RAGEngine(url, storage_dir=str(tmp_path))

    mocks["load_pdf_from_url"].assert_called_once_with(url)
    mocks["load_documents_from_pdf"].assert_called_once_with(
        str(pdf_file), file_name="My Report.pdf"
    )
    mocks["VectorStoreIndex"].from_documents.assert_called_once_with(["doc"], show_progress=True)
    mock_save.assert_called_once_with(engine._get_index_path())
    assert engine.index is mocks["VectorStoreIndex"].from_documents.return_value
    assert not pdf_file.exists()


def test_first_run_uses_default_name_when_url_not_pdf(monkeypatch, tmp_path):
    pdf_file = tmp_path / "downloaded.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    mocks = _patch_deps(monkeypatch, pdf_path=str(pdf_file))

    with patch.object(RAGEngine, "_save_index"):
        RAGEngine("https://example.com/download?id=42", storage_dir=str(tmp_path))

    mocks["load_documents_from_pdf"].assert_called_once_with(
        str(pdf_file), file_name="document.pdf"
    )


def test_first_run_removes_temp_pdf_when_parsing_fails(monkeypatch, tmp_path):
    pdf_file = tmp_path / "downloaded.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    mocks = _patch_deps(monkeypatch, pdf_path=str(pdf_file))
    mocks["load_documents_from_pdf"].side_effect = ValueError("bad pdf")

    with patch.object(RAGEngine, "_save_index") as mock_save, pytest.raises(ValueError):
        RAGEngine("https://example.com/doc.pdf", storage_dir=str(tmp_path))

    assert not pdf_file.exists()
    mocks["VectorStoreIndex"].from_documents.assert_not_called()
    mock_save.assert_not_called()


def test_constructor_sets_node_parser_on_settings(monkeypatch, tmp_path):
    mocks = _patch_deps(monkeypatch)
    _mark_complete(tmp_path, "https://example.com/doc.pdf")

    with patch.object(RAGEngine, "_load_index"):
        engine = RAGEngine("https://example.com/doc.pdf", storage_dir=str(tmp_path))

    assert mocks["Settings"].node_parser is mocks["create_node_parser"].return_value
    assert engine.embed_model is mocks["setup_advanced_text_processing"].return_value
    assert engine.llm is mocks["initialize_llm"].return_value


# ---------------------------------------------------------------------------
# _get_index_path
# ---------------------------------------------------------------------------

def test_get_index_path_is_stable_for_same_url(tmp_path):
    first = _bare_engine(tmp_path, "https://example.com/a.pdf")._get_index_path()
    second = _bare_engine(tmp_path, "https://example.com/a.pdf")._get_index_path()
    assert first == second


def test_get_index_path_differs_for_different_urls(tmp_path):
    first = _bare_engine(tmp_path, "https://example.com/a.pdf")._get_index_path()
    second = _bare_engine(tmp_path, "https://example.com/b.pdf")._get_index_path()
    assert first != second


def test_get_index_path_is_under_storage_dir(tmp_path):
    path = _bare_engine(tmp_path)._get_index_path()
    assert os.path.dirname(path) == str(tmp_path)
    assert os.path.basename(path).startswith("index_")


# ---------------------------------------------------------------------------
# _save_index
# ---------------------------------------------------------------------------

def test_save_index_writes_complete_marker_and_cleans_tmp(tmp_path):
    engine = _bare_engine(tmp_path)
    engine.index = MagicMock()

    def fake_persist(persist_dir):
        with open(os.path.join(persist_dir, "docstore.json"), "w", encoding="utf-8") as fh:
            fh.write("{}")

    engine.index.storage_context.persist.side_effect = fake_persist
    index_path = engine._get_index_path()

    engine._save_index(index_path)

    assert os.path.isfile(os.path.join(index_path, rag_engine._COMPLETE_MARKER))
    assert os.path.isfile(os.path.join(index_path, "docstore.json"))
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_index_replaces_incomplete_existing_dir(tmp_path):
    engine = _bare_engine(tmp_path)
    engine.index = MagicMock()
    index_path = engine._get_index_path()
    os.makedirs(index_path)
    with open(os.path.join(index_path, "stale.json"), "w", encoding="utf-8"):
        pass

    engine._save_index(index_path)

    assert RAGEngine._is_complete(index_path)
    assert not os.path.exists(os.path.join(index_path, "stale.json"))
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_index_cleans_tmp_when_persist_fails(tmp_path):
    engine = _bare_engine(tmp_path)
    engine.index = MagicMock()
    engine.index.storage_context.persist.side_effect = OSError("disk full")
    index_path = engine._get_index_path()

    with pytest.raises(OSError):
        engine._save_index(index_path)

    assert not os.path.exists(index_path)
    assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# _replace_dir
# ---------------------------------------------------------------------------

def test_replace_dir_keeps_existing_complete_index_on_failure(monkeypatch, tmp_path):
    engine = _bare_engine(tmp_path)
    index_path = _mark_complete(tmp_path, engine.pdf_url)
    tmp_dir = tmp_path / "new.tmp"
    tmp_dir.mkdir()
    sleep_mock = MagicMock()
    monkeypatch.setattr(rag_engine.time, "sleep", sleep_mock)

    with patch.object(rag_engine.os, "replace", side_effect=OSError("locked")) as mock_replace:
        engine._replace_dir(str(tmp_dir), index_path)

    mock_replace.assert_called_once()
    sleep_mock.assert_not_called()
    assert RAGEngine._is_complete(index_path)


def test_replace_dir_raises_after_retries_without_complete_index(monkeypatch, tmp_path):
    engine = _bare_engine(tmp_path)
    index_path = engine._get_index_path()
    tmp_dir = tmp_path / "new.tmp"
    tmp_dir.mkdir()
    sleep_mock = MagicMock()
    monkeypatch.setattr(rag_engine.time, "sleep", sleep_mock)

    with patch.object(rag_engine.os, "replace", side_effect=OSError("locked")) as mock_replace, \
         pytest.raises(OSError):
        engine._replace_dir(str(tmp_dir), index_path)

    assert mock_replace.call_count == rag_engine._REPLACE_ATTEMPTS
    assert sleep_mock.call_count == rag_engine._REPLACE_ATTEMPTS - 1


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------

def _node(text):
    node = MagicMock()
    node.get_content.return_value = text
    return node


def test_query_sends_retrieved_excerpts_to_claude(monkeypatch, tmp_path):
    mocks = _patch_deps(monkeypatch)
    engine = _bare_engine(tmp_path)
    engine.retriever = MagicMock()
    engine.retriever.retrieve.return_value = [_node("first chunk"), _node("second chunk")]

    result = engine.query("what is it?")

    assert result == "the answer"
    engine.retriever.retrieve.assert_called_once_with("what is it?")
    prompt = mocks["generate_text"].call_args.args[0]
    assert '<excerpt index="1">\nfirst chunk\n</excerpt>' in prompt
    assert '<excerpt index="2">\nsecond chunk\n</excerpt>' in prompt
    assert prompt.endswith("Question: what is it?")
    assert mocks["generate_text"].call_args.kwargs == {
        "system": rag_engine._ANSWER_SYSTEM_PROMPT
    }
