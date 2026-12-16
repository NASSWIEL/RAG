"""Tests for text_processor.py."""
import sys
from unittest.mock import MagicMock

for _pkg in [
    "llama_index",
    "llama_index.core",
    "llama_index.core.node_parser",
    "llama_index.embeddings",
    "llama_index.embeddings.huggingface",
]:
    sys.modules.setdefault(_pkg, MagicMock())

sys.modules.pop("text_processor", None)

import text_processor  # noqa: E402

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50


def test_setup_configures_embedding_and_settings(monkeypatch):
    embed_cls = MagicMock()
    settings = MagicMock()
    monkeypatch.setattr(text_processor, "HuggingFaceEmbedding", embed_cls)
    monkeypatch.setattr(text_processor, "Settings", settings)

    result = text_processor.setup_advanced_text_processing()

    embed_cls.assert_called_once_with(model_name="BAAI/bge-small-en-v1.5")
    assert result is embed_cls.return_value
    assert settings.embed_model is embed_cls.return_value
    assert settings.chunk_size == CHUNK_SIZE
    assert settings.chunk_overlap == CHUNK_OVERLAP


def test_create_node_parser_uses_default_chunking(monkeypatch):
    splitter_cls = MagicMock()
    monkeypatch.setattr(text_processor, "SentenceSplitter", splitter_cls)

    parser = text_processor.create_node_parser()

    splitter_cls.assert_called_once_with(chunk_size=512, chunk_overlap=50)
    assert parser is splitter_cls.return_value
