"""Tests for text_processor.py."""
import sys
from unittest.mock import MagicMock, patch

# Pre-mock heavy third-party packages so the module under test can be imported
for _pkg in [
    "llama_index",
    "llama_index.core",
    "llama_index.core.node_parser",
    "llama_index.embeddings",
    "llama_index.embeddings.huggingface",
]:
    sys.modules.setdefault(_pkg, MagicMock())

# Evict any stale mock of the module under test from a previous test file
sys.modules.pop("text_processor", None)

from text_processor import create_node_parser, setup_advanced_text_processing  # noqa: E402

EXPECTED_CHUNK_SIZE = 512
EXPECTED_CHUNK_OVERLAP = 50


def test_setup_advanced_text_processing_builds_embedding_model():
    mock_embed_cls = MagicMock()
    mock_embed = MagicMock()
    mock_embed_cls.return_value = mock_embed

    with patch("text_processor.HuggingFaceEmbedding", mock_embed_cls), \
         patch("text_processor.Settings", MagicMock()):
        result = setup_advanced_text_processing()

    assert result is mock_embed
    mock_embed_cls.assert_called_once_with(model_name="BAAI/bge-small-en-v1.5")


def test_setup_advanced_text_processing_configures_settings():
    mock_embed_cls = MagicMock()
    mock_embed = MagicMock()
    mock_embed_cls.return_value = mock_embed
    mock_settings = MagicMock()

    with patch("text_processor.HuggingFaceEmbedding", mock_embed_cls), \
         patch("text_processor.Settings", mock_settings):
        setup_advanced_text_processing()

    assert mock_settings.embed_model is mock_embed
    assert mock_settings.chunk_size == EXPECTED_CHUNK_SIZE
    assert mock_settings.chunk_overlap == EXPECTED_CHUNK_OVERLAP


def test_create_node_parser_returns_sentence_splitter():
    mock_splitter_cls = MagicMock()
    mock_parser = MagicMock()
    mock_splitter_cls.return_value = mock_parser

    with patch("text_processor.SentenceSplitter", mock_splitter_cls):
        result = create_node_parser()

    assert result is mock_parser
    mock_splitter_cls.assert_called_once_with(
        chunk_size=EXPECTED_CHUNK_SIZE,
        chunk_overlap=EXPECTED_CHUNK_OVERLAP,
    )
