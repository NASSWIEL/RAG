"""Tests for pdf_loader.py."""
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

for _pkg in [
    "requests",
    "llama_index",
    "llama_index.readers",
    "llama_index.readers.file",
]:
    sys.modules.setdefault(_pkg, MagicMock())

sys.modules.pop("pdf_loader", None)

import pdf_loader  # noqa: E402


def _response(content, content_type="application/pdf"):
    response = MagicMock()
    response.content = content
    response.headers = {"Content-Type": content_type}
    return response


def test_load_pdf_from_url_writes_temp_file(monkeypatch):
    get = MagicMock(return_value=_response(b"%PDF-1.7 body"))
    monkeypatch.setattr(pdf_loader.requests, "get", get, raising=False)

    path = pdf_loader.load_pdf_from_url("http://example.com/a.pdf")
    try:
        assert path.endswith(".pdf")
        assert Path(path).read_bytes() == b"%PDF-1.7 body"
        get.assert_called_once_with("http://example.com/a.pdf", timeout=30)
        get.return_value.raise_for_status.assert_called_once()
    finally:
        os.remove(path)


def test_load_pdf_from_url_rejects_non_pdf(monkeypatch):
    get = MagicMock(return_value=_response(b"<html></html>", "text/html"))
    monkeypatch.setattr(pdf_loader.requests, "get", get, raising=False)

    with pytest.raises(ValueError, match="text/html"):
        pdf_loader.load_pdf_from_url("http://example.com/page")


def test_load_documents_passes_file_name_in_extra_info(monkeypatch):
    reader_cls = MagicMock()
    monkeypatch.setattr(pdf_loader, "PDFReader", reader_cls)

    docs = pdf_loader.load_documents_from_pdf("/tmp/x.pdf", file_name="x")  # noqa: S108

    reader_cls.return_value.load_data.assert_called_once_with(
        file=Path("/tmp/x.pdf"),  # noqa: S108
        extra_info={"file_name": "x"},
    )
    assert docs is reader_cls.return_value.load_data.return_value


def test_load_documents_without_file_name_has_no_extra_info(monkeypatch):
    reader_cls = MagicMock()
    monkeypatch.setattr(pdf_loader, "PDFReader", reader_cls)

    pdf_loader.load_documents_from_pdf("/tmp/x.pdf")  # noqa: S108

    assert reader_cls.return_value.load_data.call_args.kwargs["extra_info"] is None
