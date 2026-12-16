"""Tests for pdf_loader.py."""
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Pre-mock heavy third-party packages so the module under test can be imported
for _pkg in [
    "requests",
    "llama_index",
    "llama_index.readers",
    "llama_index.readers.file",
]:
    sys.modules.setdefault(_pkg, MagicMock())

# Evict any stale mock of the module under test from a previous test file
sys.modules.pop("pdf_loader", None)

import pytest  # noqa: E402

from pdf_loader import load_documents_from_pdf, load_pdf_from_url  # noqa: E402

URL = "https://example.com/doc.pdf"


class FakeHTTPError(Exception):
    """Stand-in for requests.HTTPError, the real package is not installed in CI."""


def _make_response(content, content_type="application/pdf"):
    response = MagicMock()
    response.content = content
    response.headers = {"Content-Type": content_type}
    response.raise_for_status.return_value = None
    return response


def test_load_pdf_from_url_writes_temp_pdf():
    content = b"%PDF-1.4\nfake pdf body"
    mock_requests = MagicMock()
    mock_requests.get.return_value = _make_response(content)

    with patch("pdf_loader.requests", mock_requests):
        path = load_pdf_from_url(URL)

    try:
        assert path.endswith(".pdf")
        assert Path(path).read_bytes() == content
    finally:
        os.remove(path)
    assert not os.path.exists(path)


def test_load_pdf_from_url_calls_requests_with_timeout():
    mock_requests = MagicMock()
    mock_requests.get.return_value = _make_response(b"%PDF-1.7")

    with patch("pdf_loader.requests", mock_requests):
        path = load_pdf_from_url(URL)
    os.remove(path)

    mock_requests.get.assert_called_once_with(URL, timeout=30)


def test_load_pdf_from_url_accepts_preamble_before_header():
    content = b"\xef\xbb\xbf" + b" " * 500 + b"%PDF-1.5\nbody"
    mock_requests = MagicMock()
    mock_requests.get.return_value = _make_response(content)

    with patch("pdf_loader.requests", mock_requests):
        path = load_pdf_from_url(URL)

    try:
        assert Path(path).read_bytes() == content
    finally:
        os.remove(path)


def test_load_pdf_from_url_rejects_header_after_first_1024_bytes():
    content = b" " * 1024 + b"%PDF-1.5"
    mock_requests = MagicMock()
    mock_requests.get.return_value = _make_response(content)

    with patch("pdf_loader.requests", mock_requests), \
         pytest.raises(ValueError, match="did not return a PDF"):
        load_pdf_from_url(URL)


def test_load_pdf_from_url_html_body_raises_value_error():
    mock_requests = MagicMock()
    mock_requests.get.return_value = _make_response(
        b"<html><body>Login</body></html>", content_type="text/html; charset=utf-8"
    )

    with patch("pdf_loader.requests", mock_requests), \
         patch("pdf_loader.tempfile.NamedTemporaryFile") as mock_tmp, \
         pytest.raises(ValueError, match="text/html; charset=utf-8"):
        load_pdf_from_url(URL)

    mock_tmp.assert_not_called()


def test_load_pdf_from_url_missing_content_type_reports_unknown():
    response = _make_response(b"not a pdf")
    response.headers = {}
    mock_requests = MagicMock()
    mock_requests.get.return_value = response

    with patch("pdf_loader.requests", mock_requests), \
         pytest.raises(ValueError, match="Content-Type: unknown"):
        load_pdf_from_url(URL)


def test_load_pdf_from_url_propagates_http_error():
    response = _make_response(b"%PDF-1.4")
    response.raise_for_status.side_effect = FakeHTTPError("404 Not Found")
    mock_requests = MagicMock()
    mock_requests.get.return_value = response

    with patch("pdf_loader.requests", mock_requests), \
         patch("pdf_loader.tempfile.NamedTemporaryFile") as mock_tmp, \
         pytest.raises(FakeHTTPError, match="404"):
        load_pdf_from_url(URL)

    mock_tmp.assert_not_called()


def test_load_documents_from_pdf_with_file_name(tmp_path):
    pdf_path = str(tmp_path / "local.pdf")
    mock_reader_cls = MagicMock()
    docs = [MagicMock(), MagicMock()]
    mock_reader_cls.return_value.load_data.return_value = docs

    with patch("pdf_loader.PDFReader", mock_reader_cls):
        result = load_documents_from_pdf(pdf_path, file_name="report.pdf")

    assert result is docs
    mock_reader_cls.return_value.load_data.assert_called_once_with(
        file=Path(pdf_path), extra_info={"file_name": "report.pdf"}
    )


def test_load_documents_from_pdf_without_file_name(tmp_path):
    pdf_path = str(tmp_path / "local.pdf")
    mock_reader_cls = MagicMock()

    with patch("pdf_loader.PDFReader", mock_reader_cls):
        load_documents_from_pdf(pdf_path)

    call = mock_reader_cls.return_value.load_data.call_args
    assert call.kwargs["extra_info"] is None
    assert isinstance(call.kwargs["file"], Path)
    assert call.kwargs["file"] == Path(pdf_path)
