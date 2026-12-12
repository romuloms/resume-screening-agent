import io
from pathlib import Path

import pytest
from pypdf import PdfWriter

from screening_agent.documents import (
    MAX_PDF_BYTES,
    MAX_PDF_PAGES,
    MAX_TEXT_BYTES,
    DocumentError,
    decode_text_file,
    extract_text_from_pdf,
)

EXAMPLE_PDF = Path(__file__).parent.parent / "examples" / "resume.pdf"


def _pdf(pages: int = 1, password: str | None = None) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=595, height=842)
    if password:
        writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _status(exc_info) -> int:
    return exc_info.value.status_code


def test_extracts_text_from_pdf():
    text = extract_text_from_pdf(EXAMPLE_PDF.read_bytes())
    assert "LangGraph agent" in text
    assert "2022-02 to 2025-11" in text


def test_rejects_bytes_that_are_not_a_pdf():
    with pytest.raises(DocumentError) as exc:
        extract_text_from_pdf(b"PK\x03\x04 this is a zip, not a pdf")
    assert _status(exc) == 415


def test_rejects_oversized_pdf():
    with pytest.raises(DocumentError) as exc:
        extract_text_from_pdf(b"%PDF-" + b"0" * MAX_PDF_BYTES)
    assert _status(exc) == 413


def test_rejects_pdf_without_text_layer():
    with pytest.raises(DocumentError, match="scanned"):
        extract_text_from_pdf(_pdf())


def test_rejects_password_protected_pdf():
    with pytest.raises(DocumentError, match="password"):
        extract_text_from_pdf(_pdf(password="secret"))


def test_rejects_pdf_with_too_many_pages():
    with pytest.raises(DocumentError, match="pages"):
        extract_text_from_pdf(_pdf(pages=MAX_PDF_PAGES + 1))


def test_rejects_corrupted_pdf():
    with pytest.raises(DocumentError, match="could not be read"):
        extract_text_from_pdf(b"%PDF-1.7 truncated garbage")


def test_decodes_utf8_with_bom():
    assert decode_text_file("﻿Vaga de Engenharia".encode()) == "Vaga de Engenharia"


def test_decodes_windows_1252():
    assert decode_text_file("Descrição da vaga".encode("cp1252")) == "Descrição da vaga"


def test_joins_words_split_by_line_wrap():
    assert decode_text_file(b"an early-\nstage startup") == "an early-stage startup"


@pytest.mark.parametrize("data", [b"%PDF-1.7 ...", b"binary\x00data"])
def test_rejects_binary_as_text(data):
    with pytest.raises(DocumentError) as exc:
        decode_text_file(data)
    assert _status(exc) == 415


def test_rejects_oversized_text_file():
    with pytest.raises(DocumentError) as exc:
        decode_text_file(b"a" * (MAX_TEXT_BYTES + 1))
    assert _status(exc) == 413
