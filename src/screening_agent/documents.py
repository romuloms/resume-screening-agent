"""Turn uploaded files into plain text for the screening graph.

Uploads are untrusted input, so every check here is based on the bytes themselves,
never on the file name or the Content-Type header, which the client controls.
"""

import io
import re

from pypdf import PdfReader

MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 10  # a resume is 1-3 pages; this bounds parsing time on hostile files
MAX_TEXT_BYTES = 100 * 1024


class DocumentError(ValueError):
    """The file cannot be used. `status_code` tells the API which HTTP error to return."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def _clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n")
    # PDF line wraps split compound words ("early-\nstage"): join them back.
    text = re.sub(r"-\n(?=[a-z])", "-", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_text_from_pdf(data: bytes) -> str:
    if len(data) > MAX_PDF_BYTES:
        raise DocumentError("The PDF is larger than 5 MB.", status_code=413)
    if not data.startswith(b"%PDF-"):
        raise DocumentError("The resume must be a PDF file.", status_code=415)

    try:
        reader = PdfReader(io.BytesIO(data))
        # Many PDFs are "encrypted" with an empty password just to restrict editing.
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("The PDF is password protected.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise DocumentError(f"The PDF has more than {MAX_PDF_PAGES} pages.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except DocumentError:
        raise
    except Exception as exc:  # pypdf raises many types for broken files
        raise DocumentError("The PDF could not be read.") from exc

    text = _clean("\n\n".join(pages))
    if not text:
        # Scanned resumes are images: extracting their text would need OCR.
        raise DocumentError("The PDF has no extractable text (is it a scanned image?).")
    return text


def decode_text_file(data: bytes) -> str:
    if len(data) > MAX_TEXT_BYTES:
        raise DocumentError("The text file is larger than 100 KB.", status_code=413)
    if b"\x00" in data or data.startswith(b"%PDF-"):
        raise DocumentError("The job description must be a plain text file.", status_code=415)
    # UTF-8 first (utf-8-sig drops the BOM Windows editors add); Windows-1252 is the
    # usual alternative for text saved by older editors in Portuguese or English.
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return _clean(data.decode(encoding))
        except UnicodeDecodeError:
            continue
    raise DocumentError("The text file must be UTF-8 encoded.", status_code=415)
