"""Ingestion: fetch official sources, extract text, save raw + metadata.

One document per source. Web pages are saved as:
- data/raw/<slug>.html  (exact bytes fetched, when fetched by HTTP)
- data/raw/<slug>.txt    (extracted plain text used downstream)
- data/raw/<slug>.json   (source_url, fetched_at, http_status, fetch_method)

PDF sources (``document_type: "pdf"`` in data/sources.json) are saved
as ``<slug>.pdf`` (exact bytes), ``<slug>.txt`` (per-page extracted
text joined by a blank line) and ``<slug>.json`` carrying the page
count, per-page char counts, the SHA-256 of the PDF bytes and the
parser name and version. The parser is pypdf, chosen from the
measurement in benchmarks/results/pdf_parser_measurement.md (inline
bullets, loud failure on corrupt or truncated input, BSD licence):
PyMuPDF silently returned partial text for a truncated file there,
which is exactly the corpus-integrity failure this module must not
allow. PDF extraction therefore happens fully in memory first and
files are written only on success, so a failed re-fetch can never
leave a stale text file paired with fresh metadata, or the reverse.

Chevening returned HTTP 403 to direct requests, so its text was
fetched with a text fetcher and saved as <slug>.txt with
fetch_method "browser-text-fetch" and no .html. That is recorded
in data/sources.json, not hidden.
"""
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from .config import RAW_DIR, SOURCES_FILE, USER_AGENT

SOURCES = json.loads(SOURCES_FILE.read_text()) if SOURCES_FILE.exists() else []

PDF_PARSER = "pypdf"
# A born-digital official guideline yields thousands of chars. Below
# this floor the extraction is blank or scanned/image-only, and
# indexing near-nothing would look like a real document in the
# manifest. Fail loudly instead; OCR is out of scope until a real
# scanned source is needed.
MIN_PDF_TEXT_CHARS = 100


class PdfIngestionError(ValueError):
    """The PDF cannot enter the corpus as-is. The message says why."""


def extract_text(html: str) -> str:
    """Extract readable text from HTML, dropping nav/script/style."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = main.get_text(separator="\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def _normalise_pdf_page(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return text.strip()


def extract_pdf_pages(payload: bytes) -> list[str]:
    """Extract per-page text from PDF bytes with pypdf.

    Raises PdfIngestionError, never returns partial text, when the
    payload is not a PDF, is truncated (no %%EOF marker near the
    end), is encrypted with a non-empty password, has no pages, or
    extracts to near-empty text (blank or scanned/image-only).
    Page order and per-page boundaries are preserved so page
    attribution can be reconstructed from chars_per_page later.
    """
    if not payload.startswith(b"%PDF-"):
        raise PdfIngestionError("payload does not start with %PDF- header")
    if b"%%EOF" not in payload[-2048:]:
        raise PdfIngestionError("payload has no %%EOF marker (truncated?)")
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(payload))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfIngestionError("PDF is encrypted (non-empty password)")
        pages = [
            _normalise_pdf_page(page.extract_text() or "")
            for page in reader.pages
        ]
    except PdfIngestionError:
        raise
    except Exception as exc:
        raise PdfIngestionError(
            f"pypdf extraction failed: {type(exc).__name__}: {exc}") from exc
    if not pages:
        raise PdfIngestionError("PDF has no pages")
    total_chars = sum(len(page) for page in pages)
    if total_chars < MIN_PDF_TEXT_CHARS:
        raise PdfIngestionError(
            f"extracted text is near-empty ({total_chars} chars over "
            f"{len(pages)} pages, floor {MIN_PDF_TEXT_CHARS}); "
            "blank or scanned/image-only PDF?")
    return pages


def ingest_pdf_bytes(source: dict, payload: bytes,
                     raw_dir: Path = RAW_DIR,
                     fetched_at: str | None = None,
                     http_status: int | None = 200) -> dict:
    """Ingest already-fetched PDF bytes. Returns the metadata record.

    Extraction and validation finish before any file is written, so
    a PdfIngestionError leaves raw_dir exactly as it was.
    """
    slug = source["slug"]
    pages = extract_pdf_pages(payload)
    text = "\n\n".join(pages)
    record = {
        **source,
        "document_type": "pdf",
        "fetched_at": fetched_at or datetime.now(timezone.utc).isoformat(),
        "http_status": http_status,
        "fetch_method": "http",
        "chars": len(text),
        "page_count": len(pages),
        "empty_pages": sum(1 for page in pages if not page),
        "chars_per_page": [len(page) for page in pages],
        "pdf_bytes": len(payload),
        "pdf_sha256": hashlib.sha256(payload).hexdigest(),
        "parser": PDF_PARSER,
        "parser_version": metadata.version(PDF_PARSER),
    }
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"{slug}.pdf").write_bytes(payload)
    (raw_dir / f"{slug}.txt").write_text(text, encoding="utf-8")
    (raw_dir / f"{slug}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8")
    return record


def fetch_one(source: dict, raw_dir: Path = RAW_DIR) -> dict:
    """Fetch one source. Returns its metadata record."""
    slug = source["slug"]
    url = source["source_url"]
    document_type = source.get("document_type", "web_page")
    fetched_at = datetime.now(timezone.utc).isoformat()
    if document_type not in ("web_page", "pdf"):
        return {**source, "fetched_at": fetched_at, "http_status": None,
                "fetch_method": "http",
                "error": f"unknown document_type {document_type!r}",
                "chars": 0}
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        status = resp.status_code
        if status != 200:
            return {**source, "fetched_at": fetched_at, "http_status": status,
                    "fetch_method": "http", "error": f"HTTP {status}", "chars": 0}
        if document_type == "pdf":
            # Writes nothing and raises on any integrity problem, so
            # a bad download never overwrites a good earlier ingest.
            return ingest_pdf_bytes(source, resp.content, raw_dir=raw_dir,
                                    fetched_at=fetched_at, http_status=status)
        (raw_dir / f"{slug}.html").write_bytes(resp.content)
        text = extract_text(resp.text)
        (raw_dir / f"{slug}.txt").write_text(text, encoding="utf-8")
        record = {**source, "fetched_at": fetched_at, "http_status": status,
                  "fetch_method": "http", "chars": len(text)}
    except PdfIngestionError as exc:
        return {**source, "fetched_at": fetched_at, "http_status": None,
                "fetch_method": "http", "error": str(exc), "chars": 0}
    except Exception as exc:  # network failure: record it, do not crash the run
        record = {**source, "fetched_at": fetched_at, "http_status": None,
                  "fetch_method": "http", "error": str(exc), "chars": 0}
        if document_type == "pdf":
            # Same no-touch rule as a failed extraction: the error is
            # reported to the caller, existing files stay consistent.
            return record
    (raw_dir / f"{slug}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def load_sources() -> list[dict]:
    return json.loads(SOURCES_FILE.read_text())


def load_documents(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Load all extracted texts that exist on disk, with their metadata."""
    docs = []
    for source in load_sources():
        slug = source["slug"]
        txt_path = raw_dir / f"{slug}.txt"
        meta_path = raw_dir / f"{slug}.json"
        if not txt_path.exists():
            continue
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else source
        docs.append({
            "doc": slug,
            "title": source["title"],
            "source_url": source["source_url"],
            "document_type": source.get("document_type", "web_page"),
            "page_count": meta.get("page_count"),
            "text": txt_path.read_text(encoding="utf-8"),
            "fetched_at": meta.get("fetched_at"),
            "fetch_method": meta.get("fetch_method"),
        })
    return docs
