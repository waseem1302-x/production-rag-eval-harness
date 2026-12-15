"""Corpus manifest: the versioned contract for every benchmark run.

The corpus is about to grow from 19 web pages to 100+ documents,
including PDFs. Before any new document lands, the corpus needs one
deterministic record of exactly what it contains, so that:

- a benchmark result can name the corpus version it was measured on;
- a changed, duplicated or missing document is detected, not absorbed
  silently into the next index build;
- incremental ingestion later can diff "what changed" by hash instead
  of re-embedding everything.

The manifest is derived, never hand-edited: `scripts.build_manifest`
rebuilds it from `data/sources.json` plus the extracted text and
metadata already saved under `data/raw/`. The corpus version is a
hash of the sorted per-document content hashes, so the same corpus
always produces the same version, on any machine, in any order.
"""
import hashlib
import json
from pathlib import Path

from .config import RAW_DIR, SOURCES_FILE

SCHEMA_VERSION = 1
MANIFEST_FILE = SOURCES_FILE.parent / "corpus_manifest.json"

# Fields every source record must carry before it may enter the corpus.
# `document_type` defaults to "web_page" so the current corpus
# manifests without a data edit; PDF sources declare "pdf" and then
# must also carry the ingestion metadata checked in _pdf_fields.
REQUIRED_SOURCE_FIELDS = ("slug", "title", "source_url")
DEFAULT_DOCUMENT_TYPE = "web_page"
SUPPORTED_DOCUMENT_TYPES = ("web_page", "pdf")


class ManifestError(ValueError):
    """The corpus cannot be manifested as-is. The message says why."""


def content_sha256(text: str) -> str:
    """Hash of the extracted text exactly as stored on disk."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def corpus_version(documents: list[dict]) -> str:
    """Deterministic version for a set of manifest documents.

    Order-independent: documents are sorted by slug before hashing, so
    reordering `data/sources.json` does not fake a new corpus version.
    Any content change in any document changes the version.
    """
    lines = [
        f"{doc['slug']}:{doc['sha256']}"
        for doc in sorted(documents, key=lambda d: d["slug"])
    ]
    payload = f"schema={SCHEMA_VERSION}\n" + "\n".join(lines)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_manifest(sources: list[dict], raw_dir: Path = RAW_DIR) -> dict:
    """Build the manifest dict from source records + raw files.

    Raises ManifestError, listing every problem found, when a source
    is missing a required field, a slug is duplicated, the extracted
    text file is missing or empty, or two documents carry identical
    extracted text (a duplicate document would double-count in
    retrieval and quietly inflate recall).
    """
    problems: list[str] = []
    documents: list[dict] = []
    seen_slugs: dict[str, int] = {}
    seen_hashes: dict[str, str] = {}

    for position, source in enumerate(sources):
        slug = source.get("slug")
        missing = [f for f in REQUIRED_SOURCE_FIELDS if not source.get(f)]
        if missing:
            problems.append(
                f"source #{position} ({slug!r}) missing fields: "
                + ", ".join(missing))
            continue
        if slug in seen_slugs:
            problems.append(
                f"duplicate slug {slug!r} at sources "
                f"#{seen_slugs[slug]} and #{position}")
            continue
        seen_slugs[slug] = position

        text_path = raw_dir / f"{slug}.txt"
        if not text_path.is_file():
            problems.append(f"{slug}: extracted text missing ({text_path})")
            continue
        text = text_path.read_text(encoding="utf-8")
        if not text.strip():
            problems.append(f"{slug}: extracted text is empty")
            continue

        digest = content_sha256(text)
        if digest in seen_hashes:
            problems.append(
                f"{slug}: identical extracted text to "
                f"{seen_hashes[digest]!r} (duplicate document)")
            continue
        seen_hashes[digest] = slug

        document_type = source.get("document_type",
                                   DEFAULT_DOCUMENT_TYPE)
        if document_type not in SUPPORTED_DOCUMENT_TYPES:
            problems.append(
                f"{slug}: unknown document_type {document_type!r}")
            continue

        meta_path = raw_dir / f"{slug}.json"
        meta = (json.loads(meta_path.read_text(encoding="utf-8"))
                if meta_path.is_file() else {})
        document = {
            "slug": slug,
            "title": source["title"],
            "source_url": source["source_url"],
            "document_type": document_type,
            "text_path": f"data/raw/{slug}.txt",
            "chars": len(text),
            "sha256": digest,
            "fetched_at": meta.get("fetched_at", source.get("fetched_at")),
            "fetch_method": meta.get("fetch_method"),
            "http_status": meta.get("http_status"),
        }
        if document_type == "pdf":
            pdf_fields, pdf_problems = _pdf_fields(
                slug, meta, text, raw_dir)
            if pdf_problems:
                problems.extend(pdf_problems)
                continue
            document.update(pdf_fields)
        documents.append(document)

    if problems:
        raise ManifestError(
            "corpus manifest cannot be built:\n- " + "\n- ".join(problems))
    if not documents:
        raise ManifestError("corpus manifest cannot be built: no documents")

    documents.sort(key=lambda d: d["slug"])
    return {
        "schema_version": SCHEMA_VERSION,
        "corpus_version": corpus_version(documents),
        "document_count": len(documents),
        "total_chars": sum(d["chars"] for d in documents),
        "documents": documents,
    }


def _pdf_fields(slug: str, meta: dict, text: str,
                raw_dir: Path) -> tuple[dict, list[str]]:
    """Validate PDF ingestion metadata against the files on disk.

    A PDF document may enter the manifest only when its metadata
    proves what was extracted from exactly which bytes: page count
    and per-page chars that reconstruct the stored text length, the
    parser that produced it, and a PDF file on disk whose SHA-256
    matches the recorded hash. Anything less would let a stale or
    partial extraction pose as a complete official document.
    """
    problems: list[str] = []
    page_count = meta.get("page_count")
    chars_per_page = meta.get("chars_per_page")
    if type(page_count) is not int or page_count < 1:
        problems.append(f"{slug}: pdf page_count missing or invalid")
        page_count = None
    if (not isinstance(chars_per_page, list)
            or not all(type(c) is int and c >= 0
                       for c in chars_per_page)):
        problems.append(f"{slug}: pdf chars_per_page missing or invalid")
        chars_per_page = None
    if page_count is not None and chars_per_page is not None:
        if len(chars_per_page) != page_count:
            problems.append(
                f"{slug}: chars_per_page has {len(chars_per_page)} "
                f"entries for {page_count} pages")
        elif sum(chars_per_page) + 2 * (page_count - 1) != len(text):
            problems.append(
                f"{slug}: chars_per_page does not reconstruct the "
                "stored text length")
        if meta.get("empty_pages") != sum(
                1 for c in chars_per_page if c == 0):
            problems.append(f"{slug}: empty_pages disagrees with "
                            "chars_per_page")
    if meta.get("parser") != "pypdf" or not meta.get("parser_version"):
        problems.append(f"{slug}: pdf parser/parser_version missing")
    pdf_path = raw_dir / f"{slug}.pdf"
    pdf_sha256 = meta.get("pdf_sha256")
    if not pdf_path.is_file():
        problems.append(f"{slug}: pdf file missing ({pdf_path})")
    elif hashlib.sha256(pdf_path.read_bytes()).hexdigest() != pdf_sha256:
        problems.append(f"{slug}: pdf_sha256 does not match {pdf_path}")
    if problems:
        return {}, problems
    return {
        "page_count": page_count,
        "empty_pages": meta["empty_pages"],
        "chars_per_page": chars_per_page,
        "pdf_path": f"data/raw/{slug}.pdf",
        "pdf_bytes": pdf_path.stat().st_size,
        "pdf_sha256": pdf_sha256,
        "parser": meta["parser"],
        "parser_version": meta["parser_version"],
    }, []


def load_manifest(path: Path = MANIFEST_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(manifest: dict, path: Path = MANIFEST_FILE) -> Path:
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return path
