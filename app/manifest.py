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
# `document_type` is optional today (every current document is a web
# page) and becomes required in practice once PDFs land; it defaults
# to "web_page" so the current corpus manifests without a data edit.
REQUIRED_SOURCE_FIELDS = ("slug", "title", "source_url")
DEFAULT_DOCUMENT_TYPE = "web_page"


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

        meta_path = raw_dir / f"{slug}.json"
        meta = (json.loads(meta_path.read_text(encoding="utf-8"))
                if meta_path.is_file() else {})
        documents.append({
            "slug": slug,
            "title": source["title"],
            "source_url": source["source_url"],
            "document_type": source.get("document_type",
                                        DEFAULT_DOCUMENT_TYPE),
            "text_path": f"data/raw/{slug}.txt",
            "chars": len(text),
            "sha256": digest,
            "fetched_at": meta.get("fetched_at", source.get("fetched_at")),
            "fetch_method": meta.get("fetch_method"),
            "http_status": meta.get("http_status"),
        })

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


def load_manifest(path: Path = MANIFEST_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(manifest: dict, path: Path = MANIFEST_FILE) -> Path:
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return path
