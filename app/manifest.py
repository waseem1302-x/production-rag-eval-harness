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

Duplicate and version handling (micro 4): an exact hash only catches
a byte-identical copy. Corpus growth produces softer duplicates, so
the builder also refuses a second slug for the same source URL, text
that is identical once case, whitespace and punctuation are removed,
and near-duplicate text measured by word-shingle similarity (last
year's guideline beside this year's, a short page contained in a
long one). Thresholds sit in the measured gap between the most
similar legitimate pair in the 19-document corpus (Jaccard 0.2394,
containment 0.6045) and a one-word-changed copy (Jaccard 0.9988);
see benchmarks/results/duplicate_version.md. When content does
change, `diff_manifests` names exactly what was added, removed,
changed, renamed or left unchanged, so a new corpus version is
never a silent one.
"""
import hashlib
import itertools
import json
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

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

# Near-duplicate detection: 5-word shingles, compared pairwise.
# Jaccard catches two versions of one document; containment catches a
# short document wholly inside a long one, where Jaccard stays low.
# Below the shingle floor similarity is noise, so tiny documents rely
# on the normalised hash alone.
SHINGLE_SIZE = 5
MIN_SHINGLES = 20
NEAR_DUPLICATE_JACCARD = 0.85
NEAR_DUPLICATE_CONTAINMENT = 0.90

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class ManifestError(ValueError):
    """The corpus cannot be manifested as-is. The message says why."""


def content_sha256(text: str) -> str:
    """Hash of the extracted text exactly as stored on disk."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def normalised_content_sha256(text: str) -> str:
    """Hash of the token stream: case, whitespace and punctuation
    removed, words kept. Two fetches of one page that differ only in
    formatting hash identically here while content_sha256 differs."""
    return hashlib.sha256(
        " ".join(_tokens(text)).encode("utf-8")).hexdigest()


def normalise_source_url(url: str) -> str:
    """Canonical form for duplicate-source detection.

    Scheme and host case, a trailing slash, the fragment and utm_*
    tracking parameters do not make a new source; a meaningful query
    parameter does. Two versions of one page must replace each other
    under one slug, never coexist under two.
    """
    parts = urlsplit(url.strip())
    query = urlencode(sorted(
        (key, value) for key, value in parse_qsl(parts.query)
        if not key.lower().startswith("utm_")))
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(),
                       path, query, ""))


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = _tokens(text)
    return {tuple(words[i:i + SHINGLE_SIZE])
            for i in range(max(0, len(words) - SHINGLE_SIZE + 1))}


def find_near_duplicates(texts: dict[str, str]) -> list[dict]:
    """Pairs whose shingle similarity marks them as one document
    counted twice. Deterministic order, measured scores attached."""
    shingles = {slug: _shingles(text) for slug, text in texts.items()}
    pairs = []
    for slug_a, slug_b in itertools.combinations(sorted(texts), 2):
        set_a, set_b = shingles[slug_a], shingles[slug_b]
        if min(len(set_a), len(set_b)) < MIN_SHINGLES:
            continue
        shared = len(set_a & set_b)
        jaccard = shared / len(set_a | set_b)
        containment = shared / min(len(set_a), len(set_b))
        if (jaccard >= NEAR_DUPLICATE_JACCARD
                or containment >= NEAR_DUPLICATE_CONTAINMENT):
            pairs.append({
                "slugs": [slug_a, slug_b],
                "jaccard": round(jaccard, 4),
                "containment": round(containment, 4),
            })
    return pairs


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
    is missing a required field, a slug or source URL is duplicated,
    the extracted text file is missing or empty, two documents carry
    identical or normalised-identical text, or two documents are
    near-duplicates by shingle similarity (a duplicate document
    would double-count in retrieval and quietly inflate recall).
    """
    problems: list[str] = []
    documents: list[dict] = []
    texts: dict[str, str] = {}
    seen_slugs: dict[str, int] = {}
    seen_urls: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    seen_normalised: dict[str, str] = {}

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

        normalised_url = normalise_source_url(source["source_url"])
        if normalised_url in seen_urls:
            problems.append(
                f"{slug}: duplicate source_url {normalised_url} "
                f"already used by {seen_urls[normalised_url]!r}")
            continue
        seen_urls[normalised_url] = slug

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
        normalised = normalised_content_sha256(text)
        if normalised in seen_normalised:
            problems.append(
                f"{slug}: normalised duplicate of "
                f"{seen_normalised[normalised]!r} (same words, "
                "formatting only differs)")
            continue
        seen_hashes[digest] = slug
        seen_normalised[normalised] = slug
        texts[slug] = text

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

    accepted = {doc["slug"]: texts[doc["slug"]] for doc in documents}
    for pair in find_near_duplicates(accepted):
        slug_a, slug_b = pair["slugs"]
        problems.append(
            f"{slug_b}: near-duplicate of {slug_a!r} "
            f"(jaccard {pair['jaccard']}, "
            f"containment {pair['containment']})")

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


def diff_manifests(old: dict, new: dict) -> dict:
    """Classify every document between two corpus versions.

    A slug present in both with a new hash is changed (a new version
    of that source); a hash that moved to a new slug is renamed, not
    an add plus a remove, so incremental ingestion later can reuse
    its chunks. Everything else is added, removed or unchanged.
    """
    old_docs = {doc["slug"]: doc["sha256"] for doc in old["documents"]}
    new_docs = {doc["slug"]: doc["sha256"] for doc in new["documents"]}
    unchanged = sorted(slug for slug in old_docs.keys() & new_docs.keys()
                       if old_docs[slug] == new_docs[slug])
    changed = sorted(slug for slug in old_docs.keys() & new_docs.keys()
                     if old_docs[slug] != new_docs[slug])
    removed = sorted(old_docs.keys() - new_docs.keys())
    added = sorted(new_docs.keys() - old_docs.keys())

    renamed = []
    added_by_hash: dict[str, list[str]] = {}
    for slug in added:
        added_by_hash.setdefault(new_docs[slug], []).append(slug)
    still_removed = []
    for slug in removed:
        candidates = added_by_hash.get(old_docs[slug])
        if candidates:
            renamed.append({"from": slug, "to": candidates.pop(0)})
        else:
            still_removed.append(slug)
    renamed_to = {entry["to"] for entry in renamed}

    return {
        "old_version": old.get("corpus_version"),
        "new_version": new.get("corpus_version"),
        "version_changed": (old.get("corpus_version")
                            != new.get("corpus_version")),
        "schema_changed": (old.get("schema_version")
                           != new.get("schema_version")),
        "added": [slug for slug in added if slug not in renamed_to],
        "removed": still_removed,
        "changed": changed,
        "renamed": renamed,
        "unchanged": unchanged,
    }


def format_manifest_diff(diff: dict) -> str:
    """One-screen summary printed whenever the manifest is rebuilt."""
    lines = [f"corpus_version: {diff['old_version']} -> "
             f"{diff['new_version']}"]
    if diff["schema_changed"]:
        lines.append("schema_version changed")
    for key in ("added", "removed", "changed"):
        if diff[key]:
            lines.append(f"{key}: {', '.join(diff[key])}")
    for entry in diff["renamed"]:
        lines.append(f"renamed: {entry['from']} -> {entry['to']}")
    lines.append(f"unchanged: {len(diff['unchanged'])}")
    return "\n".join(lines)
