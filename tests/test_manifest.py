"""Tests for the corpus manifest (scale-up Step 1, micro 1).

The manifest is the contract every later benchmark names: same corpus,
same version, on any machine. These tests pin the failure modes that
must stay loud as the corpus grows past 100 documents: duplicate
slugs, duplicate content, missing or empty text, missing source
fields. A silent pass on any of them would corrupt every number
measured afterwards.
"""
import hashlib
import json

import pytest

from app.ingest import load_sources
from app.manifest import (
    ManifestError,
    build_manifest,
    content_sha256,
    corpus_version,
    load_manifest,
)


def _source(slug, **overrides):
    source = {
        "slug": slug,
        "title": f"{slug} title",
        "source_url": f"https://example.org/{slug}",
    }
    source.update(overrides)
    return source


def _write_doc(raw_dir, slug, text, meta=None):
    (raw_dir / f"{slug}.txt").write_text(text, encoding="utf-8")
    if meta is not None:
        (raw_dir / f"{slug}.json").write_text(
            json.dumps(meta), encoding="utf-8")


def test_manifest_records_hash_chars_and_metadata(tmp_path):
    _write_doc(tmp_path, "alpha", "Alpha scholarship text.",
               meta={"fetched_at": "2026-12-13T00:00:00+00:00",
                     "fetch_method": "http", "http_status": 200})
    manifest = build_manifest([_source("alpha")], raw_dir=tmp_path)
    assert manifest["document_count"] == 1
    doc = manifest["documents"][0]
    assert doc["sha256"] == hashlib.sha256(
        b"Alpha scholarship text.").hexdigest()
    assert doc["chars"] == len("Alpha scholarship text.")
    assert doc["document_type"] == "web_page"
    assert doc["fetch_method"] == "http"
    assert manifest["total_chars"] == doc["chars"]


def test_corpus_version_is_order_independent(tmp_path):
    _write_doc(tmp_path, "alpha", "Alpha text.")
    _write_doc(tmp_path, "beta", "Beta text, different.")
    forward = build_manifest(
        [_source("alpha"), _source("beta")], raw_dir=tmp_path)
    reversed_order = build_manifest(
        [_source("beta"), _source("alpha")], raw_dir=tmp_path)
    assert forward["corpus_version"] == reversed_order["corpus_version"]
    assert [d["slug"] for d in forward["documents"]] == ["alpha", "beta"]


def test_content_change_changes_corpus_version(tmp_path):
    _write_doc(tmp_path, "alpha", "Deadline is 1 January.")
    before = build_manifest([_source("alpha")], raw_dir=tmp_path)
    _write_doc(tmp_path, "alpha", "Deadline is 1 February.")
    after = build_manifest([_source("alpha")], raw_dir=tmp_path)
    assert before["corpus_version"] != after["corpus_version"]


def test_duplicate_slug_fails_loudly(tmp_path):
    _write_doc(tmp_path, "alpha", "Alpha text.")
    with pytest.raises(ManifestError, match="duplicate slug 'alpha'"):
        build_manifest([_source("alpha"), _source("alpha")],
                       raw_dir=tmp_path)


def test_duplicate_content_fails_loudly(tmp_path):
    _write_doc(tmp_path, "alpha", "Same extracted text.")
    _write_doc(tmp_path, "beta", "Same extracted text.")
    with pytest.raises(ManifestError, match="duplicate document"):
        build_manifest([_source("alpha"), _source("beta")],
                       raw_dir=tmp_path)


def test_missing_and_empty_text_fail_loudly(tmp_path):
    _write_doc(tmp_path, "empty", "   \n")
    with pytest.raises(ManifestError) as excinfo:
        build_manifest([_source("ghost"), _source("empty")],
                       raw_dir=tmp_path)
    message = str(excinfo.value)
    assert "ghost: extracted text missing" in message
    assert "empty: extracted text is empty" in message


def test_missing_source_fields_fail_loudly(tmp_path):
    _write_doc(tmp_path, "alpha", "Alpha text.")
    broken = {"slug": "alpha", "title": "No URL here"}
    with pytest.raises(ManifestError, match="missing fields: source_url"):
        build_manifest([broken], raw_dir=tmp_path)


def test_empty_corpus_fails_loudly(tmp_path):
    with pytest.raises(ManifestError, match="no documents"):
        build_manifest([], raw_dir=tmp_path)


def test_pdf_without_ingestion_metadata_fails_loudly(tmp_path):
    # Since PDF ingestion landed (micro 3), declaring "pdf" is not
    # enough: page count, per-page chars, parser and the PDF bytes
    # on disk must all check out. Full PDF manifest coverage is in
    # tests/test_pdf_ingestion.py.
    _write_doc(tmp_path, "guide", "PDF guide text.")
    with pytest.raises(ManifestError, match="page_count"):
        build_manifest(
            [_source("guide", document_type="pdf")], raw_dir=tmp_path)


def test_committed_manifest_matches_current_corpus():
    """The committed manifest must describe the corpus on disk.

    If a document is added or edited without rebuilding the manifest,
    this fails, so a benchmark can never silently run on content the
    manifest does not name.
    """
    committed = load_manifest()
    rebuilt = build_manifest(load_sources())
    assert committed == rebuilt
    assert committed["document_count"] == 59  # batch 4, 21 Dec 2026
    assert committed["corpus_version"] == corpus_version(
        committed["documents"])
    for doc in committed["documents"]:
        text = open(doc["text_path"], encoding="utf-8").read()
        assert doc["sha256"] == content_sha256(text), doc["slug"]
