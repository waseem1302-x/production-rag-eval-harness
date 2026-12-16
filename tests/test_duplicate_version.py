"""Tests for duplicate and version handling (scale-up Step 1, micro 4).

Exact-hash duplicate detection (micro 1) misses the failures corpus
growth actually produces: the same page fetched twice with different
whitespace or casing, the same source URL added under a second slug,
last year's guideline sitting beside this year's near-identical one,
and a short page wholly contained in a long one. Each would
double-count in retrieval and quietly inflate recall. These tests pin
the guards, and the manifest diff that makes every corpus version
change explicit: added, removed, changed, renamed, unchanged.
"""
import json

import pytest

from app.manifest import (
    ManifestError,
    build_manifest,
    diff_manifests,
    find_near_duplicates,
    format_manifest_diff,
    normalise_source_url,
    normalised_content_sha256,
)


def _source(slug, **overrides):
    source = {
        "slug": slug,
        "title": f"{slug} title",
        "source_url": f"https://example.org/{slug}",
    }
    source.update(overrides)
    return source


def _write_doc(raw_dir, slug, text):
    (raw_dir / f"{slug}.txt").write_text(text, encoding="utf-8")


def _words(prefix, count):
    return " ".join(f"{prefix}{i}" for i in range(count))


# --- normalised duplicate content -------------------------------------

def test_case_whitespace_and_punctuation_duplicate_fails(tmp_path):
    _write_doc(tmp_path, "alpha",
               "Deadline is 1 January 2027. Apply online now.")
    _write_doc(tmp_path, "beta",
               "  DEADLINE   is 1 January, 2027!\nApply online now  ")
    with pytest.raises(ManifestError, match="normalised duplicate"):
        build_manifest([_source("alpha"), _source("beta")],
                       raw_dir=tmp_path)


def test_normalised_hash_ignores_formatting_not_words():
    assert (normalised_content_sha256("Apply by 1 January.")
            == normalised_content_sha256("apply  by\n1 january"))
    assert (normalised_content_sha256("Apply by 1 January.")
            != normalised_content_sha256("Apply by 1 February."))


# --- duplicate source URL ----------------------------------------------

@pytest.mark.parametrize("url", [
    "https://example.org/guide",
    "https://example.org/guide/",
    "https://EXAMPLE.org/guide#deadline",
    "https://example.org/guide?utm_source=newsletter",
])
def test_same_source_url_under_second_slug_fails(tmp_path, url):
    _write_doc(tmp_path, "alpha", _words("alpha", 60))
    _write_doc(tmp_path, "beta", _words("beta", 60))
    with pytest.raises(ManifestError, match="duplicate source_url"):
        build_manifest(
            [_source("alpha", source_url="https://example.org/guide"),
             _source("beta", source_url=url)],
            raw_dir=tmp_path)


def test_url_normalisation_keeps_meaningful_query():
    assert (normalise_source_url("https://example.org/g?id=2&utm_x=1")
            == normalise_source_url("https://example.org/g/?id=2"))
    assert (normalise_source_url("https://example.org/g?id=2")
            != normalise_source_url("https://example.org/g?id=3"))


# --- near-duplicate content ---------------------------------------------

def test_one_word_changed_copy_is_near_duplicate(tmp_path):
    base = _words("word", 200)
    changed = base.replace("word100", "deadline2027")
    _write_doc(tmp_path, "guide-2026", base)
    _write_doc(tmp_path, "guide-2027", changed)
    with pytest.raises(ManifestError, match="near-duplicate"):
        build_manifest([_source("guide-2026"), _source("guide-2027")],
                       raw_dir=tmp_path)


def test_short_document_contained_in_long_one_fails(tmp_path):
    long_text = _words("word", 400)
    short_text = " ".join(long_text.split()[100:180])
    _write_doc(tmp_path, "full-guide", long_text)
    _write_doc(tmp_path, "excerpt", short_text)
    with pytest.raises(ManifestError, match="near-duplicate"):
        build_manifest([_source("full-guide"), _source("excerpt")],
                       raw_dir=tmp_path)


def test_related_but_distinct_documents_pass(tmp_path):
    # Shared boilerplate at the level measured on the real corpus
    # (max legit containment 0.6041) must not block growth.
    shared = _words("shared", 120)
    _write_doc(tmp_path, "alpha", shared + " " + _words("alpha", 80))
    _write_doc(tmp_path, "beta", shared + " " + _words("beta", 80))
    manifest = build_manifest(
        [_source("alpha"), _source("beta")], raw_dir=tmp_path)
    assert manifest["document_count"] == 2
    assert find_near_duplicates(
        {"alpha": shared + " " + _words("alpha", 80),
         "beta": shared + " " + _words("beta", 80)}) == []


def test_tiny_documents_do_not_false_positive():
    # Below the shingle floor, similarity is noise; the normalised
    # hash still catches a true token-for-token duplicate.
    pairs = find_near_duplicates({
        "alpha": "apply online before the deadline today",
        "beta": "apply online before the deadline tomorrow",
    })
    assert pairs == []


def test_near_duplicate_report_carries_measured_scores():
    base = _words("word", 200)
    pairs = find_near_duplicates(
        {"a": base, "b": base.replace(" word7 ", " changed ")})
    assert len(pairs) == 1
    assert pairs[0]["slugs"] == ["a", "b"]
    assert pairs[0]["jaccard"] >= 0.85
    assert pairs[0]["containment"] >= 0.90


# --- manifest version diff ----------------------------------------------

def _manifest(version, docs, schema=1):
    return {
        "schema_version": schema,
        "corpus_version": version,
        "document_count": len(docs),
        "documents": [{"slug": slug, "sha256": sha}
                      for slug, sha in docs],
    }


def test_diff_classifies_every_change():
    old = _manifest("v1", [("keep", "h1"), ("change", "h2"),
                           ("remove", "h3"), ("old-name", "h4")])
    new = _manifest("v2", [("keep", "h1"), ("change", "h2b"),
                           ("add", "h5"), ("new-name", "h4")])
    diff = diff_manifests(old, new)
    assert diff["unchanged"] == ["keep"]
    assert diff["changed"] == ["change"]
    assert diff["added"] == ["add"]
    assert diff["removed"] == ["remove"]
    assert diff["renamed"] == [{"from": "old-name", "to": "new-name"}]
    assert diff["version_changed"] is True
    assert diff["schema_changed"] is False


def test_diff_identical_manifests_is_empty():
    manifest = _manifest("v1", [("alpha", "h1"), ("beta", "h2")])
    diff = diff_manifests(manifest, json.loads(json.dumps(manifest)))
    assert diff["unchanged"] == ["alpha", "beta"]
    assert diff["added"] == diff["removed"] == diff["changed"] == []
    assert diff["renamed"] == []
    assert diff["version_changed"] is False


def test_diff_flags_schema_change_and_formats_summary():
    old = _manifest("v1", [("alpha", "h1")], schema=1)
    new = _manifest("v2", [("alpha", "h1"), ("beta", "h2")], schema=2)
    diff = diff_manifests(old, new)
    assert diff["schema_changed"] is True
    text = format_manifest_diff(diff)
    assert "v1 -> v2" in text
    assert "added: beta" in text
    assert "unchanged: 1" in text
