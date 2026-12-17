"""Incremental ingestion tests (scale-up Step 1, micro 5).

The claim under test: a rebuild embeds only added and changed
documents, reuses unchanged and renamed documents' vectors exactly,
and never trusts a prior artefact it cannot verify. A deterministic
fake embedder counts the texts it is asked to embed, so "only what
changed was embedded" is asserted as a number, not inferred from
timing. Equivalence with a full rebuild is asserted chunk for chunk
and vector for vector.
"""
import hashlib
import json

import numpy as np
import pytest

from app.incremental_index import IndexBuildError, build_index_incremental

DIM = 8


class FakeEmbedder:
    """Deterministic vectors from text hashes; records every call."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            rows.append([b / 255.0 for b in digest[:DIM]])
        return np.asarray(rows, dtype=np.float32)

    @property
    def embedded_count(self):
        return sum(len(call) for call in self.calls)


def doc(slug, sentences):
    return {"doc": slug, "text": " ".join(sentences)}


def corpus():
    return [
        doc("alpha", [f"Alpha fact number {i} about funding."
                      for i in range(30)]),
        doc("beta", [f"Beta rule number {i} about deadlines."
                     for i in range(30)]),
        doc("gamma", [f"Gamma note number {i} about eligibility."
                      for i in range(30)]),
    ]


def build(docs, out_dir, embedder, **kwargs):
    return build_index_incremental(
        docs, out_dir, chunk_tokens=512, chunk_chars=512,
        overlap_chars=50, embedder="fake-embedder",
        embed_fn=embedder, **kwargs)


def read_chunks(out_dir):
    return [json.loads(line) for line in
            (out_dir / "chunks.jsonl").read_text().splitlines()
            if line.strip()]


def read_vectors(out_dir):
    import faiss
    index = faiss.read_index(str(out_dir / "faiss.index"))
    return index.reconstruct_n(0, index.ntotal)


def test_first_build_is_full_and_writes_state(tmp_path):
    embedder = FakeEmbedder()
    stats = build(corpus(), tmp_path, embedder)
    assert stats["mode"] == "full"
    assert stats["full_rebuild_reason"] == "no_prior_state"
    assert stats["chunks_embedded"] == stats["n_chunks"]
    assert stats["chunks_reused"] == 0
    assert embedder.embedded_count == stats["n_chunks"]
    state = json.loads((tmp_path / "index_state.json").read_text())
    assert state["corpus_version"] == stats["corpus_version"]
    assert [d["slug"] for d in state["documents"]] == [
        "alpha", "beta", "gamma"]


def test_noop_rebuild_embeds_nothing_and_matches_full(tmp_path):
    first = build(corpus(), tmp_path, FakeEmbedder())
    chunks_before = read_chunks(tmp_path)
    vectors_before = read_vectors(tmp_path)

    embedder = FakeEmbedder()
    stats = build(corpus(), tmp_path, embedder)
    assert stats["mode"] == "incremental"
    assert stats["full_rebuild_reason"] is None
    assert stats["unchanged"] == ["alpha", "beta", "gamma"]
    assert stats["chunks_embedded"] == 0
    assert stats["chunks_reused"] == first["n_chunks"]
    assert embedder.calls == []
    assert read_chunks(tmp_path) == chunks_before
    assert np.array_equal(read_vectors(tmp_path), vectors_before)


def test_one_changed_document_embeds_only_its_chunks(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    vectors_before = read_vectors(tmp_path)
    chunks_before = read_chunks(tmp_path)

    docs = corpus()
    docs[1] = doc("beta", [f"Beta rule number {i} about deadlines."
                           for i in range(30)]
                  + ["Beta deadline moved to March."])
    embedder = FakeEmbedder()
    stats = build(docs, tmp_path, embedder)
    beta_chunks = [c for c in read_chunks(tmp_path)
                   if c["doc"] == "beta"]
    assert stats["changed"] == ["beta"]
    assert stats["unchanged"] == ["alpha", "gamma"]
    assert stats["chunks_embedded"] == len(beta_chunks)
    assert embedder.embedded_count == len(beta_chunks)
    # Unchanged documents keep byte-identical vectors, in place.
    kept = [i for i, c in enumerate(chunks_before)
            if c["doc"] != "beta"]
    new_positions = [i for i, c in enumerate(read_chunks(tmp_path))
                     if c["doc"] != "beta"]
    assert np.array_equal(vectors_before[kept],
                          read_vectors(tmp_path)[new_positions])


def test_added_document_embeds_only_the_new_document(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    docs = corpus() + [doc("delta", [f"Delta item {i} about visas."
                                     for i in range(30)])]
    embedder = FakeEmbedder()
    stats = build(docs, tmp_path, embedder)
    delta_chunks = [c for c in read_chunks(tmp_path)
                    if c["doc"] == "delta"]
    assert stats["added"] == ["delta"]
    assert stats["chunks_embedded"] == len(delta_chunks)
    assert embedder.embedded_count == len(delta_chunks)


def test_removed_document_drops_out_without_embedding(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    embedder = FakeEmbedder()
    stats = build(corpus()[:2], tmp_path, embedder)
    assert stats["removed"] == ["gamma"]
    assert stats["chunks_embedded"] == 0
    assert embedder.calls == []
    assert {c["doc"] for c in read_chunks(tmp_path)} == {
        "alpha", "beta"}
    assert stats["n_vectors"] == stats["n_chunks"]


def test_renamed_document_reuses_vectors_under_new_slug(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    vectors_before = read_vectors(tmp_path)
    docs = corpus()
    docs[2] = {"doc": "gamma-renamed", "text": docs[2]["text"]}
    embedder = FakeEmbedder()
    stats = build(docs, tmp_path, embedder)
    assert stats["renamed"] == [{"from": "gamma", "to": "gamma-renamed"}]
    assert stats["removed"] == []
    assert stats["chunks_embedded"] == 0
    assert embedder.calls == []
    assert [c["chunk_id"] for c in read_chunks(tmp_path)
            if c["doc"] == "gamma-renamed"][0] == "gamma-renamed-0"
    assert np.array_equal(read_vectors(tmp_path), vectors_before)


def test_incremental_result_equals_full_rebuild(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    docs = corpus()
    docs[0] = doc("alpha", [f"Alpha fact number {i} about funding."
                            for i in range(35)])
    docs.append(doc("delta", [f"Delta item {i} about visas."
                              for i in range(30)]))
    build(docs, tmp_path, FakeEmbedder())

    full_dir = tmp_path / "full"
    build(docs, full_dir, FakeEmbedder())
    assert read_chunks(tmp_path) == read_chunks(full_dir)
    assert np.array_equal(read_vectors(tmp_path),
                          read_vectors(full_dir))


def test_config_change_forces_full_rebuild(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    embedder = FakeEmbedder()
    stats = build_index_incremental(
        corpus(), tmp_path, chunk_tokens=256, chunk_chars=256,
        overlap_chars=50, embedder="fake-embedder", embed_fn=embedder)
    assert stats["mode"] == "full"
    assert stats["full_rebuild_reason"] == "config_changed:chunk_tokens"
    assert stats["chunks_embedded"] == stats["n_chunks"]


def test_embedder_change_forces_full_rebuild(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    stats = build_index_incremental(
        corpus(), tmp_path, chunk_tokens=512, chunk_chars=512,
        overlap_chars=50, embedder="other-embedder",
        embed_fn=FakeEmbedder())
    assert stats["mode"] == "full"
    assert stats["full_rebuild_reason"] == "config_changed:embedder"


def test_forced_full_ignores_prior_state(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    stats = build(corpus(), tmp_path, FakeEmbedder(),
                  incremental=False)
    assert stats["mode"] == "full"
    assert stats["full_rebuild_reason"] == "forced_full"
    assert stats["chunks_reused"] == 0


@pytest.mark.parametrize("damage,reason", [
    ("state", "corrupt_prior_state"),
    ("chunks", "prior_chunks_mismatch"),
    ("index", "prior_index_missing"),
])
def test_unverifiable_prior_artefacts_force_full_rebuild(
        tmp_path, damage, reason):
    build(corpus(), tmp_path, FakeEmbedder())
    if damage == "state":
        (tmp_path / "index_state.json").write_text("{not json")
    elif damage == "chunks":
        lines = (tmp_path / "chunks.jsonl").read_text().splitlines()
        chunk = json.loads(lines[0])
        chunk["text"] = "tampered text that was never embedded"
        lines[0] = json.dumps(chunk)
        (tmp_path / "chunks.jsonl").write_text("\n".join(lines) + "\n")
    else:
        (tmp_path / "faiss.index").unlink()
    stats = build(corpus(), tmp_path, FakeEmbedder())
    assert stats["mode"] == "full"
    assert stats["full_rebuild_reason"] == reason
    assert stats["chunks_embedded"] == stats["n_chunks"]


def test_embed_failure_leaves_previous_artefacts_untouched(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    before = {name: (tmp_path / name).read_bytes() for name in
              ("chunks.jsonl", "faiss.index", "index_state.json")}

    def failing_embedder(texts):
        raise RuntimeError("model exploded")

    docs = corpus()
    docs[0] = doc("alpha", ["Completely new alpha text."] * 30)
    with pytest.raises(RuntimeError, match="model exploded"):
        build(docs, tmp_path, failing_embedder)
    after = {name: (tmp_path / name).read_bytes() for name in before}
    assert after == before


def test_bm25_only_build_removes_stale_index(tmp_path):
    build(corpus(), tmp_path, FakeEmbedder())
    assert (tmp_path / "faiss.index").exists()
    stats = build_index_incremental(
        corpus(), tmp_path, chunk_tokens=512, chunk_chars=512,
        overlap_chars=50, embedder="bm25-only", embed_fn=None)
    assert stats["mode"] == "full"
    assert stats["full_rebuild_reason"] == "config_changed:embedder"
    assert stats["n_vectors"] == 0
    assert stats["chunks_embedded"] == 0
    assert not (tmp_path / "faiss.index").exists()
    # And a following embedded build cannot reuse BM25-only state.
    stats = build(corpus(), tmp_path, FakeEmbedder())
    assert stats["mode"] == "full"
    assert stats["chunks_embedded"] == stats["n_chunks"]


def test_duplicate_slug_and_empty_corpus_are_refused(tmp_path):
    with pytest.raises(IndexBuildError, match="duplicate"):
        build(corpus() + corpus()[:1], tmp_path, FakeEmbedder())
    with pytest.raises(IndexBuildError, match="no documents"):
        build([], tmp_path, FakeEmbedder())


def test_wrong_shape_embedding_is_refused(tmp_path):
    def bad_embedder(texts):
        return np.zeros((len(texts) + 1, DIM), dtype=np.float32)

    with pytest.raises(IndexBuildError, match="shape"):
        build(corpus(), tmp_path, bad_embedder)
    assert not (tmp_path / "chunks.jsonl").exists()


def test_nan_embedding_is_refused_with_nothing_written(tmp_path):
    def nan_embedder(texts):
        return np.full((len(texts), DIM), np.nan, dtype=np.float32)

    with pytest.raises(IndexBuildError, match="shape"):
        build(corpus(), tmp_path, nan_embedder)
    assert not (tmp_path / "chunks.jsonl").exists()


def test_nan_vectors_in_prior_index_force_full_rebuild(tmp_path):
    import faiss
    stats = build(corpus(), tmp_path, FakeEmbedder())
    index = faiss.IndexFlatIP(DIM)
    index.add(np.full((stats["n_chunks"], DIM), np.nan,
                      dtype=np.float32))
    faiss.write_index(index, str(tmp_path / "faiss.index"))
    stats = build(corpus(), tmp_path, FakeEmbedder())
    assert stats["mode"] == "full"
    assert stats["full_rebuild_reason"] == "prior_index_mismatch"
