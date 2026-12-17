"""Incremental index builds: re-embed only what changed.

Corpus growth lands in batches (19 documents today, 100 planned).
Re-chunking and re-embedding every document for each batch wastes
the one expensive step, embedding, on text that did not change, and
the waste grows with the corpus. The manifest already gives every
document a content hash and `diff_manifests` already names what was
added, removed, changed or renamed between corpus versions; this
module makes the index build honour that diff.

How it works: each build writes `index_state.json` beside
`chunks.jsonl` and `faiss.index`, recording the chunking
configuration, the embedder, and per document the content SHA-256
plus the chunk ids and chunk text hashes it produced. The next
build reuses a document's chunks and vectors only when all of these
still hold:

- the configuration (chunk tokens/chars, overlap, embedder) is
  unchanged, otherwise chunk boundaries or vector meaning changed;
- the previous artefacts verify against the state: chunk ids in
  order, every chunk text hashing to the recorded value, and the
  FAISS index holding exactly one vector per chunk at the recorded
  dimension. A tampered, truncated or stale artefact is never
  trusted silently;
- the document content hash is unchanged, or the same hash arrives
  under a new slug (a rename reuses vectors; only chunk ids move);
- re-chunking the unchanged text reproduces the recorded chunk
  texts exactly, so a chunking-code change cannot smuggle old
  boundaries into a new index.

Anything else falls back to a full rebuild and the stats say why
(`full_rebuild_reason`): no prior state, corrupt state, artefact
mismatch, configuration change, or an explicit `--full`. Added and
changed documents are embedded; removed documents drop out.
Embedding happens before any file is written and artefacts are
replaced atomically (temp file + rename, state last), so a failed
embed leaves the previous index exactly as it was. When the
embedder is unavailable (BM25-only), a stale FAISS index from an
earlier embedded build is removed rather than left to disagree
with the new chunks.

Known limitation: an embedder whose weights change under the same
name is not detectable from the name alone; `--full` is the escape
hatch after a model upgrade.
"""
import json
import os
from pathlib import Path

import numpy as np

from .chunking import chunk_document
from .manifest import content_sha256, corpus_version

STATE_FILE_NAME = "index_state.json"
STATE_SCHEMA_VERSION = 1
BM25_ONLY = "bm25-only"


class IndexBuildError(ValueError):
    """The index cannot be built as-is. The message says why."""


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _load_prior(out_dir: Path, config: dict, embedder: str):
    """Verify previous artefacts against their state.

    Returns (state, chunks, vectors, reason). On any problem the
    first three are None and reason names the full-rebuild cause;
    a prior build is trusted only whole, never in part.
    """
    state_path = out_dir / STATE_FILE_NAME
    if not state_path.is_file():
        return None, None, None, "no_prior_state"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, None, None, "corrupt_prior_state"
    if not isinstance(state, dict) \
            or state.get("schema_version") != STATE_SCHEMA_VERSION \
            or not isinstance(state.get("documents"), list):
        return None, None, None, "corrupt_prior_state"
    for key, value in config.items():
        if state.get(key) != value:
            return None, None, None, f"config_changed:{key}"
    if state.get("embedder") != embedder:
        return None, None, None, "config_changed:embedder"

    expected_ids: list[str] = []
    expected_hashes: list[str] = []
    for doc in state["documents"]:
        if not isinstance(doc, dict) \
                or not isinstance(doc.get("slug"), str) \
                or not isinstance(doc.get("sha256"), str) \
                or not isinstance(doc.get("chunk_ids"), list) \
                or not isinstance(doc.get("chunk_sha256"), list) \
                or len(doc["chunk_ids"]) != len(doc["chunk_sha256"]):
            return None, None, None, "corrupt_prior_state"
        expected_ids.extend(doc["chunk_ids"])
        expected_hashes.extend(doc["chunk_sha256"])

    chunks_path = out_dir / "chunks.jsonl"
    if not chunks_path.is_file():
        return None, None, None, "prior_chunks_missing"
    try:
        chunks = [json.loads(line) for line in
                  chunks_path.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, None, None, "prior_chunks_corrupt"
    if any(not isinstance(c, dict)
           or not isinstance(c.get("text"), str) for c in chunks) \
            or [c.get("chunk_id") for c in chunks] != expected_ids \
            or any(content_sha256(c["text"]) != digest
                   for c, digest in zip(chunks, expected_hashes)):
        return None, None, None, "prior_chunks_mismatch"

    vectors = None
    if embedder != BM25_ONLY:
        index_path = out_dir / "faiss.index"
        if not index_path.is_file():
            return None, None, None, "prior_index_missing"
        try:
            import faiss
            index = faiss.read_index(str(index_path))
        except Exception:
            return None, None, None, "prior_index_corrupt"
        if index.ntotal != len(chunks) \
                or index.d != state.get("embedding_dim"):
            return None, None, None, "prior_index_mismatch"
        vectors = index.reconstruct_n(0, index.ntotal) \
            if index.ntotal else np.zeros(
                (0, state["embedding_dim"]), dtype=np.float32)
        if not np.isfinite(vectors).all():
            return None, None, None, "prior_index_mismatch"
    return state, chunks, vectors, None


def build_index_incremental(docs: list[dict], out_dir: Path, *,
                            chunk_tokens: int, chunk_chars: int,
                            overlap_chars: int, embedder: str,
                            embed_fn=None,
                            incremental: bool = True) -> dict:
    """Build chunks + FAISS index, reusing unchanged documents.

    `docs` is [{"doc": slug, "text": str}] in output order.
    `embed_fn` maps a list of texts to an (n, dim) float array and
    is required unless `embedder` is "bm25-only". Returns stats
    including the diff classification and how many chunk texts were
    actually embedded, which is the cost this module exists to cut.
    """
    if not docs:
        raise IndexBuildError("no documents to index")
    slugs = [doc["doc"] for doc in docs]
    if len(set(slugs)) != len(slugs):
        raise IndexBuildError("duplicate document slug in index input")
    if embedder != BM25_ONLY and embed_fn is None:
        raise IndexBuildError(
            f"embedder {embedder!r} named but no embed function given")

    out_dir.mkdir(parents=True, exist_ok=True)
    config = {"chunk_tokens": chunk_tokens, "chunk_chars": chunk_chars,
              "overlap_chars": overlap_chars}

    if incremental:
        prior_state, prior_chunks, prior_vectors, reason = _load_prior(
            out_dir, config, embedder)
    else:
        prior_state, prior_chunks, prior_vectors = None, None, None
        reason = "forced_full"

    # Reusable chunks/vectors keyed by document content hash, so a
    # rename (same hash, new slug) reuses exactly like an unchanged
    # document. Prior slugs are kept for the diff classification.
    reusable: dict[str, dict] = {}
    prior_slugs: dict[str, str] = {}
    if prior_state is not None:
        offset = 0
        for doc in prior_state["documents"]:
            count = len(doc["chunk_ids"])
            reusable[doc["sha256"]] = {
                "slug": doc["slug"],
                "texts": [c["text"] for c in
                          prior_chunks[offset:offset + count]],
                "vectors": (prior_vectors[offset:offset + count]
                            if prior_vectors is not None else None),
            }
            prior_slugs[doc["slug"]] = doc["sha256"]
            offset += count

    new_slugs = set(slugs)
    added, changed, renamed, unchanged = [], [], [], []
    all_chunks: list[dict] = []
    chunk_vectors: list = []  # per chunk: reused vector or None
    to_embed: list[tuple[int, str]] = []
    chunks_reused = 0
    state_documents = []

    for doc in docs:
        slug, text = doc["doc"], doc["text"]
        digest = content_sha256(text)
        chunks = chunk_document(slug, text, chunk_chars=chunk_chars,
                                overlap_chars=overlap_chars)
        prior = reusable.get(digest)
        # Reuse only if re-chunking reproduces the recorded chunk
        # texts; a chunker change re-embeds instead of mixing
        # old boundaries into the new index.
        reuse = prior is not None and prior["texts"] == [
            c["text"] for c in chunks]
        if slug in prior_slugs and prior_slugs[slug] == digest:
            unchanged.append(slug)
        elif prior is not None and prior["slug"] not in new_slugs:
            renamed.append({"from": prior["slug"], "to": slug})
        elif slug in prior_slugs:
            changed.append(slug)
        else:
            added.append(slug)

        for i, chunk in enumerate(chunks):
            if reuse:
                chunks_reused += 1
                chunk_vectors.append(
                    prior["vectors"][i] if embedder != BM25_ONLY
                    else None)
            else:
                chunk_vectors.append(None)
                if embedder != BM25_ONLY:
                    to_embed.append((len(all_chunks), chunk["text"]))
            all_chunks.append(chunk)
        state_documents.append({
            "slug": slug,
            "sha256": digest,
            "chunk_ids": [c["chunk_id"] for c in chunks],
            "chunk_sha256": [content_sha256(c["text"]) for c in chunks],
        })

    if not all_chunks:
        raise IndexBuildError("documents produced no chunks")
    renamed_from = {entry["from"] for entry in renamed}
    removed = sorted(slug for slug in prior_slugs
                     if slug not in new_slugs
                     and slug not in renamed_from)

    # Embed before writing anything: a failure here leaves the
    # previous artefacts untouched.
    embedding_dim = None
    vectors = None
    if embedder != BM25_ONLY:
        if to_embed:
            fresh = np.asarray(
                embed_fn([text for _, text in to_embed]),
                dtype=np.float32)
            if fresh.ndim != 2 or fresh.shape[0] != len(to_embed) \
                    or fresh.shape[1] < 1 \
                    or not np.isfinite(fresh).all():
                raise IndexBuildError(
                    f"embedder returned shape {fresh.shape} for "
                    f"{len(to_embed)} texts")
            for row, (position, _) in enumerate(to_embed):
                chunk_vectors[position] = fresh[row]
            embedding_dim = int(fresh.shape[1])
        reused_dims = {int(v.shape[0]) for v in chunk_vectors
                       if v is not None}
        if len(reused_dims) > 1 or (
                embedding_dim is not None and reused_dims
                and reused_dims != {embedding_dim}):
            raise IndexBuildError(
                "reused and fresh vectors disagree on dimension")
        if embedding_dim is None:
            embedding_dim = reused_dims.pop() if reused_dims else None
        if all_chunks and embedding_dim is None:
            raise IndexBuildError("no vectors produced for chunks")
        vectors = (np.stack(chunk_vectors).astype(np.float32)
                   if chunk_vectors else np.zeros(
                       (0, embedding_dim or 0), dtype=np.float32))

    chunks_payload = "".join(
        json.dumps(chunk, ensure_ascii=False) + "\n"
        for chunk in all_chunks).encode("utf-8")
    _atomic_write_bytes(out_dir / "chunks.jsonl", chunks_payload)

    index_file = out_dir / "faiss.index"
    n_vectors = 0
    if embedder != BM25_ONLY:
        import faiss
        index = faiss.IndexFlatIP(vectors.shape[1])
        if len(vectors):
            index.add(vectors)
        tmp_index = out_dir / "faiss.index.tmp"
        faiss.write_index(index, str(tmp_index))
        os.replace(tmp_index, index_file)
        n_vectors = index.ntotal
    elif index_file.exists():
        # BM25-only build: a stale embedded index beside new chunks
        # would silently disagree with them. Remove it.
        index_file.unlink()

    version = corpus_version(
        [{"slug": d["slug"], "sha256": d["sha256"]}
         for d in state_documents])
    state = {
        "schema_version": STATE_SCHEMA_VERSION,
        "corpus_version": version,
        "embedder": embedder,
        "embedding_dim": embedding_dim,
        **config,
        "documents": state_documents,
    }
    _atomic_write_bytes(
        out_dir / STATE_FILE_NAME,
        (json.dumps(state, indent=2, ensure_ascii=False) + "\n"
         ).encode("utf-8"))

    return {
        "mode": "incremental" if prior_state is not None else "full",
        "full_rebuild_reason": reason,
        "corpus_version": version,
        "n_documents": len(docs),
        "n_chunks": len(all_chunks),
        "n_vectors": n_vectors,
        "embedding_dim": embedding_dim,
        "added": added,
        "changed": changed,
        "renamed": renamed,
        "removed": removed,
        "unchanged": unchanged,
        "chunks_embedded": len(to_embed),
        "chunks_reused": chunks_reused,
        "chunks_file": str(out_dir / "chunks.jsonl"),
        "index_file": str(index_file),
        "state_file": str(out_dir / STATE_FILE_NAME),
    }
