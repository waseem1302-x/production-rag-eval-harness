"""Chunk + embed + build the FAISS index, incrementally.

Usage:
    python -m scripts.build_index
    python -m scripts.build_index --full
    python -m scripts.build_index --chunk-tokens 256 --out-dir benchmarks/results/chunk_ablation/chunk-256

Defaults (no flags) reproduce the shipped behaviour exactly:
512-token chunks, overlap 200 chars, outputs to data/processed/
(chunks.jsonl + faiss.index). `--chunk-tokens` is the Phase 2,
Step 5 ablation parameter: 256 / 512 / 1,024 tokens from the same
.txt corpus, overlap held constant at 200 chars so chunk size is
the only variable. `--out-dir` keeps an ablation index out of
data/processed/ so the working 512-token index is never overwritten.

Scale-up Step 1, micro 5 (incremental ingestion): a rebuild reuses
the chunks and vectors of documents whose content hash is unchanged
(or renamed), embedding only added and changed documents, so a
corpus-growth batch costs embedding for the batch, not the corpus.
The previous build's `index_state.json` must verify against the
previous chunks and index before anything is reused; corrupt or
mismatched artefacts, a configuration change, or `--full` force a
full rebuild and the printed stats say why (see
app/incremental_index.py). Before building from the corpus on disk,
the loaded documents must match `data/corpus_manifest.json` slug
for slug and hash for hash, so an index is never silently built
from a corpus version the manifest does not name; run
`python -m scripts.build_manifest` first after ingestion changes.
"""
import argparse
from pathlib import Path

from app.config import (
    CHUNK_OVERLAP_CHARS,
    CHUNK_TOKENS,
    PROCESSED_DIR,
    chunk_chars_for_tokens,
)
from app.embeddings import embed, embedder_name
from app.incremental_index import IndexBuildError, build_index_incremental
from app.ingest import load_documents
from app.manifest import MANIFEST_FILE, content_sha256, load_manifest

CHUNK_TOKEN_CHOICES = (256, 512, 1024)


def _verify_against_manifest(docs: list[dict]) -> None:
    """Refuse to index a corpus the manifest does not describe."""
    if not MANIFEST_FILE.is_file():
        raise IndexBuildError(
            f"corpus manifest missing ({MANIFEST_FILE}); run "
            "python -m scripts.build_manifest first")
    manifest = load_manifest()
    manifested = {doc["slug"]: doc["sha256"]
                  for doc in manifest["documents"]}
    loaded = {doc["doc"]: content_sha256(doc["text"]) for doc in docs}
    if loaded != manifested:
        added = sorted(loaded.keys() - manifested.keys())
        removed = sorted(manifested.keys() - loaded.keys())
        changed = sorted(
            slug for slug in loaded.keys() & manifested.keys()
            if loaded[slug] != manifested[slug])
        raise IndexBuildError(
            "corpus on disk does not match data/corpus_manifest.json "
            f"(unmanifested: {added or 'none'}, missing: "
            f"{removed or 'none'}, changed: {changed or 'none'}); "
            "run python -m scripts.build_manifest first")


def build_index(chunk_tokens: int = CHUNK_TOKENS, out_dir=None,
                docs: list[dict] | None = None,
                incremental: bool = True) -> dict:
    """Build chunks + FAISS index for one chunk size.

    Returns stats: chunk_tokens, chunk_chars, overlap_chars,
    n_documents, n_chunks, n_vectors, chunks_file, index_file,
    embedder, plus the incremental diff (mode, full_rebuild_reason,
    corpus_version, added/changed/renamed/removed/unchanged,
    chunks_embedded, chunks_reused, state_file). `docs` injects an
    in-memory corpus for tests and measurement; the default loads
    the corpus on disk and verifies it against the manifest.
    Raises ValueError for an unsupported chunk size or a corpus the
    manifest does not describe.
    """
    if chunk_tokens not in CHUNK_TOKEN_CHOICES:
        raise ValueError(
            f"unsupported chunk size: {chunk_tokens!r} "
            f"(expected one of {list(CHUNK_TOKEN_CHOICES)})")
    out_dir = PROCESSED_DIR if out_dir is None else Path(out_dir)
    chunk_chars = chunk_chars_for_tokens(chunk_tokens)
    if docs is None:
        docs = load_documents()
        _verify_against_manifest(docs)
    embedder = embedder_name()
    stats = build_index_incremental(
        docs, out_dir,
        chunk_tokens=chunk_tokens, chunk_chars=chunk_chars,
        overlap_chars=CHUNK_OVERLAP_CHARS, embedder=embedder,
        embed_fn=embed if embedder != "bm25-only" else None,
        incremental=incremental)
    print(f"documents: {stats['n_documents']} "
          f"(corpus_version {stats['corpus_version']})")
    print(f"mode: {stats['mode']}"
          + (f" ({stats['full_rebuild_reason']})"
             if stats["full_rebuild_reason"] else ""))
    print(f"added: {stats['added'] or 'none'}  "
          f"changed: {stats['changed'] or 'none'}  "
          f"renamed: {stats['renamed'] or 'none'}  "
          f"removed: {stats['removed'] or 'none'}  "
          f"unchanged: {len(stats['unchanged'])}")
    print(f"total chunks: {stats['n_chunks']} "
          f"(embedded {stats['chunks_embedded']}, "
          f"reused {stats['chunks_reused']}; "
          f"saved to {stats['chunks_file']})")
    print(f"embedder: {embedder}")
    if embedder != "bm25-only":
        print(f"FAISS index: {stats['n_vectors']} vectors, "
              f"dim {stats['embedding_dim']} "
              f"(saved to {stats['index_file']})")
    else:
        print("WARNING: embedding model unavailable; index not built, "
              "retrieval will be BM25-only.")
    return {
        "chunk_tokens": chunk_tokens,
        "chunk_chars": chunk_chars,
        "overlap_chars": CHUNK_OVERLAP_CHARS,
        "embedder": embedder,
        **stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chunk + embed + build the FAISS index.")
    parser.add_argument("--chunk-tokens", type=int, default=CHUNK_TOKENS,
                        choices=list(CHUNK_TOKEN_CHOICES),
                        help="chunk size in tokens (default: 512)")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="output directory (default: data/processed/)")
    parser.add_argument("--full", action="store_true",
                        help="force a full rebuild, ignoring prior state")
    args = parser.parse_args()
    build_index(chunk_tokens=args.chunk_tokens,
                out_dir=Path(args.out_dir) if args.out_dir else None,
                incremental=not args.full)
