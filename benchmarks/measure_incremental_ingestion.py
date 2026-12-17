"""Measure incremental ingestion (scale-up Step 1, micro 5).

Corpus growth lands in batches, so the cost that matters is what a
batch pays: embedding for the batch, or embedding for the whole
corpus again. This measures, on the real corpus with the real
embedder, four builds in throwaway directories:

- full build from scratch (the old behaviour every time);
- no-op rebuild (nothing changed);
- one document changed (the median-size document gains a sentence);
- one document added (a synthetic distinct document, batch of one).

Embedded chunk counts are exact; wall times are medians over
repeats on this machine and include chunking, state verification
and artefact writes. It also checks the equivalence claim: the
incremental result after the change has identical chunks to a full
rebuild and vectors within float tolerance.

    python -m benchmarks.measure_incremental_ingestion

Results: benchmarks/results/incremental_ingestion.json and .md.
"""
import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from app.config import CHUNK_CHARS, CHUNK_OVERLAP_CHARS, CHUNK_TOKENS
from app.embeddings import embed, embedder_name
from app.incremental_index import build_index_incremental
from app.ingest import load_documents
from app.manifest import load_manifest

RESULTS_DIR = Path(__file__).resolve().parent / "results"
REPEATS = 3


def _build(docs, out_dir):
    return build_index_incremental(
        docs, Path(out_dir), chunk_tokens=CHUNK_TOKENS,
        chunk_chars=CHUNK_CHARS, overlap_chars=CHUNK_OVERLAP_CHARS,
        embedder=embedder_name(), embed_fn=embed)


def _timed(build_fn, repeats=REPEATS):
    """Median wall time; build_fn returns the stats of its last run."""
    samples, stats = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        stats = build_fn()
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples), 2), stats


def measure():
    docs = load_documents()
    manifest = load_manifest()
    by_size = sorted(docs, key=lambda d: len(d["text"]))
    changed_slug = by_size[len(by_size) // 2]["doc"]
    changed_docs = [
        {**doc, "text": doc["text"] + "\nThe deadline moved to March."}
        if doc["doc"] == changed_slug else doc
        for doc in docs]
    added_docs = docs + [{
        "doc": "synthetic-batch-document",
        "text": " ".join(
            f"Synthetic batch sentence {i} about a new scholarship."
            for i in range(120)),
    }]

    work = Path(tempfile.mkdtemp(prefix="incremental-measure-"))
    try:
        # Warm the embedder so model load is not billed to the full
        # build; every scenario then pays only its own work.
        embed(["warm up"])

        def full():
            target = work / "full"
            shutil.rmtree(target, ignore_errors=True)
            return _build(docs, target)

        full_ms, full_stats = _timed(full)

        base = work / "base"
        _build(docs, base)

        def scenario(name, scenario_docs):
            def run():
                target = work / name
                shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(base, target)
                return _build(scenario_docs, target)
            return run

        noop_ms, noop_stats = _timed(scenario("noop", docs))
        changed_ms, changed_stats = _timed(
            scenario("changed", changed_docs))
        added_ms, added_stats = _timed(scenario("added", added_docs))

        # Equivalence: incremental-after-change vs full rebuild.
        incremental_dir = work / "changed"
        full_changed_dir = work / "full-changed"
        _build(changed_docs, full_changed_dir)
        import faiss
        inc_index = faiss.read_index(
            str(incremental_dir / "faiss.index"))
        full_index = faiss.read_index(
            str(full_changed_dir / "faiss.index"))
        inc_vectors = inc_index.reconstruct_n(0, inc_index.ntotal)
        full_vectors = full_index.reconstruct_n(0, full_index.ntotal)
        chunks_equal = (
            (incremental_dir / "chunks.jsonl").read_bytes()
            == (full_changed_dir / "chunks.jsonl").read_bytes())
        max_vector_diff = float(
            np.abs(inc_vectors - full_vectors).max())
    finally:
        shutil.rmtree(work, ignore_errors=True)

    def summary(stats, ms):
        return {
            "median_ms": ms,
            "mode": stats["mode"],
            "documents": stats["n_documents"],
            "chunks": stats["n_chunks"],
            "chunks_embedded": stats["chunks_embedded"],
            "chunks_reused": stats["chunks_reused"],
        }

    return {
        "corpus_version": manifest["corpus_version"],
        "documents": len(docs),
        "embedder": embedder_name(),
        "chunk_tokens": CHUNK_TOKENS,
        "repeats": REPEATS,
        "changed_document": changed_slug,
        "full_build": summary(full_stats, full_ms),
        "noop_rebuild": summary(noop_stats, noop_ms),
        "one_document_changed": summary(changed_stats, changed_ms),
        "one_document_added": summary(added_stats, added_ms),
        "equivalence": {
            "chunks_identical_to_full_rebuild": chunks_equal,
            "max_vector_abs_diff": max_vector_diff,
        },
    }


def main():
    report = measure()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "incremental_ingestion.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rows = "\n".join(
        f"| {label} | {r['mode']} | {r['documents']} | {r['chunks']} "
        f"| {r['chunks_embedded']} | {r['chunks_reused']} "
        f"| {r['median_ms']} |"
        for label, r in [
            ("Full build", report["full_build"]),
            ("No-op rebuild", report["noop_rebuild"]),
            (f"One document changed ({report['changed_document']})",
             report["one_document_changed"]),
            ("One document added", report["one_document_added"]),
        ])
    (RESULTS_DIR / "incremental_ingestion.md").write_text(
        "# Incremental ingestion measurement (Step 1, micro 5)\n\n"
        f"Corpus version `{report['corpus_version']}`, "
        f"{report['documents']} documents, embedder "
        f"`{report['embedder']}`, {report['chunk_tokens']}-token "
        f"chunks, median of {report['repeats']} runs on this "
        "machine, embedder warmed before timing.\n\n"
        "| Scenario | Mode | Documents | Chunks | Embedded | "
        "Reused | Median ms |\n"
        "|---|---|---|---|---|---|---|\n"
        f"{rows}\n\n"
        "Equivalence with a full rebuild after the change: chunks "
        f"identical = "
        f"{report['equivalence']['chunks_identical_to_full_rebuild']},"
        " max vector abs diff = "
        f"{report['equivalence']['max_vector_abs_diff']:.2e}.\n\n"
        "Reading: a corpus-growth batch now pays embedding for the "
        "batch only. The no-op rebuild still re-chunks in memory and "
        "verifies every prior chunk hash before reusing vectors, "
        "which is the cost of never trusting a stale artefact; "
        "embedding, the expensive step, drops to zero.\n",
        encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
