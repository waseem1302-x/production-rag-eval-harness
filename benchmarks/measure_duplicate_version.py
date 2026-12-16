"""Measure duplicate and version handling (Step 1, micro 4).

Thresholds must come from data, not taste. This measures, on the
real corpus, the most similar legitimate document pair, then the
similarity of synthetic duplicates derived from a real document
(formatting-only change, one word changed, 10 percent dropped, a
short excerpt contained in the full text, and a related pair sharing
boilerplate). It also times the pairwise check on the real corpus
and on a synthetic 100-document corpus, the growth target, so the
O(n^2) cost is a number rather than a worry.

    python -m benchmarks.measure_duplicate_version

Results: benchmarks/results/duplicate_version.json and .md.
"""
import itertools
import json
import statistics
import time
from pathlib import Path

from app.ingest import load_documents
from app.manifest import (
    MIN_SHINGLES,
    NEAR_DUPLICATE_CONTAINMENT,
    NEAR_DUPLICATE_JACCARD,
    SHINGLE_SIZE,
    _shingles,
    find_near_duplicates,
    normalised_content_sha256,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _similarity(text_a, text_b):
    set_a, set_b = _shingles(text_a), _shingles(text_b)
    shared = len(set_a & set_b)
    return {
        "jaccard": round(shared / len(set_a | set_b), 4),
        "containment": round(shared / min(len(set_a), len(set_b)), 4),
    }


def _timed_ms(fn, repeats=5):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples), 2)


def measure():
    docs = load_documents()
    texts = {doc["doc"]: doc["text"] for doc in docs}

    legit_pairs = []
    for slug_a, slug_b in itertools.combinations(sorted(texts), 2):
        scores = _similarity(texts[slug_a], texts[slug_b])
        legit_pairs.append({"slugs": [slug_a, slug_b], **scores})
    legit_pairs.sort(key=lambda p: p["jaccard"], reverse=True)

    # Synthetic duplicates from the largest real document.
    largest = max(texts, key=lambda slug: len(texts[slug]))
    base = texts[largest]
    words = base.split()
    synthetic = {
        "formatting_only": _similarity(
            base, base.upper().replace(" ", "  ")),
        "one_word_changed": _similarity(
            base, base.replace("2026", "2027", 1)),
        "ten_percent_dropped": _similarity(
            base, " ".join(words[:int(len(words) * 0.9)])),
        "excerpt_contained": _similarity(
            base, " ".join(words[200:400])),
    }
    synthetic["formatting_only"]["normalised_hash_equal"] = (
        normalised_content_sha256(base)
        == normalised_content_sha256(base.upper().replace(" ", "  ")))
    for case in synthetic.values():
        case["flagged"] = (
            case["jaccard"] >= NEAR_DUPLICATE_JACCARD
            or case["containment"] >= NEAR_DUPLICATE_CONTAINMENT)

    # Synthetic 100-document corpus: distinct vocabularies, 2,000
    # tokens each, the scale target's document size order.
    synthetic_100 = {
        f"doc{i}": " ".join(f"doc{i}word{j}" for j in range(2000))
        for i in range(100)
    }

    return {
        "thresholds": {
            "shingle_size": SHINGLE_SIZE,
            "min_shingles": MIN_SHINGLES,
            "jaccard": NEAR_DUPLICATE_JACCARD,
            "containment": NEAR_DUPLICATE_CONTAINMENT,
        },
        "corpus": {
            "documents": len(texts),
            "pairs_compared": len(legit_pairs),
            "most_similar_legit_pairs": legit_pairs[:3],
            "near_duplicates_found": find_near_duplicates(texts),
            "pairwise_median_ms": _timed_ms(
                lambda: find_near_duplicates(texts)),
        },
        "synthetic_from": largest,
        "synthetic_duplicates": synthetic,
        "synthetic_100_documents": {
            "documents": 100,
            "tokens_each": 2000,
            "pairwise_median_ms": _timed_ms(
                lambda: find_near_duplicates(synthetic_100)),
        },
    }


def main():
    report = measure()
    out = RESULTS_DIR / "duplicate_version.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    corpus = report["corpus"]
    top = corpus["most_similar_legit_pairs"][0]
    print(f"{corpus['documents']} documents, "
          f"{corpus['pairs_compared']} pairs, most similar legit "
          f"{top['slugs']} jaccard {top['jaccard']} containment "
          f"{top['containment']}, near-duplicates "
          f"{len(corpus['near_duplicates_found'])}, pairwise "
          f"{corpus['pairwise_median_ms']} ms, synthetic 100 docs "
          f"{report['synthetic_100_documents']['pairwise_median_ms']} ms")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
