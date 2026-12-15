"""Measure PDF ingestion into the corpus manifest (Step 1, micro 3).

Runs the production ingestion path (app.ingest.ingest_pdf_bytes plus
app.manifest.build_manifest) over the same four official PDFs the
parser measurement used, into a temporary directory, so nothing
enters the real corpus yet. The sample PDFs are not committed;
SHA-256 pins exactly what was measured and a mismatch fails the run.

    python -m benchmarks.measure_pdf_ingestion --sample-dir /path/to/pdfs

Recorded per document: pages, empty pages, chars, words, median and
p95 ingestion latency over repeats after one warm-up, and whether
the ingested text still passes the parser measurement's reading
order probes. The four documents are then manifested together to
prove the manifest contract holds for PDFs end to end, and that
sample corpus version is recorded. Results:
benchmarks/results/pdf_ingestion.json and pdf_ingestion.md.
"""
import argparse
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path

from app.ingest import ingest_pdf_bytes
from app.manifest import build_manifest
from benchmarks.measure_pdf_parsers import SAMPLES, probe_order

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _latency(samples_ms):
    ordered = sorted(samples_ms)
    p95_index = min(len(ordered) - 1, int(round(0.95 * len(ordered))) - 1)
    return {
        "runs": len(ordered),
        "median_ms": round(statistics.median(ordered), 1),
        "p95_ms": round(ordered[max(p95_index, 0)], 1),
    }


def measure(sample_dir, repeats=5):
    sample_dir = Path(sample_dir)
    documents = {}
    sources = []
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp)
        for sample in SAMPLES:
            path = sample_dir / sample["file"]
            if not path.exists():
                raise FileNotFoundError(
                    f"sample missing: {path} (download from {sample['url']})")
            payload = path.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != sample["sha256"]:
                raise ValueError(
                    f"{sample['slug']}: sha256 {digest} does not match "
                    f"the recorded sample {sample['sha256']}")
            source = {"slug": sample["slug"], "title": sample["slug"],
                      "source_url": sample["url"], "document_type": "pdf"}
            sources.append(source)
            ingest_pdf_bytes(source, payload, raw_dir=raw_dir)  # warm-up
            samples_ms = []
            record = None
            for _ in range(repeats):
                start = time.perf_counter()
                record = ingest_pdf_bytes(source, payload, raw_dir=raw_dir)
                samples_ms.append((time.perf_counter() - start) * 1000)
            text = (raw_dir / f"{sample['slug']}.txt").read_text(
                encoding="utf-8")
            documents[sample["slug"]] = {
                "url": sample["url"],
                "pdf_bytes": record["pdf_bytes"],
                "pdf_sha256": record["pdf_sha256"],
                "page_count": record["page_count"],
                "empty_pages": record["empty_pages"],
                "chars": record["chars"],
                "words": len(text.split()),
                "parser": record["parser"],
                "parser_version": record["parser_version"],
                "probes": probe_order(text, sample["probes"]),
                "latency": _latency(samples_ms),
            }
        manifest = build_manifest(sources, raw_dir=raw_dir)
    return {
        "documents": documents,
        "totals": {
            "documents": len(documents),
            "pages": sum(d["page_count"] for d in documents.values()),
            "empty_pages": sum(d["empty_pages"] for d in documents.values()),
            "chars": sum(d["chars"] for d in documents.values()),
            "words": sum(d["words"] for d in documents.values()),
            "median_ms_total": round(sum(
                d["latency"]["median_ms"] for d in documents.values()), 1),
        },
        "sample_manifest": {
            "document_count": manifest["document_count"],
            "total_chars": manifest["total_chars"],
            "corpus_version": manifest["corpus_version"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--out", default=str(RESULTS_DIR / "pdf_ingestion.json"))
    args = parser.parse_args()

    report = measure(args.sample_dir, repeats=args.repeats)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    totals = report["totals"]
    print(f"{totals['documents']} PDFs, {totals['pages']} pages, "
          f"{totals['chars']} chars, median total "
          f"{totals['median_ms_total']} ms, sample corpus_version "
          f"{report['sample_manifest']['corpus_version']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
