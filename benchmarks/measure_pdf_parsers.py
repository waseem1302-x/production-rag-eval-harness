"""Measure PDF parsers on a small official sample before choosing one.

Scale-up Step 1, micro 2. The corpus grows from 19 HTML pages toward
100 to 150 official documents, and many official scholarship sources
publish guidelines as PDFs. No PDF parser is in requirements.txt yet:
this script measures the candidates first so the choice is evidence,
not preference.

Candidates: pypdf, pdfplumber (pdfminer.six), PyMuPDF. They are
optional imports; install them only to run this measurement:

    pip install pypdf pdfplumber PyMuPDF
    python -m benchmarks.measure_pdf_parsers --sample-dir /path/to/pdfs

The sample PDFs are NOT committed (official documents, re-downloadable
from the URLs in SAMPLES; SHA-256 pins exactly what was measured).
Measured per parser and document: pages, chars, words, empty pages,
heading-like lines, bullet lines (inline vs orphan glyph, which
matters for sentence picking), native table detection, reading-order
probes (known phrases that must appear in order), extraction latency
(median and p95 over repeats, after warm-up), and failure modes on
corrupt, empty, truncated, and blank inputs. A parser that silently
returns partial text for a truncated file is a corpus-integrity risk,
so that outcome is recorded, not hidden.

Results: benchmarks/results/pdf_parser_measurement.json and the
human-readable summary in pdf_parser_measurement.md beside it.
"""
import argparse
import hashlib
import json
import re
import statistics
import time
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Official sample, downloaded 14 Dec 2026. Filenames are the local
# names the measurement expects inside --sample-dir.
SAMPLES = [
    {
        "slug": "mext-research-2027",
        "file": "mext-research-2027.pdf",
        "url": "https://www.studyinjapan.go.jp/en/_mt/2026/04/01-2027_Research_Guidelines_E.pdf",
        "sha256": "41121b625bd81fafb422d3fad5dac97105fb7a4bdb9b3029a277428a63f94fde",
        "probes": [
            "application guidelines",
            "1. definition of",
            "3. qualifications and conditions",
        ],
    },
    {
        "slug": "chevening-terms-2026",
        "file": "chevening-terms-2026.pdf",
        "url": "https://www.chevening.org/wp-content/uploads/2026/08/Terms-Conditions-Scholarships_-August-2026-1.pdf",
        "sha256": "86e3f1767e526c931998bcb5b7157b031d0355ff74e960e1fa9a015763d700b3",
        "probes": [
            "terms and conditions for chevening scholarships",
            "1. the value of a scholarship",
            "2. funding additional",
        ],
    },
    {
        "slug": "chevening-europe-2026",
        "file": "chevening-europe-2026.pdf",
        "url": "https://www.chevening.org/wp-content/uploads/2026/06/Chevening-in-Europe-guidance-for-participating-universities-edited.pdf",
        "sha256": "211a569df60468501ce08861590c045429ea9786f8ebf09c21a34e5b8cb854f2",
        "probes": [
            "chevening in europe 2026",
            "background",
            "eligibility criteria",
            "annex a",
        ],
    },
    {
        "slug": "erasmus-corrigendum-2025",
        "file": "erasmus-corrigendum-2025.pdf",
        "url": "https://erasmus-plus.ec.europa.eu/sites/default/files/2025-01/Corrigendum-1-2025-Programme-Guide-en.pdf",
        "sha256": "e902ca8bd8a53fb2983751a6cb74d4adbfa71bf333dbe554bb558b8e38090b79",
        "probes": [
            "corrigendum to the 2025 erasmus+",
            "validity",
            "objectives of the action",
        ],
    },
]

BULLET_GLYPHS = "•·▪◦"
NUMBERED_HEADING = re.compile(r"^\d+[\.\)]\s+\S")


class ParserUnavailable(RuntimeError):
    """Raised when a candidate parser is not installed or unknown."""


def count_bullet_lines(text):
    """Bullet items kept inline vs glyph orphaned on its own line."""
    inline = orphan = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if re.fullmatch(r"-\s*\d+\s*-", line):
            continue  # page-number footer, not a bullet
        if line in BULLET_GLYPHS:
            orphan += 1
        elif line[0] in BULLET_GLYPHS and len(line) > 1:
            inline += 1
        elif re.match(r"^[-–*]\s+\S", line):
            inline += 1
    return {"inline": inline, "orphan": orphan}


def count_heading_like_lines(text):
    """Numbered headings plus short all-caps lines. Heuristic, named as such."""
    count = 0
    for raw in text.splitlines():
        line = raw.strip()
        if len(line) < 4 or len(line) > 110:
            continue
        if NUMBERED_HEADING.match(line):
            count += 1
        elif line == line.upper() and any(c.isalpha() for c in line):
            count += 1
    return count


def _normalise(text):
    return re.sub(r"\s+", " ", text.lower())


def probe_order(text, phrases):
    """Known phrases must all be found, in the given order."""
    haystack = _normalise(text)
    positions = [haystack.find(_normalise(p)) for p in phrases]
    found = sum(1 for pos in positions if pos >= 0)
    ordered = found == len(phrases) and positions == sorted(positions)
    return {"found": found, "total": len(phrases), "ordered": ordered}


def text_metrics(pages):
    text = "\n".join(pages)
    return {
        "pages": len(pages),
        "empty_pages": sum(1 for page in pages if not page.strip()),
        "chars": len(text),
        "words": len(text.split()),
        "heading_like_lines": count_heading_like_lines(text),
        "bullet_lines": count_bullet_lines(text),
        "replacement_chars": text.count("�"),
    }


def latency_summary(samples_ms):
    if not samples_ms:
        raise ValueError("latency_summary needs at least one sample")
    ordered = sorted(samples_ms)
    p95_index = min(len(ordered) - 1, int(round(0.95 * len(ordered))) - 1)
    return {
        "runs": len(ordered),
        "median_ms": round(statistics.median(ordered), 1),
        "p95_ms": round(ordered[max(p95_index, 0)], 1),
        "min_ms": round(ordered[0], 1),
    }


# --- Parser adapters: each returns per-page text, so page attribution
# --- survives into chunking whichever parser is chosen.

def _pypdf_pages(path):
    from pypdf import PdfReader

    return [page.extract_text() or "" for page in PdfReader(str(path)).pages]


def _pdfplumber_pages(path):
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return [page.extract_text() or "" for page in pdf.pages]


def _pymupdf_pages(path):
    import pymupdf

    with pymupdf.open(path) as doc:
        return [page.get_text() for page in doc]


def _pdfplumber_tables(path):
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        per_page = [page.extract_tables() or [] for page in pdf.pages]
    return {
        "tables": sum(len(tables) for tables in per_page),
        "rows": sum(len(table) for tables in per_page for table in tables),
    }


def _pymupdf_tables(path):
    import pymupdf

    tables = 0
    with pymupdf.open(path) as doc:
        for page in doc:
            tables += len(page.find_tables().tables)
    return {"tables": tables, "rows": None}


PARSERS = {
    "pypdf": {"extract": _pypdf_pages, "tables": None, "package": "pypdf"},
    "pdfplumber": {
        "extract": _pdfplumber_pages,
        "tables": _pdfplumber_tables,
        "package": "pdfplumber",
    },
    "pymupdf": {
        "extract": _pymupdf_pages,
        "tables": _pymupdf_tables,
        "package": "PyMuPDF",
    },
}


def get_parser(name):
    if name not in PARSERS:
        raise ParserUnavailable(f"unknown parser: {name}")
    return PARSERS[name]


def parser_version(name):
    from importlib import metadata

    try:
        return metadata.version(get_parser(name)["package"])
    except metadata.PackageNotFoundError as exc:
        raise ParserUnavailable(
            f"{name} is not installed; pip install {get_parser(name)['package']}"
        ) from exc


def _blank_pdf_bytes():
    """Minimal valid one-page blank PDF, hand-built with a real xref
    table so failure modes need no parser package to construct and no
    parser is failed for a malformed fixture."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


BLANK_PDF = _blank_pdf_bytes()


def failure_modes(extract, work_dir, truncated_source=None):
    """Corrupt, empty, truncated, and blank inputs, classified honestly."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    truncated = b""
    if truncated_source is not None:
        data = Path(truncated_source).read_bytes()
        truncated = data[: len(data) // 3]
    cases = {
        "corrupt": b"not a pdf at all" * 20,
        "empty": b"",
        "truncated": truncated,
        "blank": BLANK_PDF,
    }
    results = {}
    for label, payload in cases.items():
        path = work_dir / f"failure-{label}.pdf"
        path.write_bytes(payload)
        try:
            pages = extract(path)
            results[label] = {
                "outcome": "ok",
                "pages": len(pages),
                "chars": sum(len(page) for page in pages),
            }
        except Exception as exc:  # classification is the point here
            results[label] = {"outcome": "raises", "error": type(exc).__name__}
    return results


def measure(sample_dir, repeats=5):
    sample_dir = Path(sample_dir)
    report = {"sample": [], "parsers": {}}
    for sample in SAMPLES:
        path = sample_dir / sample["file"]
        if not path.exists():
            raise FileNotFoundError(
                f"sample missing: {path} (download from {sample['url']})"
            )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        report["sample"].append(
            {
                "slug": sample["slug"],
                "url": sample["url"],
                "bytes": path.stat().st_size,
                "sha256": digest,
                "sha256_matches_recorded": digest == sample["sha256"],
            }
        )

    for name in PARSERS:
        parser = get_parser(name)
        version = parser_version(name)
        per_doc = {}
        for sample in SAMPLES:
            path = sample_dir / sample["file"]
            parser["extract"](path)  # warm-up, untimed
            samples_ms = []
            pages = []
            for _ in range(repeats):
                start = time.perf_counter()
                pages = parser["extract"](path)
                samples_ms.append((time.perf_counter() - start) * 1000)
            entry = text_metrics(pages)
            entry["probes"] = probe_order("\n".join(pages), sample["probes"])
            entry["latency"] = latency_summary(samples_ms)
            if parser["tables"] is None:
                entry["tables"] = {"supported": False}
            else:
                start = time.perf_counter()
                tables = parser["tables"](path)
                tables["supported"] = True
                tables["ms"] = round((time.perf_counter() - start) * 1000, 1)
                entry["tables"] = tables
            per_doc[sample["slug"]] = entry
        report["parsers"][name] = {
            "version": version,
            "documents": per_doc,
            "failure_modes": failure_modes(
                parser["extract"],
                sample_dir / ".failure-modes",
                truncated_source=sample_dir / SAMPLES[2]["file"],
            ),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--out", default=str(RESULTS_DIR / "pdf_parser_measurement.json")
    )
    args = parser.parse_args()

    report = measure(args.sample_dir, repeats=args.repeats)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    for name, data in report["parsers"].items():
        docs = data["documents"].values()
        print(
            f"{name} {data['version']}: "
            f"{sum(d['chars'] for d in docs)} chars, "
            f"{sum(d['words'] for d in docs)} words, "
            f"median latency per doc "
            f"{[d['latency']['median_ms'] for d in docs]} ms"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
