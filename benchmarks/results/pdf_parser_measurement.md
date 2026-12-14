# PDF parser measurement (scale-up Step 1, micro 2)

Measured 14 Dec 2026 on this machine, Python 3.12, CPU only. Raw numbers:
`pdf_parser_measurement.json` beside this file, produced by
`python -m benchmarks.measure_pdf_parsers --sample-dir <dir> --repeats 5`.
No parser is in `requirements.txt` yet; this measurement is the evidence
for choosing one. Nothing here is estimated.

## Why

The corpus is 19 HTML pages. Growing toward 100 to 150 official
documents means ingesting official guideline PDFs (MEXT, Chevening,
Erasmus publish exactly that). Before any PDF enters the corpus, the
parser choice affects chunk quality (bullets, headings, tables, reading
order), page attribution for citations, failure behaviour on damaged
files, licence compatibility with this MIT repo, and dependency weight.
Ingestion is offline, so raw speed is the least important axis.

## Sample

Four official PDFs, 34 pages total, downloaded 14 Dec 2026. The PDFs are
not committed; SHA-256 pins what was measured and the script verifies it.

| Document | Pages | Bytes | Source |
|---|---:|---:|---|
| MEXT Research Students guidelines 2027 | 11 | 416,454 | studyinjapan.go.jp |
| Chevening terms and conditions 2026 | 8 | 252,108 | chevening.org |
| Chevening in Europe guidance 2026 | 8 | 220,239 | chevening.org |
| Erasmus+ programme guide corrigendum 2025 | 7 | 526,245 | erasmus-plus.ec.europa.eu |

Full URLs and hashes are in the JSON and in `SAMPLES` in the script.

## Results

Text extraction, totals over the 4 documents. Latency is the median of
5 repeats per document after one warm-up, summed.

| Parser | Version | Chars | Words | Bullets inline / orphan | Heading-like lines | Order probes | Median total | ms/page |
|---|---|---:|---:|---:|---:|---|---:|---:|
| pypdf | 7.3.1 | 96,385 | 14,769 | 48 / 0 | 42 | 13/13 ordered | 1,525.8 ms | 44.9 |
| pdfplumber | 0.11.11 | 94,199 | 14,783 | 47 / 0 | 42 | 13/13 ordered | 5,446.6 ms | 160.2 |
| PyMuPDF | 2.2 | 96,719 | 14,769 | 0 / 48 | 42 | 13/13 ordered | 201.2 ms | 5.9 |

All three: 0 empty pages, 0 replacement characters, per-page text
returned so page attribution survives into chunking. Word counts agree
within 14 words (0.1%); char differences are whitespace handling, not
missing content. Reading-order probes (known phrases per document, in
order) pass for every parser on this sample.

Table detection, one extra pass per document:

| Parser | Tables found | Rows | Extra time, 4 docs |
|---|---:|---:|---:|
| pypdf | not supported | - | - |
| pdfplumber | 25 (21 in MEXT alone) | 90 | 5,253.8 ms |
| PyMuPDF `find_tables` | 5 (1 in MEXT) | not recorded | 30,206.5 ms |

Failure modes (corrupt bytes, empty file, PDF truncated to one third,
valid blank page):

| Parser | Corrupt | Empty | Truncated | Blank |
|---|---|---|---|---|
| pypdf | raises | raises | raises | ok, 0 chars |
| pdfplumber | raises | raises | raises | ok, 0 chars |
| PyMuPDF | raises | raises | **ok, 8 pages, 8,307 of 10,885 chars, no error** | ok, 0 chars |

Dependency weight and licence, measured from the install used here:

| Parser | Installed size | Licence |
|---|---:|---|
| pypdf | 4.2 MB | BSD-3-Clause |
| pdfplumber + pdfminer.six + Pillow | about 17 MB | MIT |
| PyMuPDF | 116 MB | AGPL-3.0 or commercial (dual) |

## Findings

1. **PyMuPDF is fastest and still the wrong default here.** 5.9 ms/page
   is 7.6x pypdf, but every bullet glyph lands on its own line (48
   orphan glyphs, 0 inline), which breaks the bullet-sentence handling
   the answer picker relies on. It silently returns partial text for a
   truncated file, which is a corpus-integrity risk: a damaged download
   would enter the corpus looking complete. Its table finder is both
   the slowest pass measured (30.2 s for 4 docs) and misses most MEXT
   tables. AGPL-or-commercial licensing sits badly in an MIT repo, and
   116 MB is the heaviest dependency by far.
2. **pdfplumber is the only real table extractor** (25 tables, 90 rows;
   MEXT eligibility and schedule tables included) and keeps bullets
   inline, but text extraction is 3.6x slower than pypdf and the table
   pass roughly doubles ingestion time again. At 120 documents of this
   size that is still only minutes offline, so the cost is dependency
   weight and complexity, not time.
3. **pypdf is sufficient for text-first ingestion**: inline bullets,
   heading lines preserved, reading order correct on probes, fails
   loudly on corrupt, empty, and truncated input, BSD licence, 4.2 MB.
   Its gap is table structure: table text is extracted in reading
   order but rows and columns are not separated.

## Decision proposed

Adopt **pypdf** as the PDF text extractor in the next micro (PDF
ingestion into the manifest), pinned in `requirements.txt` then, not
now. Do not adopt PyMuPDF. Revisit pdfplumber only if a measured eval
failure traces to table structure, as an optional second pass over
table-heavy documents, with its own before/after numbers.

## Limitations

- Four documents, all born-digital Word or Commission PDFs. Scanned or
  image-only PDFs are untested; the blank-page case shows all three
  return 0 chars there, so ingestion must fail loudly on near-empty
  extraction rather than index nothing. OCR is out of scope until a
  real scanned source is needed.
- Heading and bullet counts are line heuristics, named as such in the
  script, not layout analysis. They compare parsers on equal terms;
  they do not prove heading recovery is complete.
- Latency is one machine, small sample, medians of 5. It ranks the
  parsers; it is not a capacity number. At 100 to 150 documents every
  candidate ingests in minutes at most, so latency does not decide.
- Encrypted PDFs and multi-column layouts are not in this sample. The
  first real multi-column or encrypted source should extend the sample
  before ingestion trusts it.
