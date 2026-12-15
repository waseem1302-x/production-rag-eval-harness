# PDF ingestion measurement (scale-up Step 1, micro 3)

Measured 15 Dec 2026 on this machine, Python 3.12, CPU only. Raw
numbers: `pdf_ingestion.json` beside this file, produced by
`python -m benchmarks.measure_pdf_ingestion --sample-dir <dir>
--repeats 5`. Nothing here is estimated.

## Why

Micro 2 chose pypdf from measurement
(`pdf_parser_measurement.md`). This micro wires that choice into
the production path: a source declared `"document_type": "pdf"` in
`data/sources.json` is fetched, extracted per page with pypdf
7.3.1 (now pinned in `requirements.txt`), and saved as exact PDF
bytes plus extracted text plus metadata carrying page count,
per-page char counts, the PDF SHA-256 and the parser version. The
corpus manifest then refuses a PDF document unless that metadata
checks out against the files on disk. No PDF enters the real
corpus in this micro; the sample below is ingested into a
temporary directory so the 19-document corpus, its version
`13cf2b2bdaf70059` and every eval number stay untouched until
corpus growth is its own measured step.

## Sample

The same four official PDFs as the parser measurement, re-downloaded
15 Dec 2026 and verified byte-identical by SHA-256 against the
recorded sample before ingestion (the script fails on a mismatch).
The two Chevening PDFs did not answer direct HTTP fetches that
evening (connection accepted, zero bytes, timeout at 90 s) and were
downloaded through a browser instead; the hashes prove the bytes
are the same documents either way. That fetch behaviour is exactly
why ingestion records provenance instead of assuming it.

## Results

Ingestion through `app.ingest.ingest_pdf_bytes`, median of 5 repeats
per document after one warm-up, then all four manifested together
through `app.manifest.build_manifest`.

| Document | Pages | Empty pages | Chars | Words | Median ms | p95 ms | Order probes |
|---|---:|---:|---:|---:|---:|---:|---|
| MEXT Research Students guidelines 2027 | 11 | 0 | 52,191 | 8,066 | 2,119.6 | 2,272.7 | 3/3 ordered |
| Chevening terms and conditions 2026 | 8 | 0 | 24,424 | 4,062 | 1,321.3 | 1,428.1 | 3/3 ordered |
| Chevening in Europe guidance 2026 | 8 | 0 | 10,557 | 1,545 | 901.4 | 1,896.6 | 4/4 ordered |
| Erasmus+ programme guide corrigendum 2025 | 7 | 0 | 7,214 | 1,096 | 413.9 | 581.9 | 3/3 ordered |
| **Total** | **34** | **0** | **94,386** | **14,769** | **4,756.2** | | **13/13 ordered** |

Sample manifest: 4 documents, 94,386 chars, corpus version
`9359cc6f3f7c72bb`.

## Findings

1. **No content is lost to normalisation.** Ingested word count is
   14,769, identical to the raw pypdf word count in the parser
   measurement. Char count falls from 96,385 raw to 94,386 because
   ingestion strips per-page leading and trailing whitespace,
   trailing line spaces and blank-line runs. Reading-order probes
   still pass 13/13 on the stored text.
2. **Ingestion is fast enough that it never decides anything.**
   4,756.2 ms median total is about 140 ms per page on this shared
   VM, slower per page than the parser measurement's 44.9 ms
   because ingestion also hashes, writes three files and this run
   shared the machine with the full test suite. Even at this rate,
   arithmetic on the measured per-document median puts 120
   documents of this size at roughly two to three minutes offline.
   That is arithmetic, not a capacity measurement.
3. **Failure stays loud and leaves no trace.** Corrupt, empty,
   truncated, encrypted, blank and near-empty (under 100 extracted
   chars, the scanned-PDF signature) inputs raise
   `PdfIngestionError` before any file is written, and a failed
   re-fetch leaves the previous good `.pdf`/`.txt`/`.json` trio
   byte-identical. All pinned by `tests/test_pdf_ingestion.py`.
4. **The manifest now proves PDF provenance.** A PDF document
   enters `corpus_manifest.json` only when page count and
   per-page chars reconstruct the stored text length, empty-page
   count agrees, parser name and version are recorded, and the
   PDF file on disk hashes to the recorded SHA-256. Tampered
   bytes and inconsistent metadata are rejected by test.

## Limitations

- Same four born-digital PDFs as micro 2. Scanned or image-only
  PDFs are rejected by the near-empty floor, not OCR'd; the first
  real scanned source needs its own measured step.
- Table structure is still not extracted (pypdf reads table text in
  reading order only), unchanged from the micro 2 decision.
  pdfplumber stays an optional second pass if a measured eval
  failure ever traces to table structure.
- Latency is one shared VM with other work running. It ranks the
  cost as negligible offline; it is not a throughput claim.
- Page attribution is reconstructable from `chars_per_page`
  offsets, but chunks do not carry page numbers yet. That belongs
  to the chunking step when PDF documents actually enter the
  corpus, measured against the locked eval set.
- A PDF whose text layer is present but wrong (bad OCR baked in by
  the publisher) would pass every check here. The probes catch
  reading order on known phrases, not semantic correctness.
