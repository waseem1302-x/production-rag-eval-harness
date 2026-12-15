"""PDF ingestion tests (scale-up Step 1, micro 3).

pypdf was chosen from measurement, not preference
(benchmarks/results/pdf_parser_measurement.md). These tests pin the
integrity contract that choice was for: a corrupt, truncated, blank
or scanned PDF fails loudly and writes nothing, a failed re-fetch
never overwrites a good earlier ingest, and a PDF document enters
the corpus manifest only when its metadata proves page count,
per-page chars, parser and the exact PDF bytes on disk.
"""
import hashlib
import json

import pytest

from app.ingest import (
    MIN_PDF_TEXT_CHARS,
    PdfIngestionError,
    extract_pdf_pages,
    fetch_one,
    ingest_pdf_bytes,
)
from app.manifest import ManifestError, build_manifest
from benchmarks.measure_pdf_parsers import BLANK_PDF

PAGE_ONE = ("Application guidelines for the research scholarship. "
            "Applicants must hold a bachelor degree or equivalent.")
PAGE_TWO = ("The deadline for submission is 1 February. "
            "Late applications will not be considered by the board.")


def make_pdf(pages: list[str]) -> bytes:
    """Minimal valid multi-page PDF with real text, hand-built so the
    fixture needs no extra dependency and pypdf reads exactly the
    strings given, one Tj line per page."""
    objects: list[bytes] = []
    page_ids = [4 + 2 * i for i in range(len(pages))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] "
                   f"/Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 "
                   b"/BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        content_id = page_ids[i] + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode())
        escaped = text.replace("\\", "\\\\").replace("(", "\\(") \
                      .replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
        objects.append(b"<< /Length " + str(len(stream)).encode()
                       + b" >>\nstream\n" + stream + b"\nendstream")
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
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n").encode()
    return bytes(out)


def _source(slug="guide", **overrides):
    source = {"slug": slug, "title": f"{slug} title",
              "source_url": f"https://example.org/{slug}.pdf",
              "document_type": "pdf"}
    source.update(overrides)
    return source


def test_extract_preserves_page_order_and_boundaries():
    pages = extract_pdf_pages(make_pdf([PAGE_ONE, PAGE_TWO]))
    assert pages == [PAGE_ONE, PAGE_TWO]


def test_ingest_writes_pdf_text_and_metadata(tmp_path):
    payload = make_pdf([PAGE_ONE, PAGE_TWO])
    record = ingest_pdf_bytes(_source(), payload, raw_dir=tmp_path)
    assert record["page_count"] == 2
    assert record["empty_pages"] == 0
    assert record["chars_per_page"] == [len(PAGE_ONE), len(PAGE_TWO)]
    assert record["chars"] == len(PAGE_ONE) + len(PAGE_TWO) + 2
    assert record["pdf_sha256"] == hashlib.sha256(payload).hexdigest()
    assert record["parser"] == "pypdf" and record["parser_version"]
    assert (tmp_path / "guide.pdf").read_bytes() == payload
    assert (tmp_path / "guide.txt").read_text(
        encoding="utf-8") == PAGE_ONE + "\n\n" + PAGE_TWO
    assert json.loads((tmp_path / "guide.json").read_text()) == record


def test_pdf_document_enters_manifest_with_provenance(tmp_path):
    payload = make_pdf([PAGE_ONE, PAGE_TWO])
    ingest_pdf_bytes(_source(), payload, raw_dir=tmp_path)
    manifest = build_manifest([_source()], raw_dir=tmp_path)
    doc = manifest["documents"][0]
    assert doc["document_type"] == "pdf"
    assert doc["page_count"] == 2
    assert doc["chars_per_page"] == [len(PAGE_ONE), len(PAGE_TWO)]
    assert doc["pdf_sha256"] == hashlib.sha256(payload).hexdigest()
    assert doc["pdf_bytes"] == len(payload)
    assert doc["parser"] == "pypdf"


@pytest.mark.parametrize("payload,match", [
    (b"not a pdf at all" * 20, "does not start with %PDF-"),
    (b"", "does not start with %PDF-"),
    (BLANK_PDF, "near-empty"),
    (make_pdf(["Short."]), "near-empty"),
])
def test_bad_pdfs_fail_loudly_and_write_nothing(tmp_path, payload, match):
    with pytest.raises(PdfIngestionError, match=match):
        ingest_pdf_bytes(_source(), payload, raw_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_truncated_pdf_fails_loudly(tmp_path):
    payload = make_pdf([PAGE_ONE, PAGE_TWO])
    truncated = payload[: len(payload) // 2]
    with pytest.raises(PdfIngestionError):
        ingest_pdf_bytes(_source(), truncated, raw_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_failed_reingest_keeps_good_files(tmp_path):
    payload = make_pdf([PAGE_ONE, PAGE_TWO])
    ingest_pdf_bytes(_source(), payload, raw_dir=tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(PdfIngestionError):
        ingest_pdf_bytes(_source(), b"garbage", raw_dir=tmp_path)
    after = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert after == before


def test_near_empty_floor_is_the_documented_one():
    assert MIN_PDF_TEXT_CHARS == 100
    just_over = "word " * 30  # 150 chars, one page
    assert extract_pdf_pages(make_pdf([just_over.strip()]))


def test_manifest_rejects_pdf_without_ingestion_metadata(tmp_path):
    (tmp_path / "guide.txt").write_text(PAGE_ONE, encoding="utf-8")
    with pytest.raises(ManifestError, match="page_count"):
        build_manifest([_source()], raw_dir=tmp_path)


def test_manifest_rejects_tampered_pdf_bytes(tmp_path):
    payload = make_pdf([PAGE_ONE, PAGE_TWO])
    ingest_pdf_bytes(_source(), payload, raw_dir=tmp_path)
    (tmp_path / "guide.pdf").write_bytes(payload + b"% tampered\n")
    with pytest.raises(ManifestError, match="pdf_sha256 does not match"):
        build_manifest([_source()], raw_dir=tmp_path)


def test_manifest_rejects_inconsistent_chars_per_page(tmp_path):
    payload = make_pdf([PAGE_ONE, PAGE_TWO])
    record = ingest_pdf_bytes(_source(), payload, raw_dir=tmp_path)
    record["chars_per_page"] = [1, 1]
    (tmp_path / "guide.json").write_text(json.dumps(record))
    with pytest.raises(ManifestError, match="does not reconstruct"):
        build_manifest([_source()], raw_dir=tmp_path)


def test_manifest_rejects_unknown_document_type(tmp_path):
    (tmp_path / "guide.txt").write_text(PAGE_ONE, encoding="utf-8")
    with pytest.raises(ManifestError, match="unknown document_type"):
        build_manifest([_source(document_type="docx")], raw_dir=tmp_path)


def test_fetch_one_unknown_type_writes_nothing(tmp_path):
    record = fetch_one(_source(document_type="docx"), raw_dir=tmp_path)
    assert "unknown document_type" in record["error"]
    assert list(tmp_path.iterdir()) == []


def test_ingestion_measurement_rejects_missing_sample(tmp_path):
    from benchmarks.measure_pdf_ingestion import measure

    with pytest.raises(FileNotFoundError, match="sample missing"):
        measure(tmp_path)


def test_encrypted_pdf_fails_loudly():
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.append(io.BytesIO(make_pdf([PAGE_ONE, PAGE_TWO])))
    writer.encrypt("secret")
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(PdfIngestionError, match="encrypted"):
        extract_pdf_pages(buffer.getvalue())


def test_fetch_one_pdf_success_and_failure_touch(tmp_path, monkeypatch):
    import app.ingest as ingest

    payload = make_pdf([PAGE_ONE, PAGE_TWO])

    class FakeResponse:
        status_code = 200
        content = payload
        text = ""

    monkeypatch.setattr(ingest.requests, "get",
                        lambda *a, **k: FakeResponse())
    record = fetch_one(_source(), raw_dir=tmp_path)
    assert record["page_count"] == 2
    assert (tmp_path / "guide.pdf").read_bytes() == payload

    class BlockedResponse:
        status_code = 403
        content = b"blocked"
        text = "blocked"

    monkeypatch.setattr(ingest.requests, "get",
                        lambda *a, **k: BlockedResponse())
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    record = fetch_one(_source(), raw_dir=tmp_path)
    assert record["error"] == "HTTP 403"
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
