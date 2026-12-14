"""PDF parser measurement tests (scale-up Step 1, micro 2).

The measurement itself needs optional parser packages and downloaded
official PDFs, so these tests cover the pure metric helpers and the
failure-mode classification with fake extractors. No parser package is
required to run them: the repo must keep working without any PDF
dependency until a parser is chosen from measured evidence.
"""
import pytest

from benchmarks.measure_pdf_parsers import (
    ParserUnavailable,
    count_bullet_lines,
    count_heading_like_lines,
    failure_modes,
    get_parser,
    latency_summary,
    probe_order,
    text_metrics,
)


def test_bullet_lines_split_inline_from_orphan_glyphs():
    text = "• Payment of tuition fees\n•\nEconomy travel\n- a dash item\nplain"
    counts = count_bullet_lines(text)
    assert counts["inline"] == 2
    assert counts["orphan"] == 1


def test_page_number_footers_are_not_bullets():
    # MEXT prints "- 1 -" footers; counting them as bullets would
    # flatter every parser equally and hide the real bullet signal.
    counts = count_bullet_lines("- 1 -\n- 12 -\n• real item")
    assert counts == {"inline": 1, "orphan": 0}


def test_heading_like_lines_count_numbered_and_caps():
    text = (
        "1. DEFINITION OF RESEARCH STUDENTS\n"
        "APPLICATION GUIDELINES\n"
        "A normal sentence about scholarships and funding.\n"
        "2. Funding additional to a scholarship\n"
    )
    assert count_heading_like_lines(text) == 3


def test_probe_order_true_when_phrases_in_order():
    text = "Background ... Eligibility criteria ... Annex A: countries"
    result = probe_order(text, ["background", "eligibility criteria", "annex a"])
    assert result == {"found": 3, "total": 3, "ordered": True}


def test_probe_order_false_when_reversed_or_missing():
    text = "Annex A comes before Background here"
    result = probe_order(text, ["background", "annex a"])
    assert result["found"] == 2
    assert result["ordered"] is False
    missing = probe_order(text, ["background", "not present phrase"])
    assert missing["found"] == 1
    assert missing["ordered"] is False


def test_probe_order_normalises_whitespace_and_case():
    text = "APPLICATION\n  GUIDELINES and then 1. Definition"
    result = probe_order(text, ["application guidelines", "1. definition"])
    assert result["ordered"] is True


def test_text_metrics_counts_pages_chars_and_empty_pages():
    metrics = text_metrics(["hello world", "", "  ", "another page here"])
    assert metrics["pages"] == 4
    assert metrics["empty_pages"] == 2
    assert metrics["words"] == 5
    assert metrics["chars"] == len("hello world\n\n  \nanother page here")


def test_latency_summary_median_and_p95():
    summary = latency_summary([10.0, 20.0, 30.0, 40.0, 100.0])
    assert summary["median_ms"] == 30.0
    assert summary["p95_ms"] >= 40.0
    assert summary["runs"] == 5


def test_latency_summary_rejects_empty():
    with pytest.raises(ValueError):
        latency_summary([])


def test_unknown_parser_is_unavailable_not_silent():
    with pytest.raises(ParserUnavailable):
        get_parser("no-such-parser")


def test_failure_modes_classify_raise_and_empty(tmp_path):
    def raising_extractor(path):
        raise RuntimeError("boom")

    results = failure_modes(raising_extractor, tmp_path)
    assert set(results) == {"corrupt", "empty", "truncated", "blank"}
    for outcome in results.values():
        assert outcome["outcome"] == "raises"
        assert outcome["error"] == "RuntimeError"

    def empty_extractor(path):
        return [""]

    results = failure_modes(empty_extractor, tmp_path)
    for outcome in results.values():
        assert outcome["outcome"] == "ok"
        assert outcome["chars"] == 0
