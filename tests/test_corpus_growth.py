"""Tests for Phase 2 Step 6: corpus growth (10 -> 19 documents,
31 -> 101 chunks at 512 tokens, 39 -> 50 golden questions).

The new documents are official scholarship pages only, stored as
extracted .txt (no raw HTML). The new golden questions are measured
here: q24-q31 pass, q32 is a documented miss (bullet-list merging),
and o06/o07 abstain: corpus growth first broke both (abstention
1.0 -> 0.714, measured mid-step), and Step 6 fixed them — "scholar"
joined the generic terms (o07) and a scholarship-subject focus
check was added to the answer verification (o06). Pinning the fix
with its reasons means a future regression must update these tests
deliberately, not silently.
"""
import json
import re
from pathlib import Path

import pytest

from app.answer import answer as build_answer
from app.config import CHUNKS_FILE
from app.eligibility import RULES
from app.eval import load_golden, run_eval
from app.ingest import load_sources
from app.retrieval import Retriever
from scripts.check_data_quality import check

RAW_DIR = Path("data/raw")

NEW_DOCS = {
    # slug: (source_url, expected chunks at 512 tokens)
    "gates-cambridge": ("https://www.gatescambridge.org/programme/the-scholarship/", 2),
    "rhodes": ("https://www.rhodeshouse.ox.ac.uk/scholarships/faqs/", 29),
    "knight-hennessy": ("https://knight-hennessy.stanford.edu/program-overview/funding", 2),
    "schwarzman": ("https://www.schwarzmanscholars.org/frequently-asked-questions/", 12),
    "commonwealth-shared": ("https://cscuk.fcdo.gov.uk/scholarships/commonwealth-shared-scholarships-applications/", 12),
    "rtp": ("https://www.education.gov.au/research-block-grants/research-training-program", 4),
    "marshall": ("https://marshallscholarship.org/about/", 2),
    "erasmus-mundus-org": ("https://erasmus-plus.ec.europa.eu/opportunities/organisations/cooperation-among-organisations-and-institutions/erasmus-mundus-joint-masters", 1),
    "si-pioneering-women": ("https://si.se/en/apply/scholarships/pioneeringwomeninstem/", 6),
}

OLD_DOC_CHUNKS = {
    "chevening": 1, "sweden-si": 12, "fulbright": 3, "daad": 1,
    "erasmus-mundus": 2, "eiffel": 3, "vanier": 1, "manaaki": 1,
    "hkpfs": 2, "mext": 5,
}

# Scale-up corpus growth batch 1 (18 Dec 2026): 19 -> 29 documents,
# 101 -> 131 chunks. Ten new official programme pages, each fetched
# live over HTTP 200 from the programme's own or government site.
# Growth again broke abstention mid-step (1.0 -> 0.857): the Swiss
# Excellence page's "scholarship awards" sentence passed the
# any-stem subject check for o06. The check now requires every
# name stem; see tests/test_dense_verification.py.
BATCH1_DOCS = {
    # slug: (source_url, expected chunks at 512 tokens)
    "stipendium-hungaricum": ("https://stipendiumhungaricum.hu/", 2),
    "swiss-excellence": ("https://www.sbfi.admin.ch/en/swiss-government-excellence-scholarships", 3),
    "nl-scholarship": ("https://www.studyinnl.org/finances/holland-scholarship", 3),
    "humphrey": ("https://www.humphreyfellowship.org/", 3),
    "adb-japan": ("https://www.adb.org/work-with-us/careers/japan-scholarship-program", 4),
    "world-bank-scholarships": ("https://www.worldbank.org/en/programs/scholarships", 2),
    "malaysia-mis": ("https://biasiswa.mohe.gov.my/INTER/", 1),
    "jasso": ("https://www.studyinjapan.go.jp/en/planning/scholarships/jasso-scholarships/", 5),
    "deutschlandstipendium": ("https://www.deutschlandstipendium.de/deutschlandstipendium/en/home/home_node.html", 5),
    "amgen-scholars": ("https://amgenscholars.com/", 2),
}


# Scale-up corpus growth batch 2 (19 Dec 2026): 29 -> 39 documents,
# 131 -> 159 chunks. Ten new official programme pages, each fetched
# live over HTTP 200 from the programme's own or government site.
# Candidates that returned 403/404/412/429/503, timed out, hit proxy
# errors, extracted to the wrong page section, or stated the
# programme had paused were left out; see
# benchmarks/results/corpus_growth_batch2.md.
BATCH2_DOCS = {
    # slug: (source_url, expected chunks at 512 tokens)
    "taiwan-scholarship": ("https://english.moe.gov.tw/cp-24-16833-23C09-1.html", 2),
    "mandela-rhodes": ("https://www.mandelarhodes.org/scholarship/", 1),
    "inlaks": ("https://inlaksfoundation.org/scholarships/", 4),
    "greece-iky": ("https://www.iky.gr/en/scholarships", 2),
    "latvia-state": ("https://www.viaa.gov.lv/en/latvian-state-scholarships", 1),
    "mccall-macbain": ("https://mccallmacbainscholars.org/", 2),
    "mastercard-foundation": ("https://mastercardfdn.org/all/scholars/", 8),
    "gilman": ("https://www.gilmanscholarship.org/", 2),
    "schulich-leader": ("https://www.schulichleaders.com/", 4),
    "portugal-fct": ("https://www.fct.pt/en/financiamento/programas-de-financiamento/bolsas/", 2),
}


# Scale-up corpus growth batch 3 (20 Dec 2026): 39 -> 49 documents,
# 159 -> 192 chunks. Ten new official programme pages, each fetched
# live over HTTP 200 from the programme's own or government site.
# Candidates that returned 403/404/525, timed out, hit proxy errors,
# or extracted too thin or as a generic listing were left out; see
# benchmarks/results/corpus_growth_batch3.md.
BATCH3_DOCS = {
    # slug: (source_url, expected chunks at 512 tokens)
    "canada-cgrs-masters": ("https://www.nserc-crsng.gc.ca/students-etudiants/pg-cs/cgsm-bescm_eng.asp", 12),
    "pickering": ("https://pickeringfellowship.org/", 3),
    "isdb-scholarships": ("https://www.isdb.org/scholarships", 1),
    "heinrich-boll": ("https://www.boell.de/en/foundation/scholarships", 2),
    "finland-funding": ("https://www.studyinfinland.fi/scholarships", 1),
    "beit-trust": ("https://beittrust.org.uk/scholarships/", 8),
    "mo-ibrahim": ("https://mo.ibrahim.foundation/fellowships", 2),
    "goldwater": ("https://goldwaterscholarship.gov/", 2),
    "truman": ("https://www.truman.gov/", 1),
    "critical-language": ("https://clscholarship.org/", 1),
}

# Scale-up corpus growth batch 4 (21 Dec 2026): 49 -> 59 documents,
# 192 -> 256 chunks. Ten new official programme pages, each fetched
# live over HTTP 200 from the programme's own or government site.
# Candidates that returned 401/403/404/429/503, timed out, hit proxy
# errors, or extracted too thin, generic, or as a listing were left
# out; see benchmarks/results/corpus_growth_batch4.md.
BATCH4_DOCS = {
    # slug: (source_url, expected chunks at 512 tokens)
    "soros": ("https://www.pdsoros.org/apply", 9),
    "pearson-utoronto": ("https://future.utoronto.ca/pearson-scholarship/", 4),
    "msca-doctoral": ("https://marie-sklodowska-curie-actions.ec.europa.eu/actions/doctoral-networks", 3),
    "zonta-earhart": ("https://www.zonta.org/Web/Web/Programs/Education/Amelia_Earhart_Fellowship.aspx", 4),
    "slovak-nsp": ("https://www.stipendia.sk/en/", 2),
    "nawa-banach": ("https://nawa.gov.pl/en/students/foreign-students/the-banach-scholarship-programme", 1),
    "melbourne-research": ("https://scholarships.unimelb.edu.au/awards/melbourne-research-scholarship", 3),
    "hfsp-postdoc": ("https://www.hfsp.org/funding/hfsp-funding/postdoctoral-fellowships", 19),
    "helsinki-scholarship": ("https://www.helsinki.fi/en/admissions-and-education/apply-bachelors-and-masters-programmes/tuition-fees-and-scholarship-programme", 16),
    "owsd-phd": ("https://owsd.net/career-development/phd-fellowship", 3),
}

# Same patterns as the pre-commit secret scan. Only counts are ever
# reported — a match must never be printed or stored.
SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_-]{10,}"),
    re.compile(r"ghp_[0-9A-Za-z]{20,}"),
    re.compile(r"github_pat_[0-9A-Za-z_]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


def _chunks():
    return [json.loads(line) for line in CHUNKS_FILE.read_text().splitlines()
            if line.strip()]


def _golden_by_id():
    return {q["id"]: q for q in load_golden()}


@pytest.fixture(scope="module")
def retriever():
    chunks = _chunks()
    assert chunks, "run scripts.build_index before tests"
    return Retriever(chunks)


# --- corpus size and sources ----------------------------------------------

def test_corpus_size_as_claimed():
    chunks = _chunks()
    by_doc: dict[str, int] = {}
    for c in chunks:
        by_doc[c["doc"]] = by_doc.get(c["doc"], 0) + 1
    assert len(by_doc) == 59
    assert len(chunks) == 256
    for slug, expected in {**OLD_DOC_CHUNKS, **{s: n for s, (_, n) in NEW_DOCS.items()}, **{s: n for s, (_, n) in BATCH1_DOCS.items()}, **{s: n for s, (_, n) in BATCH2_DOCS.items()}, **{s: n for s, (_, n) in BATCH3_DOCS.items()}, **{s: n for s, (_, n) in BATCH4_DOCS.items()}}.items():
        assert by_doc[slug] == expected, (slug, by_doc.get(slug))


def test_new_sources_recorded_with_url_and_fetch_date():
    sources = {s["slug"]: s for s in load_sources()}
    assert len(sources) == 59
    for slug, (url, _n) in NEW_DOCS.items():
        assert sources[slug]["source_url"] == url, slug
        assert sources[slug]["fetched_at"] == "2026-11-18", slug
    for slug, (url, _n) in BATCH1_DOCS.items():
        assert sources[slug]["source_url"] == url, slug
        assert sources[slug]["fetched_at"] == "2026-12-18", slug
        assert sources[slug]["reverified_at"] == "2026-12-18", slug
    for slug, (url, _n) in BATCH2_DOCS.items():
        assert sources[slug]["source_url"] == url, slug
        assert sources[slug]["fetched_at"] == "2026-12-19", slug
        assert sources[slug]["reverified_at"] == "2026-12-19", slug
    for slug, (url, _n) in BATCH3_DOCS.items():
        assert sources[slug]["source_url"] == url, slug
        assert sources[slug]["fetched_at"] == "2026-12-20", slug
        assert sources[slug]["reverified_at"] == "2026-12-20", slug
    for slug, (url, _n) in BATCH4_DOCS.items():
        assert sources[slug]["source_url"] == url, slug
        assert sources[slug]["fetched_at"] == "2026-12-21", slug
        assert sources[slug]["reverified_at"] == "2026-12-21", slug


def test_no_raw_html_in_corpus():
    assert list(RAW_DIR.glob("*.html")) == []
    for slug in {**NEW_DOCS, **BATCH1_DOCS, **BATCH2_DOCS, **BATCH3_DOCS, **BATCH4_DOCS}:
        assert (RAW_DIR / f"{slug}.txt").is_file()
        assert (RAW_DIR / f"{slug}.json").is_file()


def test_no_secret_pattern_in_new_text_files():
    """Grep-count scan only: 0 matches required, values never printed."""
    counts = {}
    for slug in {**NEW_DOCS, **BATCH1_DOCS, **BATCH2_DOCS, **BATCH3_DOCS, **BATCH4_DOCS}:
        text = (RAW_DIR / f"{slug}.txt").read_text()
        counts[slug] = sum(len(p.findall(text)) for p in SECRET_PATTERNS)
    assert counts == {slug: 0 for slug in {**NEW_DOCS, **BATCH1_DOCS, **BATCH2_DOCS, **BATCH3_DOCS, **BATCH4_DOCS}}, counts


# --- new documents are retrievable ----------------------------------------

def test_new_documents_retrievable(retriever):
    golden = _golden_by_id()
    for qid in ("q24", "q25", "q26", "q27", "q28", "q29", "q30", "q31", "q32"):
        q = golden[qid]
        retrieved = retriever.search(q["question"], top_k=5)
        docs = [c["doc"] for c in retrieved]
        assert q["expected_doc"] in docs, (qid, docs)


def test_new_documents_have_eligibility_rules():
    """Step 4 authors rules for the 9 Step 6 documents where the
    corpus states one: 8 docs gain a rule (levels, citizenship, or
    both); Schwarzman gains none, because its FAQ states neither
    the funded degree level nor a citizenship rule, so its verdict
    stays unknown by design."""
    expected = {
        "gates-cambridge": ({"masters", "phd"}, "foreign"),
        "rhodes": ({"masters", "phd"}, None),
        "knight-hennessy": ({"masters", "phd"}, None),
        "schwarzman": (None, None),
        "commonwealth-shared": ({"masters"}, "list"),
        "rtp": ({"masters", "phd"}, "any"),
        "marshall": ({"masters", "phd"}, "list"),
        "erasmus-mundus-org": ({"masters"}, "any"),
        "si-pioneering-women": ({"masters"}, "list"),
    }
    for slug, (levels, mode) in expected.items():
        rule = RULES.get(slug)
        assert rule is not None, slug
        assert rule["levels"] == levels, slug
        assert (rule["citizenship"] or {}).get("mode") == mode, slug


# --- new golden questions ---------------------------------------------------

def test_new_golden_questions_pass(retriever):
    result = run_eval(retriever, load_golden())
    rows = {r["id"]: r for r in result["per_question"]}
    for qid in ("q24", "q25", "q26", "q27", "q28", "q29", "q30", "q31", "q32"):
        assert rows[qid]["answer_only_relevant"] is True, qid
    # q32 was a documented miss until the Phase 2 improvement
    # (IDF sentence scoring) fixed it: the "SEK 12,000" sentence
    # is in the top retrieved chunk (si-pioneering-women-1) and is
    # now picked first, because the rare "monthly" / "allowance"
    # stems outweigh the ubiquitous doc-name stems.
    q32 = rows["q32"]
    assert q32["found"] is True
    assert "sek 12,000" in q32["answer"].lower()
    retrieved = retriever.search(
        _golden_by_id()["q32"]["question"], top_k=5)
    assert retrieved[0]["chunk_id"] == "si-pioneering-women-1"
    assert "SEK 12,000" in retrieved[0]["text"]


def test_new_out_of_corpus_questions_abstain_with_reasons(retriever):
    """o06 (Australia Awards deadline — the scholarship is not in
    the corpus: the phrase "Australia Awards" appears nowhere in
    it) and o07 (KHS acceptance rate — the fact is not on the
    fetched page: "acceptance" appears nowhere in the corpus) both
    ABSTAIN. Mid-step, corpus growth broke both (abstention 1.0 ->
    0.714, 5/7): the grown corpus gave the lexical gates other
    scholarships' deadline and rate-adjacent sentences to quote,
    and the doc-name gate only fires when a known document is
    named. Step 6 fixed them two ways: o06 is refused by the
    scholarship-subject focus check in `verify_answer_relevance`
    (the picked SI + Commonwealth sentences never name Australia
    Awards), and o07 by the specific-term gate, which no longer
    counts "scholar" as a specific term (every KHS sentence
    contains "scholars", so the gate used to pass on that word
    alone; its only specific terms are now "acceptance" and "rate",
    neither in any picked sentence).
    """
    golden = _golden_by_id()
    expected_reasons = {
        "o06": "unanswered_scholarship_subject",
        "o07": "missing_specific_term",
    }
    for qid, reason in expected_reasons.items():
        retrieved = retriever.search(golden[qid]["question"], top_k=5)
        result = build_answer(golden[qid]["question"], retrieved)
        assert result["found"] is False, qid
        assert result["answer"] == "Not found in the corpus.", qid
        assert result["abstention_reason"] == reason, (qid, result)
        assert result["citations"] == [], qid
    result = run_eval(retriever, load_golden())
    assert result["abstention_accuracy"] == 1.0
    assert result["n_out_of_corpus"] == 7


# --- data-quality checker limitation ---------------------------------------

def test_stipend_flag_currency_gap_is_fixed():
    """Phase 2, Step 7: the Step 6 limitation is FIXED, not just
    pinned. The checker used to flag Rhodes, Commonwealth Shared
    and SI Pioneering 'missing stipend' even though all three pages
    state an amount — its MONEY_RE matched €/$ only, not £/SEK —
    and Gates Cambridge was the same gap in the other direction:
    NOT flagged, because the page's "US$210m" founding donation
    matched the pattern, while its real stipend (£23,152) is in
    pounds. RTP was flagged although it states the rates as
    "($) 35,550" (sign detached from digits), and Sweden SI and
    MEXT were flagged although they state SEK 12,000/month and
    ¥117,000–¥242,000/month. The pattern now matches £/SEK/¥ and
    detached "($)", so none of the six is flagged — and Gates is
    still not flagged, now also because its £23,152 stipend
    matches. This test replaces the Step 6 pin of the limitation;
    the history is in tests/test_reverification.py.
    """
    report = check(_chunks(), load_sources())
    missing = report["missing_fields"]
    assert "stipend" not in missing.get("rhodes", [])
    assert "stipend" not in missing.get("commonwealth-shared", [])
    assert "stipend" not in missing.get("si-pioneering-women", [])
    assert "stipend" not in missing.get("gates-cambridge", [])
    assert "stipend" not in missing.get("rtp", [])
    assert "stipend" not in missing.get("sweden-si", [])
    assert "stipend" not in missing.get("mext", [])
    assert "£21,060" in (RAW_DIR / "rhodes.txt").read_text()
    assert "£1,712" in (RAW_DIR / "commonwealth-shared.txt").read_text()
    assert "SEK 12,000" in (RAW_DIR / "si-pioneering-women.txt").read_text()
    assert "£23,152" in (RAW_DIR / "gates-cambridge.txt").read_text()
    assert "US$210m" in (RAW_DIR / "gates-cambridge.txt").read_text()
    assert "35,550" in (RAW_DIR / "rtp.txt").read_text()
