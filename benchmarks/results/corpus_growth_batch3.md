# Corpus growth batch 3, 20 Dec 2026

Corpus 39 -> 49 official documents, 159 -> 192 chunks at 512 tokens.
Corpus version `01a4fcea89935188` -> `8a0e26369aef1d5b`.
Total chars 265,501 -> 318,892. Manifest diff: 10 added, 39 unchanged,
0 removed, 0 changed, 0 renamed.

## New documents

Each fetched live over HTTP 200 on 20 Dec 2026 from the programme's own
or government site, extracted with the repo extractor, stored as
`.txt` plus metadata `.json` (raw HTML gitignored).

| Slug | Source | Chars | Chunks |
|---|---|---:|---:|
| canada-cgrs-masters | nserc-crsng.gc.ca | 19,537 | 12 |
| pickering | pickeringfellowship.org | 4,188 | 3 |
| isdb-scholarships | isdb.org | 1,536 | 1 |
| heinrich-boll | boell.de | 2,319 | 2 |
| finland-funding | studyinfinland.fi | 1,873 | 1 |
| beit-trust | beittrust.org.uk | 15,067 | 8 |
| mo-ibrahim | mo.ibrahim.foundation | 3,394 | 2 |
| goldwater | goldwaterscholarship.gov | 2,303 | 2 |
| truman | truman.gov | 1,512 | 1 |
| critical-language | clscholarship.org | 1,662 | 1 |

Candidates checked live and left out, honestly: Rangel and
Destination Australia (403), A*STAR Singapore, Ontario Trillium,
OPEC Fund, Friedrich Ebert, ARES Belgium, Study in Denmark, POSCO,
Canon Collins, Azrieli, AU Mwalimu Nyerere and Beijing Government
(404 at the tried URL), Payne USAID (525), Spain AECID and Honjo
Japan (read timeout), Newton Fund, Leverhulme and HEC Pakistan
(proxy errors), Global Wales and NUS Graduate Scholarships (200 but
0 chars extracted), KAUST (134 chars), grants.at (88 chars), Boren
(184 chars) and Banting Canada (781 chars, too thin), Study in
Estonia (627 chars), Saltire Scotland (generic overview page, no
programme detail), Study in Lithuania (25,474 chars but a filterable
listing page, not one programme), Study in India (generic portal
landing page) and Mitacs Globalink (53,740 chars of site-wide
navigation around the programme text). No weak source was taken to
reach the count.

## Duplicate and near-duplicate check

1,176 pairs compared at 49 documents, 0 near-duplicates. Most similar
legitimate pair is still si-pioneering-women vs sweden-si, Jaccard
0.2394, containment 0.6045, far below the 0.85 / 0.90 refusal
thresholds. The closest pair involving a batch 3 document by Jaccard
is latvia-state vs isdb-scholarships, Jaccard 0.0043, containment
0.0090; by containment it is vanier vs canada-cgrs-masters,
containment 0.0248, Jaccard 0.0017.

## Build cost

Ingestion of the 10 pages: 11.26 s wall, mostly network wait.
Manifest rebuild: 0.92 s. Incremental index build: 31.68 s wall
including model load, embedding only the 33 new chunks and reusing
159, exactly the behaviour micro 5 built.

## Eval effect, existing 68-question golden set

No new questions today; evaluation growth is its own point. The
existing set was re-run to check the new documents did not damage
old retrieval, first before the new doc aliases were added, then
again with them:

| Metric | 39 docs | 49 docs, before aliases | 49 docs, after aliases |
|---|---:|---:|---:|
| recall@3 | 1.0 | 1.0 | 1.0 |
| recall@5 | 1.0 | 1.0 | 1.0 |
| answer-only relevance | 1.0 | 1.0 | 1.0 |
| faithfulness | 1.0 | 1.0 | 1.0 |
| abstention accuracy | 1.0 | 1.0 | 1.0 |
| eligibility accuracy | 1.0 | 1.0 | 1.0 |

No dip this time either: the every-name-stem subject check added in
batch 1 held at 49 documents. Doc aliases for the 10 new documents
were added so questions naming them are owned by the doc-name gate.
Two naming limits are stated plainly: "canada" names the CGRS
Master's page while "vanier" alone still names the Vanier page, and
"language" is left unmapped because it is generic across the corpus,
so only "cls" names the Critical Language Scholarship page.

## Limitations

- One page per programme, as before; eligibility rules for the 10
  new documents are not authored yet, so their eligibility verdict
  stays unknown by design until the evaluation growth point.
- Pages are snapshots of 20 Dec 2026; deadlines and amounts on them
  age and need periodic re-verification. The Heinrich Boll page
  itself carries a technical-issue notice at the top, recorded as
  fetched, not hidden.
- The Finland page is an official funding overview, not a single
  named scholarship; it is in the corpus as the official Study in
  Finland funding page and labelled as such.
- The golden set still covers only the original documents, so the
  1.0 recall numbers say nothing about retrieval quality on the
  new 10. That measurement belongs to evaluation growth.
