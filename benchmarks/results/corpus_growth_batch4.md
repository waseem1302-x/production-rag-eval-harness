# Corpus growth batch 4, 21 Dec 2026

Corpus 49 -> 59 official documents, 192 -> 256 chunks at 512 tokens.
Corpus version `8a0e26369aef1d5b` -> `d075a236a6d179e6`.
Total chars 318,892 -> 432,010. Manifest diff: 10 added, 49 unchanged,
0 removed, 0 changed, 0 renamed.

## New documents

Each fetched live over HTTP 200 on 21 Dec 2026 from the programme's own
or government site, extracted with the repo extractor, stored as
`.txt` plus metadata `.json` (raw HTML gitignored).

| Slug | Source | Chars | Chunks |
|---|---|---:|---:|
| soros | pdsoros.org | 16,397 | 9 |
| pearson-utoronto | future.utoronto.ca | 7,616 | 4 |
| msca-doctoral | marie-sklodowska-curie-actions.ec.europa.eu | 5,485 | 3 |
| zonta-earhart | zonta.org | 6,240 | 4 |
| slovak-nsp | stipendia.sk | 2,498 | 2 |
| nawa-banach | nawa.gov.pl | 1,045 | 1 |
| melbourne-research | scholarships.unimelb.edu.au | 4,917 | 3 |
| hfsp-postdoc | hfsp.org | 35,882 | 19 |
| helsinki-scholarship | helsinki.fi | 29,066 | 16 |
| owsd-phd | owsd.net | 3,972 | 3 |

Candidates checked live and left out, honestly: AAUW International
and Clarendon Oxford (403), Brunei Darussalam (401), Hong Kong
Scholarship for Excellence, KTH, Lund Global, Amsterdam Excellence,
Utrecht Excellence, Sydney Vice-Chancellor's, Edinburgh Global,
KU Leuven, Aalto, SINGA and SLB Foundation (404 at the tried URL),
Rotary scholarships (429), Romania Government (503), Hertz
Foundation and Sciences Po Emile Boutmy (read timeout), NSF GRFP,
PEO International Peace, Leiden Excellence, ANU Chancellor's, ICCR
India, GKS Korea and Schlumberger Faculty for the Future (proxy
errors), Czech Government scholarships and Jardine Foundation (200
but 0 chars extracted), EMBO Postdoctoral Fellowships (132 chars,
too thin), TWAS fellowships (1,807 chars but a deadlines listing,
not one programme), Study in Lithuania (25,474 chars but a
filterable listing page, as in batch 3), UBC international awards
(7,470 chars but a generic overview page), Aga Khan Foundation
(2,579 chars, page marked OLD and extraction runs into unrelated
site content), Commonwealth PhD (28,508 chars, real programme page
but held back this batch because OWSD was cleaner and a second
Commonwealth page risks near-duplicate confusion with the existing
Commonwealth Shared page). No weak source was taken to reach the
count.

## Duplicate and near-duplicate check

1,711 pairs compared at 59 documents, 0 near-duplicates. Most similar
legitimate pair is still si-pioneering-women vs sweden-si, Jaccard
0.2394, containment 0.6045, far below the 0.85 / 0.90 refusal
thresholds. The closest pair involving a batch 4 document is
finland-funding vs helsinki-scholarship, Jaccard 0.0020, containment
0.0313.

## Build cost

Ingestion of the 10 pages: 16.70 s wall, mostly network wait.
Manifest rebuild: 0.69 s. Incremental index build: 35.88 s wall
including model load, embedding only the 64 new chunks and reusing
192, exactly the behaviour micro 5 built.

## Eval effect, existing 68-question golden set

No new questions today; evaluation growth is its own point. The
existing set was re-run to check the new documents did not damage
old retrieval, first before the new doc aliases were added, then
again with them:

| Metric | 49 docs | 59 docs, before aliases | 59 docs, after aliases |
|---|---:|---:|---:|
| recall@3 | 1.0 | 1.0 | 1.0 |
| recall@5 | 1.0 | 1.0 | 1.0 |
| answer-only relevance | 1.0 | 1.0 | 1.0 |
| faithfulness | 1.0 | 1.0 | 1.0 |
| abstention accuracy | 1.0 | 1.0 | 1.0 |
| eligibility accuracy | 1.0 | 1.0 | 1.0 |

One recorded reason changed, honestly: CI first failed on
test_audit.py because the Chevening 2027 deadline question now
abstains with reason doc_name_mismatch instead of
missing_specific_term, since the new Zonta page carries "2027" in
the corpus. The system still abstains correctly; the test pin was
updated with the reason, not weakened.

No dip this time either: the every-name-stem subject check added in
batch 1 held at 59 documents. Doc aliases for the 10 new documents
were added so questions naming them are owned by the doc-name gate.
Two naming limits are stated plainly: "finland" still names the
Study in Finland funding overview while "helsinki" names the
University of Helsinki page, and "doctoral" and "nsp" are left
unmapped because they are generic across the corpus.

## Limitations

- One page per programme, as before; eligibility rules for the 10
  new documents are not authored yet, so their eligibility verdict
  stays unknown by design until the evaluation growth point.
- Pages are snapshots of 21 Dec 2026; deadlines and amounts on them
  age and need periodic re-verification. The Zonta page itself says
  the 2027 Amelia Earhart deadline is now closed, recorded as
  fetched, not hidden.
- The Helsinki page covers tuition fees and the scholarship
  programme together, and the HFSP page is long (35,882 chars,
  19 chunks); both are in the corpus as fetched from the official
  site and labelled as such.
- The golden set still covers only the original documents, so the
  1.0 recall numbers say nothing about retrieval quality on the
  new 10. That measurement belongs to evaluation growth.
