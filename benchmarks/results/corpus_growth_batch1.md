# Corpus growth batch 1, 18 Dec 2026

Corpus 19 -> 29 official documents, 101 -> 131 chunks at 512 tokens.
Corpus version `13cf2b2bdaf70059` -> `4be19daa360d5794`.
Total chars 174,447 -> 219,918. Manifest diff: 10 added, 19 unchanged,
0 removed, 0 changed, 0 renamed.

## New documents

Each fetched live over HTTP 200 on 18 Dec 2026 from the programme's own
or government site, extracted with the repo extractor, stored as
`.txt` plus metadata `.json` (raw HTML gitignored).

| Slug | Source | Chars | Chunks |
|---|---|---:|---:|
| stipendium-hungaricum | stipendiumhungaricum.hu | 3,616 | 2 |
| swiss-excellence | sbfi.admin.ch | 4,523 | 3 |
| nl-scholarship | studyinnl.org | 4,316 | 3 |
| humphrey | humphreyfellowship.org | 4,391 | 3 |
| adb-japan | adb.org | 6,159 | 4 |
| world-bank-scholarships | worldbank.org | 3,231 | 2 |
| malaysia-mis | biasiswa.mohe.gov.my | 1,095 | 1 |
| jasso | studyinjapan.go.jp | 8,256 | 5 |
| deutschlandstipendium | deutschlandstipendium.de | 7,785 | 5 |
| amgen-scholars | amgenscholars.com | 2,099 | 2 |

Candidates checked live and left out, honestly: Australia Awards
(direct fetch timed out twice), Turkiye Burslari and GKS Korea
(proxy errors), CSC China (HTTP 412), GREAT Scholarships and
Cambridge Trust (403), SINGA, Ireland GOI, ETH Excellence, EPFL
Excellence, Imperial President's PhD, VLIR-UOS, OeAD and Taiwan ICDF
(404 at the tried URL), Rotary Peace (429), Banting (page states the
programme no longer accepts applications). No weak source was taken
to reach the count.

## Duplicate and near-duplicate check

406 pairs compared at 29 documents, 0 near-duplicates. Most similar
legitimate pair is still si-pioneering-women vs sweden-si, Jaccard
0.2394, containment 0.6045, far below the 0.85 / 0.90 refusal
thresholds. The closest pair involving a batch 1 document is jasso
vs mext, Jaccard 0.0063, containment 0.0128.

## Build cost

Ingestion of the 10 pages: 20.18 s wall, mostly network wait.
Manifest rebuild: 0.84 s. Incremental index build: 33.31 s wall
including model load, embedding only the 30 new chunks and reusing
101, exactly the behaviour micro 5 built.

## Eval effect, existing 68-question golden set

No new questions today; evaluation growth is its own point. The
existing set was re-run to check the new documents did not damage
old retrieval:

| Metric | 19 docs | 29 docs, before gate fix | 29 docs, after gate fix |
|---|---:|---:|---:|
| recall@3 | 1.0 | 1.0 | 1.0 |
| recall@5 | 1.0 | 1.0 | 1.0 |
| answer-only relevance | 1.0 | 1.0 | 1.0 |
| faithfulness | 1.0 | 1.0 | 1.0 |
| abstention accuracy | 1.0 | 0.857 | 1.0 |
| eligibility accuracy | 1.0 | 1.0 | 1.0 |

The abstention dip is real and recorded, not hidden: o06 asks the
Australia Awards deadline, a scholarship still not in the corpus.
The new Swiss Excellence page contains the sentence about decisions
regarding "the scholarship awards", and the unknown-subject check
passed on the single shared name stem "award". That was the
documented limit of the any-stem check, now realised. The check
requires every name stem ({australia, award}), and doc aliases for
the 10 new documents were added so questions naming them are owned
by the doc-name gate. Remaining limit, stated plainly: name stems
may sit in different sentences about different things, so this is
term matching, not entity proof.

## Limitations

- One page per programme, as before; eligibility rules for the 10
  new documents are not authored yet, so their eligibility verdict
  stays unknown by design until the evaluation growth point.
- Pages are snapshots of 18 Dec 2026; deadlines and amounts on them
  age and need periodic re-verification.
- The golden set still covers only the original documents, so the
  1.0 recall numbers say nothing about retrieval quality on the
  new 10. That measurement belongs to evaluation growth.
