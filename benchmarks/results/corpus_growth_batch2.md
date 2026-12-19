# Corpus growth batch 2, 19 Dec 2026

Corpus 29 -> 39 official documents, 131 -> 159 chunks at 512 tokens.
Corpus version `4be19daa360d5794` -> `01a4fcea89935188`.
Total chars 219,918 -> 265,501. Manifest diff: 10 added, 29 unchanged,
0 removed, 0 changed, 0 renamed.

## New documents

Each fetched live over HTTP 200 on 19 Dec 2026 from the programme's own
or government site, extracted with the repo extractor, stored as
`.txt` plus metadata `.json` (raw HTML gitignored).

| Slug | Source | Chars | Chunks |
|---|---|---:|---:|
| taiwan-scholarship | english.moe.gov.tw | 2,645 | 2 |
| mandela-rhodes | mandelarhodes.org | 1,689 | 1 |
| inlaks | inlaksfoundation.org | 7,686 | 4 |
| greece-iky | iky.gr | 3,180 | 2 |
| latvia-state | viaa.gov.lv | 1,824 | 1 |
| mccall-macbain | mccallmacbainscholars.org | 2,474 | 2 |
| mastercard-foundation | mastercardfdn.org | 14,599 | 8 |
| gilman | gilmanscholarship.org | 2,086 | 2 |
| schulich-leader | schulichleaders.com | 6,912 | 4 |
| portugal-fct | fct.pt | 2,488 | 2 |

Candidates checked live and left out, honestly: Australia Awards,
GREAT Scholarships, Cambridge Trust, Clarendon and Bolashak (403),
CSC China (412), Rotary Peace (429), Brunei Government (401),
Romania MFA (503), SINGA, Ireland GOI, ETH Excellence, EPFL
Excellence, VLIR-UOS, OeAD Ernst Mach, Yenching Academy, Imperial
President's PhD, Denmark Government, Finland EDUFI, Italy MAECI,
Charpak, Wellcome PhD, Udall, Konrad Adenauer, Malta Endeavour,
Aalto, Helsinki and Bristol Think Big (404 at the tried URL), GKS
Korea, KNB Indonesia, ICCR India, KOICA, YSEALI, Canada ELAP,
Thailand Government, Serbia and Estonia (proxy errors), Poland NAWA
Banach (redirect loop), Slovakia National Scholarship Programme and
Qatar University (read timeout), Czech Government (200 but 0 chars
extracted), Turkiye Burslari (200 but only 490 chars, too thin),
Taiwan ICDF (237 chars), Aga Khan Foundation (extractor picked an
unrelated country section, not the scholarship text), and the
US-Ireland Alliance Mitchell Scholarship (page states selection of
future classes is paused). No weak source was taken to reach the
count.

## Duplicate and near-duplicate check

741 pairs compared at 39 documents, 0 near-duplicates. Most similar
legitimate pair is still si-pioneering-women vs sweden-si, Jaccard
0.2394, containment 0.6045, far below the 0.85 / 0.90 refusal
thresholds. The closest pair involving a batch 2 document is inlaks
vs si-pioneering-women, Jaccard 0.0034, containment 0.0083.

## Build cost

Ingestion of the 10 pages: 27.93 s wall, mostly network wait.
Manifest rebuild: 0.79 s. Incremental index build: 40.49 s wall
including model load, embedding only the 28 new chunks and reusing
131, exactly the behaviour micro 5 built.

## Eval effect, existing 68-question golden set

No new questions today; evaluation growth is its own point. The
existing set was re-run to check the new documents did not damage
old retrieval, first before the new doc aliases were added, then
again with them:

| Metric | 29 docs | 39 docs, before aliases | 39 docs, after aliases |
|---|---:|---:|---:|
| recall@3 | 1.0 | 1.0 | 1.0 |
| recall@5 | 1.0 | 1.0 | 1.0 |
| answer-only relevance | 1.0 | 1.0 | 1.0 |
| faithfulness | 1.0 | 1.0 | 1.0 |
| abstention accuracy | 1.0 | 1.0 | 1.0 |
| eligibility accuracy | 1.0 | 1.0 | 1.0 |

Unlike batch 1, growth caused no abstention dip this time: the
every-name-stem subject check added then held at 39 documents.
Doc aliases for the 10 new documents were added so questions naming
them are owned by the doc-name gate. One naming limit is stated
plainly: "mandela" names the Mandela Rhodes page and "rhodes" alone
still names the Rhodes FAQ page, so a question naming both keeps
both as candidates rather than resolving to one.

## Limitations

- One page per programme, as before; eligibility rules for the 10
  new documents are not authored yet, so their eligibility verdict
  stays unknown by design until the evaluation growth point.
- Pages are snapshots of 19 Dec 2026; deadlines and amounts on them
  age and need periodic re-verification. The Taiwan MOE page itself
  is dated 2021-03-04 on the page, recorded as fetched, not hidden.
- The golden set still covers only the original documents, so the
  1.0 recall numbers say nothing about retrieval quality on the
  new 10. That measurement belongs to evaluation growth.
