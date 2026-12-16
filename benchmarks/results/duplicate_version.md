# Duplicate and version handling measurement (Step 1, micro 4)

Measured 16 Dec 2026 with `python -m benchmarks.measure_duplicate_version`
on this shared VM. Raw numbers: `duplicate_version.json`.

## Why

Micro 1 refused a byte-identical duplicate. Corpus growth produces
softer duplicates that an exact hash misses: the same page fetched
twice with different formatting, the same source URL under a second
slug, last year's guideline beside this year's, a short page wholly
contained in a long one. Each double-counts in retrieval and quietly
inflates recall. The manifest builder now refuses all four, and
`diff_manifests` classifies every document between two corpus
versions (added, removed, changed, renamed, unchanged) so a version
change is never silent.

## Thresholds from data

5-word shingles, pairwise. Jaccard threshold 0.85, containment
threshold 0.90, minimum 20 shingles before similarity is trusted.

| Pair | Jaccard | Containment | Flagged |
| --- | ---: | ---: | --- |
| Most similar legit pair, si-pioneering-women vs sweden-si | 0.2394 | 0.6045 | No |
| Second legit pair, erasmus-mundus vs erasmus-mundus-org | 0.0171 | 0.0519 | No |
| Synthetic formatting-only copy of rhodes | 1.0000 | 1.0000 | Yes |
| Synthetic one-word-changed copy of rhodes | 0.9988 | 1.0000 | Yes |
| Synthetic 10 percent dropped copy of rhodes | 0.9648 | 1.0000 | Yes |
| Synthetic 200-word excerpt of rhodes | 0.0470 | 1.0000 | Yes, by containment |

171 pairs compared on the 19-document corpus, 0 near-duplicates
found, corpus version unchanged at `13cf2b2bdaf70059`. The excerpt
case is why containment exists: Jaccard alone (0.0470) would pass a
document that is entirely inside another.

## Cost

Pairwise check median 46.49 ms on the real 19 documents and
1,343.28 ms on a synthetic 100-document corpus (2,000 tokens each).
That is O(n^2) and fine at the 100-document target because the
manifest build is a batch step, not a serving path. Past a few
hundred documents this needs an inverted shingle index; recorded as
a limitation, not built early.

## Limitations

- Documents under 24 tokens skip the similarity check; only the
  normalised hash guards them, so a tiny excerpt inside a long
  document passes.
- URL normalisation drops the fragment, trailing slash and utm_*
  parameters only. A mirror URL or a print-view URL for the same
  page is caught by content similarity, not by URL.
- Two genuinely distinct editions that share over 90 percent of
  their shingles cannot coexist; the newer must replace the older
  under one slug, which is the intended version rule.
