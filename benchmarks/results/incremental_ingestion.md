# Incremental ingestion measurement (Step 1, micro 5)

Corpus version `13cf2b2bdaf70059`, 19 documents, embedder `all-MiniLM-L6-v2`, 512-token chunks, median of 3 runs on this machine, embedder warmed before timing.

| Scenario | Mode | Documents | Chunks | Embedded | Reused | Median ms |
|---|---|---|---|---|---|---|
| Full build | full | 19 | 101 | 101 | 0 | 16161.76 |
| No-op rebuild | incremental | 19 | 101 | 0 | 101 | 20.57 |
| One document changed (gates-cambridge) | incremental | 19 | 101 | 2 | 99 | 498.77 |
| One document added | incremental | 20 | 105 | 4 | 101 | 692.74 |

Equivalence with a full rebuild after the change: chunks identical = True, max vector abs diff = 0.00e+00.

Reading: a corpus-growth batch now pays embedding for the batch only. The no-op rebuild still re-chunks in memory and verifies every prior chunk hash before reusing vectors, which is the cost of never trusting a stale artefact; embedding, the expensive step, drops to zero.
