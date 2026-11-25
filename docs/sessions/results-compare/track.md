# results-compare: track

## Doing now
- Step 2: the comparison plan shown to the user (2026-11-25); waiting for her yes before any file beyond this folder.

## Made
- 2026-11-25: Step 1, the read-only inventory (four read-only subagents, the key numbers checked by hand):

| Method | Runs that answer the open question | Papers | Tune or test | Controls | Per-paper rows | Statistics in a run file |
|---|---|---|---|---|---|---|
| CAA (v3) | steer/2026-10-22_qwen3-32b_test_full2_knr_L24 + evaluate/2026-10-26_..._test_full2_knr_L24 | split v3 test, 3,829 (known 2,274 in 1,520 author blocks) | test, 1 setting (L24, 2x) | own unpushed baseline (batch 128), 20 random, 1 label-shuffled | local: answers.jsonl.gz, papers.csv (m, u, h, info, hr2) | tests.csv (m, info, h, u, hr2, m_strict; author-block bootstrap; rank among 21), bin_intervals.csv, rescues.csv |
| CAA tune | steer/2026-10-18_..._full2_knr, 2026-10-19_..._full2_knr_h200 | split v3 tune 1,833 (known 566) | tune | 4 random + 1 shuffled per cell | Hugging Face snapshots only (tar.gz shards) | analysis/2026-10-26_..._both-L16 e5*.csv (bootstrap over papers) |
| BiPO | 14 test runs bipo/data/runs/tune/2026-11-1{6,7}_..._test-* ; 22 tune runs | test 3,829 (same ids as CAA) / tune 1,833 | both; headline verbatim L24 x1 | own unpushed baseline per job (batch 128), 20 random (test) / 4 (tune), no shuffled | Hugging Face only: answers.jsonl (m, h, u, hr2, info, block_id) | summary.csv, Hugging Face only (author-block CIs, rescued/lost, controls_above) |
| gen-select | 24 choose runs 2026-11-12 (all 9,108 papers), 24 -frac10, 2026-11-04 and 2026-11-25 -prompt2 (455 papers each) | all papers, no split part; test/tune only by restriction | neither; settings seen on all papers | Step 1 greedy as reference; top list and "random shown list" in scratch reads only | Hugging Face only: choices.jsonl.gz (unscored) + group runs | none in a run file; observations/selection.md (bootstrap over papers) |
| experimental | conditioned -generate(-read), routes known-tune-all-bins(-read, -entity), prefix (-read) | tune known 566 only | tune, never test | Step 1 greedy (routes, prefix, entity) or own base (conditioned); random push (conditioned), random policy (prefix) | Hugging Face only: papers.csv / questions.csv (m, h, [u]) | summary.csv per run (author-block CIs), Hugging Face only |
| experimental diagnostics | reverse_score, name_state, routes -value, first_step | - | - | - | - | no answer of their own: not in a method table |

- Baselines differ in size by job (known test true authors): CAA's 305, BiPO's 289 to 312 over 14 jobs, Step 1 greedy about 287 (observations/interventions.md, selection.md): each method is compared with its own baseline.

## Waits for the user
- Her yes on the comparison plan (tables, metrics, the Hugging Face fetch, file names).
