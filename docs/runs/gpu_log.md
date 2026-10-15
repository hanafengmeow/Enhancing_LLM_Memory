# GPU job log

One row per GPU job on the Explorer cluster, newest round last: what ran (script, config, command-line
overrides, code commit), what was left out and why, the state, and where the result is. Setup jobs (environment,
model copy) are not listed; their logs are in ~/elm_logs. How each segment runs: docs/runs/caa_v3.md.

## Round 1: cluster test (2026-10-08), discarded

Plan v1 code. The user decided on 2026-10-13 that these were only a test of the cluster: not copied back, not
used. Lessons (speeds; one random vector and norm mismatches made the comparisons unfair) are in
docs/discussions/caa/.

| Date | Job | What ran | Left out, why | State | Result |
|---|---|---|---|---|---|
| 10-08 | (several) | speed benchmark; Step 1 on 100 papers (data/runs/filter/2026-10-08_qwen3-32b_smoke100/); CAA vectors on split v1; steer first look and two layer screens | -- | discarded (user, 2026-10-13) | /scratch, deleted at the 11/03 purge |

## Round 2: plan v3 (from 2026-10-15)

Code cc275a7 (after the code audit and the round-3 end-to-end run on the tiny model, both 2026-10-15).

| Date | Job | What ran | Left out, why | State | Result |
|---|---|---|---|---|---|
| 10-15 | 11097181 | segment 1, speed test: scripts/cluster/bench_model.py --model qwen3-32b (1 h) | -- | queued | ~/elm_logs/bench_11097181.log |
| 10-15 | 11097586 (chain of 2) | segment 2, Step 1 on all 9,108 papers: scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml --kinds team team_b --noise-rerun 0 (open question; team multiple choice, 4 orders; team_b for the 500 sampled papers) | no smoke test (user: the run stops at the first Python error); the coauthor kind (not used to build vectors; a run of its own later if the comparison is needed; user); the 400-paper noise re-run (the speed test checks batched against one at a time; user) | queued | data/runs/filter/2026-10-15_qwen3-32b_v3-measure/ |
| 10-15 | 11097988 (chain of 2) | segment 2, Step 1 again on an A100 80GB (the H200 queue had 75 jobs ahead, the A100 queue 8; user): the submit.sh --dry-run command with `--gres=gpu:a100:1 --constraint=a100@80g` instead of the H200, tag v3-measure-a100, `--kinds team team_b --noise-rerun 400` | the coauthor kind (as above); the noise re-run is kept, because the H200 speed test cannot check batching on an A100 | queued | data/runs/filter/2026-10-15_qwen3-32b_v3-measure-a100/ |
