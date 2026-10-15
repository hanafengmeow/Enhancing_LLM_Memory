# GPU job log

One row per GPU job on the Explorer cluster, newest round last: what ran (script, config, command-line
overrides, code commit), what was left out and why, the state, and where the result is. A sharded run
(`submit.sh --shards N`, docs/cluster.md d) is one row: its N shard job ids and the merge job id in the Job
column (e.g. `11100001-11100003 + merge 11100004`), the state per shard when they differ, and the merged run
folder as the result. Setup jobs (environment, model copy) are not listed; their logs are in ~/elm_logs. How
each segment runs: docs/runs/caa_v3.md.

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
| 10-15 | 11097181 | segment 1, speed test: scripts/cluster/bench_model.py --model qwen3-32b (1 h) | -- | cancelled while queued (07:18, user): it timed the H200, and the runs moved to the A100 | -- |
| 10-15 | 11097586 (chain of 2) | segment 2, Step 1 on all 9,108 papers: scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml --kinds team team_b --noise-rerun 0 (open question; team multiple choice, 4 orders; team_b for the 500 sampled papers) | no smoke test (user: the run stops at the first Python error); the coauthor kind (not used to build vectors; a run of its own later if the comparison is needed; user); the 400-paper noise re-run (the speed test checks batched against one at a time; user) | cancelled while queued (07:18, user): 74 H200 jobs ahead; the A100 run below replaces it | -- |
| 10-15 | 11097988 (chain of 2) | segment 2, Step 1 again on an A100 80GB (the H200 queue had 75 jobs ahead, the A100 queue 8; user): the submit.sh --dry-run command with `--gres=gpu:a100:1 --constraint=a100@80g` instead of the H200, tag v3-measure-a100, `--kinds team team_b --noise-rerun 400` | the coauthor kind (as above); the noise re-run is kept, because the H200 speed test cannot check batching on an A100 | complete (05:52-08:50 on d1028; pushed from the login node after the GPU node's push was rejected) | data/runs/filter/2026-10-15_qwen3-32b_v3-measure-a100/ |

| 10-15 | 11101908 / 11101909 / 11101910 / 11101911 | pilot vectors a / b / c_low / c_mid: scripts/vectors/build.py --exp config/experiments/vectors_v3_pilot_<source>.yaml on an A100 80GB (`--gpu a100`, `--no-sync`: the login node kills push_results.py --sync, the clone was pulled with plain git at 7b6edf8); split v2-pilot, C1, mean/median/pca | c_high and the gap run wait for a free card (4 at a time) | c_low complete (11:13, pushed d913859); a and c_mid FAILED at the final CPU checks (OOM: a's peak 57.9 GB over the 48 GB request; their vectors and diffs are written), resubmitted with --mem=128G as 11104273 (a-2) and 11104283 (c_mid-2) at 11:24; b still running at 11:25 (the GPU-idle warning e-mail is its CPU tail) | data/runs/vectors/caa/2026-10-15_qwen3-32b_v3_pilot_<source>/ |
Next (user, 2026-10-15), after the A100 Step 1 run: label without gap (done: label/2026-10-15_qwen3-32b_v3_pilot) and split v2-pilot on the laptop; then on an A100 the five pilot vectors runs, one per vector source (vectors_v3_pilot_a.yaml: every `group` target; _b: every `group_tight` target; _c_low, _c_mid, _c_high: the `group_tight` targets of the bins 0-32, 33-512, 513+; each mean, median, pca) and the gap run for the main experiment (gap_v3_candidates.yaml) side by side; then the steering pilot once per vectors run (steer_v3_pilot.yaml with `--vectors-runs vectors/caa/<id> --tag v3_pilot_<source>`: 3 aggregations x layers 16/24/32 x strengths 1, 2 on the same 70 tune papers). Each command is shown to the user before it is submitted.
