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

| 10-15 | 11101908 / 11101909 / 11101910 / 11101911 | pilot vectors a / b / c_low / c_mid: scripts/vectors/build.py --exp config/experiments/vectors_v3_pilot_<source>.yaml on an A100 80GB (`--gpu a100`, `--no-sync`: the login node kills push_results.py --sync, the clone was pulled with plain git at 7b6edf8); split v2-pilot, C1, mean/median/pca | c_high and the gap run wait for a free card (4 at a time) | c_low complete (11:13, pushed d913859); a and c_mid FAILED at the final CPU checks (OOM: a's peak 57.9 GB over the 48 GB request; their vectors and diffs are written), resubmitted with --mem=128G as 11104273 (a-2) and 11104283 (c_mid-2) at 11:24, then cancelled while queued at 11:43 (user: the steering of c_low goes first; the tails will run as CPU jobs once the checks are memory-light); b COMPLETE at 11:46 (2,327 papers; its tail fit in 48 GB; committed 5e2e0f9 in the clone) | data/runs/vectors/caa/2026-10-15_qwen3-32b_v3_pilot_<source>/ |
Next (user, 2026-10-15), after the A100 Step 1 run: label without gap (done: label/2026-10-15_qwen3-32b_v3_pilot) and split v2-pilot on the laptop; then on an A100 the five pilot vectors runs, one per vector source (vectors_v3_pilot_a.yaml: every `group` target; _b: every `group_tight` target; _c_low, _c_mid, _c_high: the `group_tight` targets of the bins 0-32, 33-512, 513+; each mean, median, pca) and the gap run for the main experiment (gap_v3_candidates.yaml) side by side; then the steering pilot once per vectors run (steer_v3_pilot.yaml with `--vectors-runs vectors/caa/<id> --tag v3_pilot_<source>`: 3 aggregations x layers 16/24/32 x strengths 1, 2 on the same 70 tune papers). Each command is shown to the user before it is submitted.

## Problems met on 2026-10-15, the temporary fix, the lasting fix

| Problem | What happened | Temporary fix (today) | Lasting fix |
|---|---|---|---|
| Login-node kills | `push_results.py --sync` was killed three times on the login node (exit 137): the node's watchdog hits git's pack compression of large results, not our Python (measured: 25 MB, 0.1 s) | pulled with plain git, submitted with `--no-sync`, pushed the Step 1 run by hand | submit.sh syncs with plain git only; the Python publish runs in jobs (compute nodes), on the laptop, or as a CPU job (`scripts/cluster/sync.sh`) (commit 1e8994d) |
| A pull stops queued jobs | the old job.sh compared the clone's code with the submitted commit, so a pull while a job waited would stop it; syncing was forbidden while jobs ran | pulled only when no job of ours was queued | every job runs from its own code snapshot (`~/elm_jobs/<id>`), results go to the clone's data/ (commit 6e0db0b) |
| H200 queue | 75+ jobs ahead on the 32 H200s; the A100 80GB queue had 2 | the H200 jobs cancelled, Step 1 resubmitted on an A100 (`--gres` edited into the dry-run command) | `submit.sh --gpu a100` |
| One GPU for an independent run | Step 1 took 3 h on one card while 4 may be used | -- | `--shard K/N` and `--merge-shards N` on filter, gap and steer; `submit.sh --shards N` (commit 6397f3b); experiments.md rule |
| The final CPU step of a vectors run | after the GPU work, aggregation + checks held the GPU idle (Research Computing warned: idle 15 min -> cancelled) and needed 58 GB for 2,840 papers (48 GB requested): a and c_mid OOM-killed after writing their vectors, b at risk | a and c_mid resubmitted with `--mem=128G` (the diffs and states are saved, so only the tail reruns) | checks one layer at a time (peak under about 12 GB), the model freed before the tail; the tail as a dependent CPU job on partition short (`--checks-only`), so a GPU job ends when its GPU work ends; `submit.sh --mem` (in progress) |

Rule drawn from the day (user): a GPU job does GPU work only; everything after it (aggregation, checks, reports, merges, publishing) runs on CPU nodes as a dependent job. Written into experiments.md once the code lands.
| 10-15 | 11104365 | steering pilot, source c_low: scripts/steer/run.py --exp config/experiments/steer_v3_pilot.yaml --vectors-runs vectors/caa/2026-10-15_qwen3-32b_v3_pilot_c_low --tag v3_pilot_c_low (A100, --no-sync) | -- | complete 12:12 (3,430 answers; pushed 2116033): no setting changed Info beyond the controls, the pushes (1-2 x the natural norm) were inside the noise (analysis plan E1) | data/runs/steer/2026-10-15_qwen3-32b_v3_pilot_c_low/ |
| 10-15 | 11105047 / 11105051 | the CPU tails of vectors a and c_mid (checks + README; no model, no GPU): the same build.py commands on partition short, 32 GB, 8 CPUs, ELM_GPU=none (code 96c820d: memory-light checks) | -- | refused in 4 min by check_code_commit (the run's commit 51da00d vs 96c820d: row-changing files differ); rerun once --accept-code-change exists | the a and c_mid run folders |
| 10-15 | 11105079 | steering pilot, source b: as 11104365 with vectors/caa/2026-10-15_qwen3-32b_v3_pilot_b, tag v3_pilot_b | -- | complete 12:34 (pushed from the login node): the same null as c_low at 1-2 x the natural norm (targets Info 0.027 -> 0.015-0.027, guards unchanged) | data/runs/steer/2026-10-15_qwen3-32b_v3_pilot_b/ |
| 10-15 | 11105580 | strength sweep, source c_low: scripts/steer/run.py --exp config/experiments/steer_v3_pilot_strength.yaml --vectors-runs vectors/caa/2026-10-15_qwen3-32b_v3_pilot_c_low --tag v3_pilot_strength_c_low (mean and pca at layers 24 and 32, 4-32 x the natural norm; 56 settings x 70 papers) | -- | complete (pushed e66f227): the pushes act and break generation at 32x, but no gain on targets (analysis plan E3) | data/runs/steer/2026-10-15_qwen3-32b_v3_pilot_strength_c_low/ |
| 10-15 | 11105659 / 11105660 | the a and c_mid vectors tails again, as CPU jobs on partition short with `--accept-code-change` (reason recorded in run.json: the GPU rows were complete when the tail was OOM-killed at 51da00d; the tail is recomputed at cd3bd10) | -- | c_mid complete 12:46 (checks of 945 papers in 801 s, peak 16.5 GB; pushed c0c9b95); a-tail2 running | the a and c_mid run folders |

Leftover code snapshots in ~/elm_jobs (kept after failed or cancelled jobs; 8 on 2026-10-15 12:40): remove with `git -C ~/Enhancing_LLM_Memory worktree remove --force ~/elm_jobs/<id>` once their logs are read (docs/cluster.md f).
| 10-15 | 11105659 | the a vectors tail (CPU) | -- | CANCELLED at the 2 h time limit (14:32) while computing the checks of 2,840 papers (c_mid's 945 took 13 min); resubmit with a longer limit | the a run folder |

## Round 3: the full design (docs/experiment_design.md, from 2026-10-18)

| Date | Job | What ran | Left out, why | State | Result |
|---|---|---|---|---|---|
| 10-18 | 11183261 / 11183262 / 11183264 / 11183265 + merge 11183266 | gap (Step 3.5): scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml (filter run filter/2026-10-15_qwen3-32b_v3-measure-a100, batch 16), `submit.sh --gpu a100 --shards 4 --hours 8 --mail`, code 806f7f3 (snapshot of 6e59134); first run of gap on a real model; all pre-model checks passed on the laptop the same day | no speed test (user) | shards 1, 2, 4 complete (21, 17, 16 min; about 2.7 papers/s, far under the 8 h: one job would have done); shard 3 (11183264) SIGKILLed at 2,193 of 2,277 papers, 1 s after shard 2 ended on the same node d1028: Research Computing's epilog (/etc/slurm/epilog.d/00-slurm.epilog.clean.sh) looks for the user's other jobs with `squeue --node=localhost`, which matches no node (checked: empty), and then runs `pkill -KILL -U <user>`; the merge (11183266) was cancelled with it. Shard 3 resubmitted alone as 11184546 (`--no-sync`: the same code commit 806f7f3); the merge follows by hand. The shards' own pushes were rejected (the laptop had pushed code meanwhile, so GitHub's main had moved); their results stayed committed in the clone and the CPU job scripts/cluster/sync.sh (11184859, 07:58) rebased and pushed them: shards 1, 2, 4 on GitHub at 9102abd, rows as expected (55,649 / 55,869 / 55,627), candidate_logp.jsonl 42 MB a shard, in git; the clone, GitHub and the laptop at 9102abd. Shard 3 (11184546) ran 08:41-08:42 on d1028 (1 min 24 s: the 84 papers left, 55,459 rows as expected; pushed by the job, 7b5e2eb); its snapshot could not be removed ("Directory not empty", ~/elm_jobs/11184546) | data/runs/gap/2026-10-18_qwen3-32b_v3-candidates/ (candidate_logp.jsonl, about 160 MB estimate, stays in the clone) |
| 10-18 | 11185451 (CPU, partition short) | the gap merge: scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml --merge-shards 4, `submit.sh --gpu none --hours 2` (code 54d4641, snapshot of 0b791ae; the 4 shard folders complete: 55,649 / 55,869 / 55,459 / 55,627 rows) | -- | submitted 08:48 | data/runs/gap/2026-10-18_qwen3-32b_v3-candidates/ |
