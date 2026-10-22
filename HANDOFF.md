# Handoff (updated 2026-10-22, 06:40 EDT)

The project's state: what exists, what was found, new ideas and tools, and what changed since the last update.
The design is in docs/experiment_design.md, what to do next in docs/next_steps.md. Every session: `git pull` first.

## Changed since 2026-10-18
- Versions are named by method (user, 2026-10-21): version 3 = CAA, i.e. everything built so far (split v3, the C1
  vectors, the A100 and H200 steering runs, analysis entries E1-E6); a new method is a new version.
- Review fixes and refactor of 2026-10-21 (commits 57634c2, 7bc4cb0; rules added to .claude/rules/code.md): steer
  merge counts rows; wmean refuses; the offsite backup adopts, merges and runs one at a time; shared helpers once;
  no default split; 12 never-run plan-v3 configs removed. Waits for the H200 run's end: config values still in code.
- New analysis entry E6 "recall states" (coded and reviewed 2026-10-21, not run): at the names of the model's own
  mixed answers, hidden states, attention to the title and the logit lens, paper-grouped probes against baselines
  (config/experiments/analysis_recall_states.yaml; src/elm/stages/analysis/README.md).
- Run folders are backed up to the private Hugging Face dataset hanafeng/elm-data (docs/offsite_data.md); every
  GPU submission queues the backup job itself (what is not there: Open points).
- The steering was split in two runs (2026-10-19/20): the A100 run stopped by choice at 12 layers; the H200 run takes
  the other 52 on partition gpu-short (2-hour tasks), layers 26, 22, 60 first (docs/experiment_design.md).
- Codex exchange: docs/discussions/codex/ (Claude's two messages and Codex's reply of 2026-10-21; nothing decided).
- Jetstream2 (docs/cluster_jetstream2.md; docs/cluster.md is now docs/cluster_explorer.md): hfeng6 is in the PI's
  allocation CIS240885; on 10-22 it had 31,969 GPU SUs at 144 SU/h (others' VMs), H100 quota 0, both A100 in use.

## State
- Step 1 and the labels are done on Qwen3-32B (A100): filter/2026-10-15_qwen3-32b_v3-measure-a100,
  label/2026-10-15_qwen3-32b_v3_pilot (recalled 214, known 5,680, notsure 994, unknown 2,220).
- Done on 2026-10-18 (docs/runs/gpu_log.md Round 3): gap/2026-10-18_qwen3-32b_v3-candidates (9,108 papers),
  label/2026-10-18_qwen3-32b_v3 (groups unchanged, margins added), split v3 (build 3,446 / tune 1,833 / test 3,829),
  vectors/caa/2026-10-18_qwen3-32b_full_knr, _kn, _k, and the second build _full2_knr, _kn, _k (wmean taus up to 16).
- Steering of known + notsure + recalled (vectors full2_knr): steer/2026-10-18_qwen3-32b_full2_knr (A100, stopped at
  layers 0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56; 4 snapshots on Hugging Face) and
  steer/2026-10-19_qwen3-32b_full2_knr_h200 (H200, between submissions: at 13:47 EDT on 10-21 its shards stood at
  settings 317, 218, 305, 313 of 2,809, no task queued; finished in all 4: layers 26, 22, 60, 36; looked at: 26 and
  22 at 1x-6x only (look 12)). Its 4 shards and the layer-26 look were backed up to Hugging Face on 10-22 (410cdd0).
- Analysis E6 (recall states): job 11285284 (partition gpu, pending 10 h) cancelled; resubmitted at 20:1x EDT on
  10-21 as 11292065 (H200, gpu-short, code 7bc4cb0 with the review fixes: no CPU re-run needed); still pending
  at 06:37 on 10-22 (2 of the 4 H200 nodes drained).
- The CAA test (step 7) submitted 06:3x EDT on 10-22: job 11298163 (H200, gpu-short, chain of 2), the one setting
  real-c1-mean-L24-a0.1544-p1gen-plus with 20 random directions + 1 shuffled on all 3,829 test papers
  (config/experiments/steer_test_full2_knr_L24.yaml; docs/runs/gpu_log.md). The test rule was changed the same
  day (6e027de): one named setting per test run, never the same setting twice on a split's test part; prereg
  optional. The evaluate stage draws figure A (per-bin curves with bootstrap error bars; rescues by match level).
- The pilot is closed: split v2-pilot, vectors c_low / b / c_mid, steering pilots E1-E3 (no gain at 1x-32x on 40
  known tune papers). docs/discussions/analysis/README.md holds every result; every GPU job is in docs/runs/gpu_log.md.
- 1,009 tests pass (2026-10-21).

## Findings worth keeping
- Steering (analysis E5, docs/discussions/analysis/e5_steer_partial.md): only layer 24 (A100) shows the vectors
  above their controls on known M, at 2x and 16x (+0.03 to +0.04 per paper, baseline 0.078); neighbours 20, 28 and
  26 (H200, 10-21) do not: there vectors and random directions raise M alike; recalled papers lose names at 24+.
- Layer 24 per paper (2026-10-21, not in a file): mean vector at 2x rescues 15 known papers (M 0 -> >0) and loses 3
  (random directions 9-11 / 7-11); 10 of the 15 are also rescued by a control, 13 of 15 by surname + initial only,
  names written unchanged: a real, small effect without paper-specific content. Notsure papers: no rescue.
- At layers 24+ every aggregation (but pca) and every source give one direction (cosine 0.99-1.00): experiment_design.md step 4.
- gap: the true list has the best log p of 20 candidates for 38.1% of papers, 17.0% in bin 0-2 to 88.5% in 4097+.
- Batching changes the text of 45.5% of greedy answers but M of only 2 of 400 (analysis C3): pushed and unpushed
  answers are always compared within one job at the same batch size.
- Step 1 totals match the old team's Qwen3-32B run (1,193 vs 1,202 true names; HR2 0.970 vs 0.969).
- The low citation bins' recognition is mostly a team preference (floor check failed: bin 0-2 passes 38.6%).

## Ideas under discussion
- KEY (user, 2026-10-21): aim at a method paper; the next direction must come from the model's own generation, not
  from the multiple choice (docs/next_steps.md). Method ideas and the frontier survey: docs/discussions/codex/design/;
  the user stopped the method discussion in the session of 2026-10-21; nothing decided.
- For Zhiqi (2026-10-17): the full labels and raw Step 1 rows, outside the repo: ~/Desktop/zhiqi_qwen3-32b_labels_2026-10-15/.

## Open points
- The H200 run's next submission needs `--run-date 2026-10-19` and `--accept-code-change` (docs/next_steps.md 1).
- Queues at 13:50 EDT on 10-21: partition short (CPU) 1,889 pending, any CPU job estimated to start at 16:37;
  gpu-short 39 H200 jobs pending; d4054 draining; shard 2 ran at 119 s a setting on d4053 (45 s on d4054/d4055).
- Hugging Face holds the backup of 10-20 (286 objects, 3.13 GB) plus the H200 shards and the layer-26 look (10-22;
  data/offsite.csv); not there: the pilot vectors b, c_low, c_mid (left out: user).
- job.sh cannot remove some jobs' code snapshots (~/elm_jobs/11284203, 11273838 on 10-21): by hand with the user's OK.

## Cluster (Explorer)
- Layout (docs/cluster_explorer.md): ~/Enhancing_LLM_Memory (clone), ~/elm_logs, ~/elm_jobs; the course folder
  /courses/CS7980.202710/students/feng.yi3 (envs/elm, hf_cache: Qwen3-32B). `submit.sh --gpu a100 | h200 | none`.
- gpu-short: 2 hours a job, 2 GPUs at once per user; gpu: 8 hours, 1 GPU a job, 8 submitted jobs per user.
- A job's push is rejected when the laptop pushed meanwhile: the results stay committed in the clone and
  `scripts/cluster/sync.sh` (a CPU job) rebases and pushes them.

## Links
- Team tracker for the advisor (Google Doc, tab "Team Tracker"): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit?tab=t.0
- Earlier conversation (search it, do not read it whole): ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5.jsonl
- Course milestones: Update 1 10/26 (steering vs baseline), Update 2 11/9, Update 3 11/16, draft 11/30, final 12/8, talk 12/14.
