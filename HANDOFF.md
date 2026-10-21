# Handoff (updated 2026-10-21, 14:00 EDT)

The project's state: what exists, what was found, new ideas and tools, and what changed since the last update.
The design is in docs/experiment_design.md, what to do next in docs/next_steps.md. Every session: `git pull` first.

## Changed since 2026-10-18
- Versions are named by method (user, 2026-10-21): version 3 = CAA, i.e. everything built so far (split v3, the C1
  vectors, the A100 and H200 steering runs, analysis entries E1-E6); a new method is a new version.
- Review fixes and refactor of 2026-10-21 (three review agents; rules added to .claude/rules/code.md that day):
  steer merge counts each shard's rows against the grid; wmean refuses when no tau keeps half the papers; the
  offsite backup adopts an object already on Hugging Face with the same sha256, merges the manifest after each
  target under a lock and runs one backup at a time (claim); no default split (scripts refuse without `split:`);
  shared helpers once (common/prereg.py, filter/results.open_prompt, authorship/metrics/nonparametric.py,
  files.save_tensor_atomic, runs.finished_with_settings); the 12 plan-v3 configs never run were removed. Pure
  refactor checked by rebuilding 4 finished runs byte for byte (old code vs new). Not done until the H200 run ends
  (they could change what a resumed run records): config values still in code, base.yaml, the 300-line splits.
- New analysis entry E6 "recall states" (coded and reviewed 2026-10-21, not run): at the names of the model's own
  mixed answers, hidden states, attention to the title and the logit lens, paper-grouped probes against baselines
  (config/experiments/analysis_recall_states.yaml; src/elm/stages/analysis/README.md).
- Run folders are backed up to the private Hugging Face dataset hanafeng/elm-data (docs/offsite_data.md); every
  GPU submission queues the backup job itself (what is not there: Open points).
- The steering was split in two runs (2026-10-19/20): the A100 run stopped by choice at 12 layers; the H200 run takes
  the other 52 on partition gpu-short (2-hour tasks), layers 26, 22, 60 first (docs/experiment_design.md).
- Codex exchange: docs/discussions/codex/ (Claude's two messages and Codex's reply of 2026-10-21; nothing decided).
- ACCESS account hfeng6 registered (2026-10-20); the professor adds it to the Jetstream2 project.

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
  22 at 1x-6x only (look 12)). Its shards (about 0.7 GB) are in the cluster's clone only, not on Hugging Face.
- Analysis E6 (recall states): job 11285284 (H200, partition gpu) pending since 10:09 on 10-21; its in-job CPU part
  runs old code and is redone from its states (docs/next_steps.md 2).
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
- Hugging Face holds the backup of 10-20 (286 objects, 3.13 GB, data/offsite.csv); not there: the H200 shards, the
  layer-26 look (CPU submissions queue no backup), the pilot vectors b, c_low, c_mid (left out: user).
- job.sh cannot remove some jobs' code snapshots (~/elm_jobs/11284203, 11273838 on 10-21): by hand with the user's OK.

## Cluster (Explorer)
- Layout (docs/cluster.md): ~/Enhancing_LLM_Memory (clone), ~/elm_logs, ~/elm_jobs; the course folder
  /courses/CS7980.202710/students/feng.yi3 (envs/elm, hf_cache: Qwen3-32B). `submit.sh --gpu a100 | h200 | none`.
- gpu-short: 2 hours a job, 2 GPUs at once per user; gpu: 8 hours, 1 GPU a job, 8 submitted jobs per user.
- A job's push is rejected when the laptop pushed meanwhile: the results stay committed in the clone and
  `scripts/cluster/sync.sh` (a CPU job) rebases and pushes them.

## Links
- Team tracker for the advisor (Google Doc, tab "Team Tracker"): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit?tab=t.0
- Earlier conversation (search it, do not read it whole): ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5.jsonl
- Course milestones: Update 1 10/26 (steering vs baseline), Update 2 11/9, Update 3 11/16, draft 11/30, final 12/8, talk 12/14.
