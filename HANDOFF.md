# Handoff (updated 2026-10-18)

The project's state: what exists, what was found, new ideas and tools, and what changed since the last update.
The design is in docs/experiment_design.md, what to do next in docs/next_steps.md. Every session: `git pull` first.

## Changed since 2026-10-17
- New (2026-10-20): every run folder, whole, is backed up to the private Hugging Face dataset hanafeng/elm-data
  (docs/offsite_data.md; data/offsite.csv lists what is there; scripts/offsite/backup.py on the cluster, fetch.py anywhere).
- New tool (2026-10-18): analysis entry E5 reads an unfinished steer run's shard folders and ranks every finished
  cell (config/experiments/analysis_steer_partial_full2_knr.yaml; a CPU job on the cluster, where the rows are).
- New tools (2026-10-18, not run on the cluster yet): `submit.sh --shards N --pack` runs the N shards in ONE job with N
  GPUs (two jobs of ours on one node kill each other when one ends: Research Computing's epilog, docs/cluster.md d);
  `submit.sh --after IDS` starts a job after others ended well (afterok). The cluster skill now uses --pack.
- Corrected: the pilots took 0.42 s per answer at batch 16 (not 0.8 s): a full steering source is about 2,000 GPU
  hours. vLLM research (agent report, 2026-10-18): EasySteer first, about 2.5-5x over HF batch 64 (estimate); not
  installed, the user decides.
- Code for the full design (2026-10-18, commits 162bbb8 to the configs' commit): the split's per-group fractions
  (notsure and recalled in build); vectors from chosen groups (`papers.groups`), without checks (`checks: false`) and
  from another run's differences (`diffs_run`, reuse.py); the label check renamed recalled_pass; the cut-off table and
  the merge of shards streamed (common/shard_merge.py); a complete steer run compresses its answers (.gz); submit.sh
  takes --shards with --chain; configs vectors_full_knr/_kn/_k.yaml, steer_full.yaml; run sheet docs/runs/full_design.md.
- Measured: an answer row is about 1,350 bytes, so a full steering source is about 23 GB plain, 2 GB compressed.
- Checked: partition gpu allows 8 hours a job (sinfo); courses-gpu allows 24 h but has only P100 / V100 cards.
- The full design was agreed with the user: docs/experiment_design.md (new file). It replaces plan v3's screens
  (no screening, no vector checks before steering, no speed test): a new split with notsure and half of recalled in
  build, 12 vectors, every layer x 6 strengths x (4 random + 1 shuffled) on every tune paper.
- The paper groups were renamed (commit 806f7f3): guard -> recalled, target -> known, control -> unknown,
  excluded -> notsure. Finished runs keep the old names; loaders map them (label/results.OLD_GROUP_NAMES).
- E4 ran (analysis/2026-10-17_qwen3-32b_v3-belief): inconclusive; the user does not need it (only the true names
  after steering count). Side finding: the pilot's c_low, b and c_mid mean vectors are one direction at layers 24+.
- New tool: `submit.sh --gpu none` submits a CPU job on partition short (for files only the clone holds).

## State
- Step 1 and the labels are done on Qwen3-32B (A100): filter/2026-10-15_qwen3-32b_v3-measure-a100,
  label/2026-10-15_qwen3-32b_v3_pilot (recalled 214, known 5,680, notsure 994, unknown 2,220).
- Done on 2026-10-18 (docs/runs/gpu_log.md Round 3): gap/2026-10-18_qwen3-32b_v3-candidates (9,108 papers),
  label/2026-10-18_qwen3-32b_v3 (groups unchanged, margins added), split v3 (build 3,446 / tune 1,833 / test 3,829),
  vectors/caa/2026-10-18_qwen3-32b_full_knr, _kn, _k, and the second build _full2_* (wmean taus up to 16).
- Steering of known + notsure + recalled submitted 2026-10-18 (H200 x 4 packed, job 11192222): docs/experiment_design.md
  "This round".
- The pilot is closed: split v2-pilot, vectors c_low / b / c_mid (a and c_high incomplete), steering pilots E1-E3
  (no setting raised the true names on the 40 known tune papers at 1x-32x, layers 16/24/32; 32x breaks generation).
  docs/discussions/analysis/README.md holds every result; every GPU job is in docs/runs/gpu_log.md.
- 907 tests pass (2026-10-18).

## Findings worth keeping
- Steering, first 18 cells (layers 0, 16, 32; analysis E5, 2026-10-19): no CAA vector beats its cell's random controls;
  at layer 32, 4x-8x, random directions raise the true authors named on known papers as much as the vectors do.
  Layer 24 (2026-10-19, fifth look): the first layer where the vectors stand above their controls on known papers
  (M +0.03 to +0.04 per paper at 2x and 16x, controls at most +0.014 and +0.025; fewer names written, not more);
  recalled papers lose names under every push. Its neighbours 20 and 28 (2026-10-19) do not repeat the 2x and 16x
  gaps; the three share only a small gap at 8x. Not yet checked per paper (docs/discussions/analysis/e5_steer_partial.md).
- gap: the true list has the best log p of 20 candidates for 38.1% of papers, 17.0% in bin 0-2 to 88.5% in 4097+.
- At layers 24+ every aggregation (but pca) and every source give one direction (cosine 0.99-1.00): experiment_design.md step 4.
- Batching changes the text of 45.5% of greedy answers but M of only 2 of 400 (analysis C3): pushed and unpushed
  answers are always compared within one job at the same batch size.
- The low citation bins' recognition is mostly a team preference (floor check failed: bin 0-2 passes 38.6%).
- C1 vectors are stable at layers 24+ and carry no signal at layer 16 (pilot checks).

## Ideas under discussion
- KEY (user, 2026-10-21): aim at a method paper; the next vector must come from the model's own generation
  (true vs made-up names in its answers), tying to ITI and BiPO, not from the multiple choice (docs/next_steps.md).
- docs/next_steps.md "Ideas not in the design yet" (per-bin vectors, group-balanced mean, tightened known,
  other positions).
- MLflow as a local viewer of finished runs (docs/discussions/mlflow/, another session; nothing decided).
- For Zhiqi (2026-10-17): the full labels and raw Step 1 rows, outside the repo: ~/Desktop/zhiqi_qwen3-32b_labels_2026-10-15/.

## Open points
- Cluster storage (2026-10-18): hf_cache 62 GB (one copy of Qwen3-32B), envs 6.9 GB, the clone 12 GB; removed that day
  (user): the cancelled batch-64 steering shard folders, the unfinished pilot vectors `a` (2.7 GB), 22 old code snapshots.
- Big files: states_tune.pt (about 1 GB) and diffs_*.pt never go to git (GitHub refuses files over 100 MB).
- `checks_passed` when a label check cannot run counts as not passed (label/report.py, split/pipeline.py).
- Co-authors: 4 first authors not fetched (HTTP 500 on pages of 1,000).

## Cluster (Explorer)
- Layout (docs/cluster.md): ~/Enhancing_LLM_Memory (clone), ~/elm_logs, ~/elm_jobs; the course folder
  /courses/CS7980.202710/students/feng.yi3 (envs/elm, hf_cache: Qwen3-32B). `submit.sh --gpu a100 | h200 | none`.
- A job's push is rejected when the laptop pushed meanwhile: the results stay committed in the clone and
  `scripts/cluster/sync.sh` (a CPU job) rebases and pushes them (done for E4 on 2026-10-18).

## Links
- Team tracker for the advisor (Google Doc, tab "Team Tracker"): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit?tab=t.0
- Earlier conversation (search it, do not read it whole): ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5.jsonl
- Course milestones: Update 1 10/26 (steering vs baseline), Update 2 11/9, Update 3 11/16, draft 11/30, final 12/8, talk 12/14.
