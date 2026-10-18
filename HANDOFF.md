# Handoff (updated 2026-10-18)

Every session: `git pull` first; GPU jobs and their results are in docs/runs/gpu_log.md, the analysis entries and
their conclusions in docs/discussions/analysis/README.md, current decisions in docs/decisions.md.

## Now
- 2026-10-18, the groups are renamed (user): guard -> recalled, target -> known, control -> unknown, excluded ->
  notsure (docs/decisions.md). Finished runs and split v2-pilot keep the old names; every loader maps them
  (label/results.OLD_GROUP_NAMES). A run started before the rename and continued now (vectors `a`'s tail, E4) needs
  `--accept-code-change` like any code change; its recorded settings are compared under the new names.
- 2026-10-18, E4 done (analysis/2026-10-17_qwen3-32b_v3-belief, analysis plan E4): inconclusive, and not a priority
  (user: only the number of true names after steering counts). Side finding: c_low, b and c_mid mean vectors are one
  direction at L24+ (cosine 0.993-1.000).
- 2026-10-18, steps 1-3 written down with the user: docs/discussions/pipeline_map/README.md (to move to docs/pipeline.md
  once the user agrees), with the split options A / B / C for the vector sources; waiting for the user's choice.
- 2026-10-17, advisor (meeting 10/15): run everything as it stands and read the results then; no vector checks before
  steering (`--no-checks`); test every layer with real generation (the fast score is a proxy and not the final
  test); ask Shifan Li about the NSF cluster (no queue). User: no preset label, every vector source is run.
- Vector sources (F3 of the analysis plan): a (group, a >= 3), b (group_tight), c_low / c_mid / c_high
  (group_tight per bin group). Wanted next, not coded: d = a >= 2 (the 994 a = 2 papers are in no part of split
  v2-pilot, so they can join build without a leak: one option `papers.min_a`), and a source with every not-recalled
  paper (a >= 0: needs a new split, because every a <= 1 paper is an unknown tune or test paper now).
- Not needed now (user, 2026-10-17): team_b for every paper (it only cleans the label, steering does not use it).
- For Zhiqi (2026-10-17): the full labels and raw Step 1 rows, unchanged, outside the repo:
  ~/Desktop/zhiqi_qwen3-32b_labels_2026-10-15/ (README_first.md, our group names only).

## Results so far (all Qwen3-32B, A100, split v2-pilot)
- Step 1 complete (filter/2026-10-15_qwen3-32b_v3-measure-a100); labels label/2026-10-15_qwen3-32b_v3_pilot; the
  floor check failed (0-2 bin passes 38.6% plain, 25.5% tightened; a fixed team preference gives 25%).
- Vectors complete: c_low, b, c_mid. a: GPU part done, its CPU tail hit 2 h (11105659): resubmit with a longer limit.
  c_high and gap not submitted yet (gap is needed for wmean and the label margins).
- Steering pilots (analysis plan E1-E3): no setting raises M on the 40 known tune papers, at 1x-32x the natural norm, at
  layers 16/24/32, position p1_and_generated only; 32x breaks generation.

## Next
1. E4 result; then submit c_high vectors, the gap run (sharded) and the a tail (CPU, longer limit).
2. Write `papers.min_a` (source d) and the every-layer generation configs per source (cost about 24 GPU hours a
   source with 4x/8x/16x and 2 random directions per cell, inferred from the pilot's 0.8 s per answer).
3. After gap: a label run with margins and a split with the same groups, so wmean can be built.

## Stages
| Stage | State | Where |
|---|---|---|
| prepare (Step 0) | done (mc_team every paper, mc_team_b 500, candidates, mc_coauthor) | data/prepared/ |
| filter (Step 1) | done on the A100 (team + team_b, noise re-run) | data/runs/filter/2026-10-15_qwen3-32b_v3-measure-a100/ |
| label, split | done without gap: label v3_pilot, split v2-pilot (build 2,840 / tune 566+1,114+111 / test 2,274+1,106+103) | data/runs/label/, data/splits/v2-pilot/ |
| gap (Step 1.5) | coded, never run on a GPU | -- |
| vectors (Step 2) | pilot sources c_low, b, c_mid complete; a tail pending; c_high not run | data/runs/vectors/caa/ |
| steer (Step 3) | pilots c_low, b, strength sweep c_low complete | data/runs/steer/ |
| evaluate (Step 4) | not run | -- |
| analysis (side) | step1 run done; E4 running | data/runs/analysis/ |

## Open points
- Leftover code snapshots in ~/elm_jobs after failed or cancelled jobs: remove once their logs are read (docs/cluster.md f).
- The duplicate model blobs: the user deletes hf_cache/hub/models--Qwen--Qwen3-32B/blobs (62 GB).
- gap has not met a real model yet; expect small fixes at its first run.
- Big files: states_tune.pt (about 1 GB) and diffs_*.pt never go to git (GitHub refuses files over 100 MB): they
  stay in the clone; rsync them when needed.
- `checks_passed` when a label check cannot run counts as not passed (label/report.py, split/pipeline.py): open.

## Later (not CAA)
Parked topics: docs/discussions/README.md (ITI, retrieve-vs-fabricate, BiPO, literature, writing, admin).

## Cluster (Explorer)
- Layout (docs/cluster.md): ~/Enhancing_LLM_Memory (clone), ~/elm_logs, ~/elm_jobs; the course folder
  /courses/CS7980.202710/students/feng.yi3 (envs/elm, hf_cache: Qwen3-32B). A100 80GB: `submit.sh --gpu a100`;
  CPU work: `--gpu none`.

## Links
- Team tracker for the advisor (Google Doc, tab "Team Tracker"): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit?tab=t.0
- Earlier conversation (search it, do not read it whole): ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5.jsonl
- Course milestones: Update 1 10/26 (steering vs baseline), Update 2 11/9, Update 3 11/16, draft 11/30, final 12/8, talk 12/14.
