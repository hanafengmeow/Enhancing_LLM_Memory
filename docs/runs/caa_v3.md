# Run sheet: CAA plan v3 on the Explorer cluster

**Status (2026-10-14):** written before any job ran. Segments 1-6 are GPU jobs on the cluster, each submitted only
after the user has seen its config file (experiments.md). The CPU steps between them run on the laptop. Code
streams 3 (measure, gap) and 5 (vectors, steer, evaluate) are still being written: the config files they create
are named here as planned; this sheet is updated when they land. Plan: docs/discussions/caa/plan_v3.md; cluster
procedure: docs/cluster.md and the cluster skill.

## Before the first job (laptop, CPU)

| # | Do | Command | Writes | Check |
|---|---|---|---|---|
| A | build the real-team questions, the second draw for 500 papers and the candidate lists | `.venv/bin/python scripts/prepare/build_team_items.py` | data/prepared/mc_team.jsonl, mc_team_b.jsonl, candidates.jsonl | every paper has 3 false lists and 19 candidates (the script prints the counts and how many bins were widened); commit both files |
| B | push, and make sure the cluster clone is current | `git push`; on the cluster `git pull` (job.sh pulls at job start) | -- | `git log -1` agrees on both sides |
| C | rebuild the cluster environment if /scratch was wiped (first Tuesday of the month) | `sbatch scripts/cluster/setup_env.sh`, then `download_models.sh` | /scratch/feng.yi3/envs, hf_cache | both logs end with "done" |

Every GPU segment below starts with the smoke test (the tiny model, 5 papers) and the user's yes:

```bash
scripts/cluster/submit.sh --hours 1 --name smoke-<segment> <script> --exp <config> --model qwen3-0.6b --limit 5
```

## Segment 1: speed test (about 0.5 h)

| | |
|---|---|
| Purpose | seconds per paper for letters, generation and candidate scoring at batch 1 / 8 / 32; batched = unbatched on 50 papers; GPU memory |
| Command | `scripts/cluster/submit.sh --hours 1 --name bench scripts/cluster/bench_model.py --model qwen3-32b` |
| Output | the log /scratch/feng.yi3/logs/bench_<jobid>.log; the speed table is copied into docs/cluster.md |
| Decides | batch sizes of every later config; whether the screen runs as one pass (fits in about 3 jobs) or two rounds; chain lengths |
| Stop if | batched and unbatched results differ: fix llm/ before any batched run |

## Segment 2: measure + candidate probabilities (about 4-6 h, chain of 2)

| | |
|---|---|
| Purpose | the open question (baseline recall) and the team-kind multiple choice (4 orders, letter probabilities) for all 9,108 papers; then the unsteered log p of the 20 candidate lists per paper |
| Configs | config/experiments/filter_v3_measure.yaml (stage filter, backend local, kinds [team, team_b], orders 4, noise_rerun 400, papers all); config/experiments/gap_v3_candidates.yaml (stage gap, filter_run = the measure run id) |
| Commands | `scripts/cluster/submit.sh --chain 2 --mail --name v3-measure scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml`; when complete: `scripts/cluster/submit.sh --chain 1 --mail --name v3-candidates scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml` |
| Outputs | data/runs/filter/<date>_qwen3-32b_v3-measure/ (open_results.jsonl, mc_results.jsonl, open_results_noise.jsonl); data/runs/gap/<date>_qwen3-32b_v3-candidates/ (candidate_logp.jsonl) |
| Bring back | the job pushes the run folder (once the deploy key exists), else rsync (docs/cluster.md e) |
| Then on the laptop | `scripts/label/make.py --filter-run filter/<id> --gap-run gap/<id>` -> data/runs/label/<id>/; look at bin_table.csv with the user (counts per bin and group, the 0-2 floor check, the share of R2 papers that pass, letter mass); `scripts/split/make.py --label-run label/<id> --name v2` -> data/splits/v2/ (with `--group-column group_tight` when the floor check failed and the other two checks passed, plan_v3.md 1.4; the card records `group_column`); commit |
| Stop if | fewer than 90% of R2 papers pass (the question or the letter reading is broken); the 0-2 pass rate is far above 10% even after tightening; too few targets for the test (plan_v3.md 1.5) |

## Segment 3: vectors (about 1-2 h, two jobs that can run in parallel)

| | |
|---|---|
| Purpose | C1 (CAA) and C2 (open-answer) differences on the build-part targets; four aggregations; label-shuffled controls; states of tune targets and controls for the checks; the typical hidden-state norm per layer |
| Configs | config/experiments/vectors_v3_caa.yaml (split v2, method c1); vectors_v3_open_answer.yaml (method c2); both name the label run (wmean weights) |
| Commands | `scripts/cluster/submit.sh --hours 4 --mail --name v3-caa scripts/vectors/build.py --exp config/experiments/vectors_v3_caa.yaml`; the same with `--name v3-open-answer` and the other config |
| Outputs | data/runs/vectors/caa/<id>/ and data/runs/vectors/open_answer/<id>/: vectors_<aggregation>.pt, vectors_shuffled<k>.pt, manifest.csv, typical_norm.csv, checks.csv, diffs_<method>.pt (bf16, kept) |
| Then on the laptop | read checks.csv with the user: split-half cosine vs the shuffled null, separation rate on targets vs controls, C1-C2 cosine; the alpha grid per layer is derived from manifest.csv (multiples of the C1-mean natural norm) |
| Stop if | no method is stable and specific (plan_v3.md 6.3): discuss before spending the screen's GPU hours |

## Segment 3b: proxy check (about 2 h GPU in two jobs, then minutes on the laptop)

| | |
|---|---|
| Purpose | before the screen spends its GPU hours on the fast score S2 (`margin_all`, teacher forcing): does S2 rank settings the way full generation does? 16 settings whose S2 effects span the whole range (4 top, 4 middle, 4 bottom real settings, 4 random controls) get full answers on the same 100 tune targets, and the generation deltas are set against the S2 effects |
| Configs | config/experiments/steer_v3_proxy_score.yaml (mode score; {c1, c2} x mean x every 8th layer x 4 strengths x +v, `p1_and_generated`, 10 random controls per cell, 100 tune targets, keep rule `spread` 4/4/4/4, the bar not enforced: the check needs the whole S2 range, the bar is screen B's; a `note` in kept_settings.json says when a band is empty); steer_v3_proxy_answers.yaml (mode answers, `from_run` = the proxy score run, the same 100 targets, no -v); evaluate_v3_proxy.yaml (`steer_runs` = the proxy answers run, `grid.proxy` = the rule) |
| Commands | `scripts/cluster/submit.sh --hours 3 --mail --name v3-proxy-score scripts/steer/run.py --exp config/experiments/steer_v3_proxy_score.yaml`; when complete and copied back, fill `from_run` and `scripts/cluster/submit.sh --hours 3 --mail --name v3-proxy-answers scripts/steer/run.py --exp config/experiments/steer_v3_proxy_answers.yaml`; then on the laptop `.venv/bin/python scripts/evaluate/run.py --exp config/experiments/evaluate_v3_proxy.yaml` |
| Outputs | data/runs/steer/<date>_qwen3-32b_v3_proxy_score/ (scores/ shards + index.json, summary_score.csv, kept_settings.json with rank, effect and band per setting); data/runs/steer/<date>_qwen3-32b_v3_proxy_answers/ (answers.jsonl, summary_answers.csv); data/runs/evaluate/<date>_qwen3-32b_v3_proxy/ (proxy.csv: per setting the S2 effect, rank, delta Info, delta H, delta n_names, delta FA@1, first_is_any_true gain; proxy_rule.json: the Spearman correlation between the S2 effect and each delta, "top-4 by S2 contains the top-2 by delta Info: yes/no", the selector) |
| The rule (pre-registered, src/elm/stages/evaluate/README.md) | correlation with delta Info >= 0.5 **and** the top-4 by S2 contain the top-2 by delta Info -> segment 4 selects on S2 (mode score, `margin_all`); otherwise segment 4 selects on the first-name generation score (mode first_name, `any_true_first`; about 3 times the cost per setting, so the one-pass / two-round choice of segment 4 is remade with that speed) |
| Then on the laptop | read proxy.csv with the user (the spread of the deltas, the controls' place in it); write the outcome and the selector into segment 4's config before it is submitted |
| Stop if | nothing: both outcomes have a next step. A near-zero spread of the deltas (no setting changes generation at all) is a different finding: the strengths are too small, revisit the alpha grid of segment 3 |

## Segment 4: screen (one pass 15-51 h, or two rounds; chain)

| | |
|---|---|
| Purpose | rank the settings (vector x layer x strength) against random and label-shuffled controls by the selector segment 3b decided: the fast score S2 (`margin_all`) if the proxy check passed, else the first-name generation score (mode first_name, `any_true_first`) |
| Configs | one pass: config/experiments/steer_v3_screen_a.yaml with `papers: all tune` and full controls; two rounds: steer_v3_screen_a.yaml (300 papers, 10 random per cell, keep 16 cells) then steer_v3_screen_b.yaml (`from_run` = screen A, full controls, -v, 4 position modes for the top 2; the bar enforced, `require_above_bar: true`, here only), then steer_v3_screen_b_names.yaml (mode first_name, `from_run` = the screen B score run: every eligible setting of its 8 best cells, `grid.top_cells: 8`, with 7 random directions per cell and 3 label-shuffled vectors per cell and method, on the tune targets only: 8 cells x (8 real + 13 controls) = 168 settings x about 250 papers x 0.3 s, about 3-4 GPU hours instead of about 30 for the whole screen B grid on all tune papers). If segment 3b chose the first-name score: `grid.mode: first_name` and `keep.metric: any_true_first` in the screen files, and the chain length from the first-name speed |
| Commands | `scripts/cluster/submit.sh --chain N --mail --name v3-screen-a scripts/steer/run.py --exp config/experiments/steer_v3_screen_a.yaml` (N from the speed test); then screen B the same way; then `scripts/cluster/submit.sh --hours 5 --mail --name v3-screen-b-names scripts/steer/run.py --exp config/experiments/steer_v3_screen_b_names.yaml` |
| Outputs | data/runs/steer/<date>_qwen3-32b_v3_screen_a/ (score mode: scores/<layer>_<position>.jsonl shards, every paper x setting, with scores/index.json; first-name mode: first_names.jsonl; summary_*.csv; kept_settings.json), data/runs/steer/<date>_qwen3-32b_v3_screen_b/ (the same), data/runs/steer/<date>_qwen3-32b_v3_screen_b_names/ (first_names.jsonl, summary_first_name*.csv: the S3 ranking by `any_true_first`) |
| Then on the laptop | the summary tables with the user (effects on the tune targets only): z within the cell, which settings beat all their controls (reported, not the filter), the best-control bar, the failure signatures (+v against -v in `summary_score_sign.csv`, `control_z_cell`), the S3 ranking of the names run next to S2's; the 3 settings for segment 5 are those kept by screen B's rule (`require_above_bar: true`: only settings above the bar) |
| Stop if | no real setting beats the best control over the grid (screen B keeps 0 settings, prints a WARNING and records `n_kept: 0` with the reason): report the null and stop CAA |

## Segment 5: tune generation (about 10-12 h, chain of 2)

| | |
|---|---|
| Purpose | full answers on all tune papers for the 3 kept settings, each with -v, no push, 5 random and 5 shuffled controls |
| Config | config/experiments/steer_v3_tune.yaml (`from_run` = screen B, mode answers, papers = tune parts of every group) |
| Command | `scripts/cluster/submit.sh --chain 2 --mail --name v3-tune scripts/steer/run.py --exp config/experiments/steer_v3_tune.yaml` |
| Output | data/runs/steer/<date>_qwen3-32b_v3_tune/ (answers.jsonl + summaries) |
| Then on the laptop | `scripts/evaluate/run.py --exp config/experiments/evaluate_v3_tune.yaml` (the tune run alone, no prereg) -> data/runs/evaluate/<date>_qwen3-32b_v3_tune/ (every metric per condition and group; a setting's rank is against the controls of its own cell); with the user: choose the one setting and the test rule; fill every TODO of docs/discussions/caa/prereg.md (the template's sections: setting id, selector result, test rule, guards and tolerances, analysis order); copy the setting id into steer_v3_test.yaml; commit |

## Segment 6: test, once (about 10-12 h, chain of 2)

| | |
|---|---|
| Purpose | the chosen setting on the test parts of every group, with -v, no push, 5 random and 5 shuffled controls |
| Config | config/experiments/steer_v3_test.yaml (the setting copied from prereg.md, re-run at its own position mode and sign plus -v) |
| Command | `scripts/cluster/submit.sh --chain 2 --mail --name v3-test scripts/steer/run.py --exp config/experiments/steer_v3_test.yaml` |
| Output | data/runs/steer/<date>_qwen3-32b_v3_test/ (answers.jsonl + summaries) |
| Then on the laptop | `scripts/evaluate/run.py --exp config/experiments/evaluate_v3_test.yaml` (the tune and the test run together, `prereg` named: refused while prereg.md holds a TODO; its sha256 and setting id go into run.json and that setting is the headline) -> data/runs/evaluate/<date>_qwen3-32b_v3_test/; the tables, curves over citation bins and the leakage variant go to the report |

## Rules that apply to every segment

- The config file is shown to the user before `submit.sh` (experiments.md); never cancel a running job.
- Every run folder leaves the cluster as soon as its job ends: the job commits and pushes it (deploy key, to be
  set up by the user), or rsync (docs/cluster.md e). Files over 50 MB are written in shards (plan_v3_code.md).
- No chain across the first Tuesday of a month (/scratch purge; next 2026-11-03).
- Each segment's results are read with the user before the next config is written: the alpha grid (segment 3),
  the kept settings (segment 4), the prereg rule (segment 5) all come from the previous segment's data.
