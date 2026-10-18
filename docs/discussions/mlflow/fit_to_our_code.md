# How MLflow would fit our code

Proposed (assistant, 2026-10-17), not decided. "Fact" = read in the code or the run files on 2026-10-17, with the
place; "Inferred" = reasoning, not tested. Nothing here was run.

## 1. How a run is recorded today (Fact)

| What | Where |
|---|---|
| The run folder `data/runs/<stage>/[<method>/]<date>_<model>_<tag>/` | `common/runs.py` `new_run_dir` (line 110), `run_id` (91) |
| The start check: refuses a finished run, a code change that can change the rows, other settings, a second writer | `runs.check_settings` (181), `check_code_commit` (204), `claim_run` (244) |
| run.json: settings, status `started` / `partial` / `complete`, upstream runs, git commit, torch and transformers versions, GPU, `segments` (one entry per change of them), `one_line_result`, `result_sentences` | `runs.write_run_card` (262); provenance in `common/provenance.py` (`git_info` 55, `environment_info` 123, `segments_with` 136) |
| data/INDEX.md, one row per run, rebuilt in full at every run card | `common/index.py` `rebuild_index` (27), called from `write_run_card` (284) |
| Who writes run cards | 16 call sites in the filter, gap, label, vectors, steer, evaluate and analysis code (and `common/shards.py`); **split and prepare write none** (a split is `data/splits/<name>/split.csv` + `card.json`) |
| Summaries | each stage's `report.py`: filter `bin_table.csv`; label `bin_table.csv`, `paper_labels.csv`; gap `bin_table.csv`; vectors `manifest.csv`, `typical_norm.csv`, `checks.csv`; steer `summary_<mode>.csv`, `_by_group.csv`, `_sign.csv`, `kept_settings.json`; evaluate `tests.csv`, `groups.csv`, `bins.csv`, `target_minus_control.csv`; analysis `a1.csv` ... `d4.csv` (the stage READMEs) |
| Loaders another stage may use (code.md: only through results.py) | exist for the steer summaries (`load_summary`, `load_summary_by_group`, `load_sign_table`, `load_grid`, `load_kept_settings`), the vectors tables (`load_manifest`, `load_typical_norm`), the label bin table (`load_bin_table`), the evaluate tables (`load_tests`, `load_groups`, ...), the split (`load_split`, `load_card`). **Missing**: the filter and gap `bin_table.csv`, the vectors `checks.csv`. |
| Cluster jobs | `scripts/cluster/job.sh`: a code snapshot without data/ (lines 46-51), `HF_HUB_OFFLINE=1` (58), `python "$@"` (103), then `push_results.py --job` commits and pushes the complete runs (125); results come back to the laptop through git. GitHub was reached from GPU jobs on 2026-10-15 (docs/runs/gpu_log.md: "pushed d913859", "pushed 2116033"). No MLflow server exists anywhere. |
| Figures | none: no plotting code under src/ or scripts/, no `figures/` folder under data/runs/ |

## 2. Where a hook could go

| | A. Export finished runs on the laptop (proposed) | B. A live hook in `runs.write_run_card` |
|---|---|---|
| What it is | A side stage (like analysis) that reads finished run folders through each stage's results.py and writes them into a local MLflow database with `MlflowClient.create_run(start_time=...)` and `set_terminated(end_time=...)` (the times from run.json `created` and `updated`). | `write_run_card` (called at every status change by every stage but split and prepare) also logs to MLflow, so the run appears while the job runs. |
| Question it answers | Which settings stand out of their controls; how runs compare (vector sources a, b, c_low, c_mid; later the screens). | The same, plus "where is the job now" and GPU use. |
| Pipeline and cluster code changed | None. | runs.py, the cluster environment (scripts/cluster/elm.lock.txt rebuilt through setup_env.sh), job.sh. |
| Where the data lives | One database file on the laptop, rebuilt from git at any time. | A database written on the cluster (SQLite on the shared file system: locking between parallel jobs untested, Inferred risk) and brought back somehow, or a server the compute nodes reach (none exists). |
| Resume across a chain | Not an issue: only complete runs are read. | Each task of a chain must find the same MLflow run again (`MLFLOW_RUN_ID` / `start_run(run_id=...)`, Fact, docs); a sharded run has N shard runs and a merge. |
| Two records | MLflow is a derived view; run.json stays the record. | run.json and MLflow are written separately and can disagree after a crash between the two writes. |
| Risk to the experiment | Small: a broken export breaks nothing, the database is deleted and rebuilt. | A new dependency in every GPU job: an MLflow error can fail a job and waste GPU hours. |
| Gives up | Live progress and system metrics (gpu_log.md and the job logs cover them today). | Nothing visible; costs the risk above. |

Rival option D, **no MLflow**: plotting code in each stage's `report.py` into the run's `figures/` (data.md and
structure.md already ask for it). Fixed figures, reviewed in git, no new tool; but every new view is new code,
and no interactive filtering across runs. D and A do not exclude each other: A's loaders are the same ones a
figure needs.

**Recommendation (proposed):** A first, on the runs we have; B only if live progress turns out to be needed.
Fallback if the UI does not help: D.

## 3. What each stage's files would become (option A)

One MLflow experiment per stage; MLflow run name = our run reference (`steer/2026-10-15_qwen3-32b_v3_pilot_strength_c_low`).
Every run gets the tags `run_ref`, `status`, `git_commit`, `model_revision`, the upstream run references, and the
notes tag (`mlflow.note.content`) = `result_sentences`; the split it read is logged as a dataset input with digest
`split_sha256`.

| Stage | Params (text) | Metrics | Child runs | Files copied |
|---|---|---|---|---|
| filter (measure) | model, kinds, orders, batch sizes, noise re-run | bin_table.csv, the `all` row (exact %, mean HR2, FA@1 %, refusal %, team accuracy, letter mass, noise changed %), and each per-bin value with `step` = the bin's place in `prepare.bins` (a curve over citations) | none | README.md |
| label | the rules (rules.yaml) | bin_table.csv per bin (targets, pass rate, plain and tightened); `checks_passed` as a tag | none | README.md, rules.yaml |
| split | not a run | -- | -- | logged as a dataset (name = split name, digest = `split_sha256`) on every run that read it |
| gap | batch size, the input hashes | bin_table.csv per bin (`true_best_%`, `true_pos1_logp`, ...) | none | README.md |
| vectors | method, aggregations, `group_column`, bins, negatives, `n_shuffled` | `n_papers`, `leakage_share_build_texts`; `typical_norm` with `step` = layer | one per vector file (mean, median, pca, shuffled1-10): `natural_norm` and its checks (`split_half`, `separation`, `cosine_shuffled_real`) with `step` = layer | README.md |
| steer | the grid's keys, the vectors runs, the keep rule | the counts (`n_papers`, `n_settings`, `n_kept`) | one per setting of grid.json (the baseline too): params `setting_id`, `kind`, `method`, `aggregation`, `seed`, `layer`, `alpha`, `position`, `sign`; layer and alpha also as metrics; per metric and group `effect`, `mean`, `z_cell`, `z_pooled`, `rank_in_cell`, `bar`, `above_bar` (0/1), `control_z_cell`; tag `kept` | kept_settings.json, README.md |
| evaluate | the steer runs, the label run, `n_permutations`, `n_bootstrap` | the pooled counts | one per tested +v setting: `statistic`, `p`, `ci_low`, `ci_high`, `rank`, `share_helped`, `share_hurt` per group, variant, metric and comparison | proxy_rule.json, README.md |
| analysis | the runs read | -- | none | the small entry tables (124 KB in all for the run of 2026-10-15) |

Never exported: `answers.jsonl`, `open_results.jsonl`, `candidate_logp.jsonl`, the score shards, any `.pt` tensor.
They stay in their folders; the run reference tag points to them.

## 4. Worked example: the strength sweep of 2026-10-15

Run `steer/2026-10-15_qwen3-32b_v3_pilot_strength_c_low` (Fact, its grid.json and summary_answers.csv): Qwen3-32B,
the C1 vectors of source c_low, layers 24 and 32, aggregations mean and pca, strengths 4, 8, 16, 32 times the
natural norm, on 70 tune papers (40 targets, 20 controls, 10 guards). grid.json holds 57 entries: the baseline, 16
real settings, 32 random directions and 8 shuffled vectors; each cell (layer x strength) has 4 random and 1
shuffled control. The metric `info` is the share of the true authors the answer names (authorship/metrics/README.md).

In MLflow this is one parent run with 57 child runs. Filtering `params.kind = "real"` and sorting by `z_cell` puts
`real-c1-pca-L24-a1.881-p1gen-plus` first: Info on the targets rises by **+0.0103** over the baseline's 0.0272,
z = 6.26 against the 5 controls of its own cell. A scatter of `effect` against `alpha`, coloured by `kind`, shows
at once what the z hides: four random directions moved Info more (the largest, `random-s4-L24-a0.4703`, +0.0214,
which is the run's `bar`), so the setting is **not above the bar**, and a z from 5 controls is fragile. The same plot
for `n_names` shows the pushes breaking generation at the largest strength (`random-s4-L24-a1.881`: 2.1 fewer names
per answer). The numbers are the run's own (summary_answers.csv); MLflow only lays them side by side.

## 5. Setup questions

| Question | Options | Proposed |
|---|---|---|
| Where the database lives | `data/cache/mlflow/` (already git-ignored; data.md calls data/cache "resume caches, deletable, never a result", and this is a deletable view, a slightly different kind); a folder outside the repository (e.g. `~/elm_mlflow/`); the repository root (needs a .gitignore line) | the user decides; not the root, so .gitignore stays as it is |
| Which Python environment | into `.venv` (risk: requirements.txt pins numpy, pandas, scikit-learn to the old team's versions so borrowed code behaves the same; the full mlflow package brings pyarrow, scipy, scikit-learn, docker, Flask, SQLAlchemy and more, so pip may move a pin); a second environment with requirements.txt plus mlflow, used only for the export and the UI | the second environment, so `.venv` and its tests are untouched |
| Version | 3.17.1 is from 2026-10-13 | an older release, at least two weeks old, pinned |
| Who runs `mlflow server` | the user, in a terminal, opening http://localhost:5000 in their own browser | -- |

## 6. What option A would add to the code (if approved)

- A side stage folder (structure.md: a new stage goes through the new-stage skill), reading every input through the
  stages' results.py, with tests that need no MLflow server (a temporary SQLite file).
- Three missing loaders: filter and gap `bin_table.csv`, vectors `checks.csv` (code.md: never parse another
  stage's files by hand).
- A settings section for the export (code.md: no defaults in code).
- The architecture test's checks; HANDOFF and the discussions index updated.

## 7. Pre-mortem: the export came back useless. Why?

| Likely reason | Prevention |
|---|---|
| Too many child runs to read (screen A: 2 methods x 4 aggregations x 16 layers x 4 strengths = 512 real settings, plus 10 random directions in each of 64 cells = 640) | Export the parent with the kept settings and the controls of their cells first; the rest on demand. |
| The plots repeat what the summary tables already say | Try it on the three pilot steer runs before writing more code; stop if it shows nothing the CSVs do not. |
| The database drifts from the run folders | Rebuild it from scratch each time (it is a view), never edit it. |
| NaN or `%` names break the export | Skip empty values; map column names to allowed keys, with a test. |

## 8. Open decisions (for the user)

1. Use MLflow at all, or plotting code only (D)?
2. If MLflow: option A (export finished runs) as proposed, or B?
3. Where the database lives, and the separate environment.
4. Whether to add this topic's row to docs/discussions/README.md (not done: the user said not to touch files linked
   from CLAUDE.md without asking).
