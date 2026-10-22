# config/experiments/ -- one file per experiment

One experiment = one YAML file here, named `<stage>_<what>.yaml` (for example `filter_cluster_full.yaml`).
It holds everything that makes this run different from the defaults in `config/base.yaml`, so the
run can be repeated and reviewed before it starts. Show the file to the user before a long or paid run.

Every GPU script takes it with `--exp`; a flag given on the command line overrides the file:

```bash
python scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml
python scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml --limit 5 --tag smoke-measure   # smoke test (Qwen3-32B)
python scripts/filter/run_local.py --old-path --exp config/experiments/filter_cluster_full.yaml                   # the old path of the 10/5 runs
```

## Keys

| Key | Used by | Meaning |
|---|---|---|
| `description` | all | What the experiment is for, in a sentence or two (optional). |
| `stage` | all | The stage this experiment runs: `filter`, `gap`, `vectors`, `steer`, `evaluate` or `analysis`. The script refuses a file of another stage. |
| `model` | all | A key of `config/models.yaml` (`qwen3-32b`), never a Hugging Face id. |
| `tag` | all | The run's tag: the run folder is `data/runs/<stage>/<date>_<model>_<tag>/`. |
| `backend` | filter | `local` (the original weights on a GPU) or `openrouter` (hosted, costs money). |
| `split` | vectors, steer, evaluate, analysis (E6) | The split's name (`v2`): `data/splits/<name>/`. |
| `papers` | all | Which papers: `limit` (N papers evenly spaced, or N per split group; `null` = all); for steer, `parts` (e.g. `[tune]`) and `groups` (a list, or `{group: limit}` for that many papers per group, evenly spaced through the group); for vectors, `groups` (the split groups whose build papers are used, default `[known]`; the full design's paper combinations `vectors_full_knr.yaml`: known, notsure, recalled; `_kn`: known, notsure; `_k`: known), `group_column` (`group`, every known build paper of the split, the default, or `group_tight`, only those that are known under the tightened rule in the label run's `group_tight` column, a subset) and `bins` (`all`, or a list of base.yaml `prepare.bins`: the known build papers of those bins only; an unknown bin is refused). The group names are `known`, `unknown`, `recalled` and `notsure` (in a split from 2026-10-18 on); a file written before 2026-10-18 may use the old `target`, `control`, `guard`, read as today's names. The pilot's five vectors files (`vectors_v3_pilot_a.yaml`: `group`, all; `_b`: `group_tight`, all; `_c_low`, `_c_mid`, `_c_high`: `group_tight` in the bins 0-32, 33-512, 513+) differ only here. For analysis E6: `parts` and `groups` (the papers of the split whose mixed answers are read, e.g. `[build]`, `[known]`) and `limit` (`null`, or N mixed answers evenly spaced: a smoke test). |
| `filter_run` | gap, steer, analysis | The filter run (open answers, multiple choice) by run id (`filter/<run id>`). |
| `compare_run` | analysis | A second filter run the analysis compares with (entry A2: the same papers answered by another run), by run id. |
| `diffs_run` | vectors | The vectors run whose differences this run reads instead of computing them (no model; the full design's smaller paper combinations read the largest one's), by run id. |
| `label_run` | vectors, evaluate | The label run by run id (`label/<run id>`). |
| `vectors_runs` | steer, vectors | A list of vectors runs by run id (`vectors/caa/<run id>`, `vectors/open_answer/<run id>`); every stored vector carries its kind. For a vectors run: the runs whose vectors are compared with this run's (cosines between methods). |
| `from_run` | steer | The screen run this run continues, by run id: its `kept_settings.json`, or with `grid.top_cells` every eligible setting of its N best cells (from its selection table). |
| `steer_runs` | evaluate, analysis | evaluate: the steer runs to evaluate, by run id. analysis (E5, since 2026-10-22): a list of `{run, shards}`, each the plain run id of a steer run still being written (`steer/<date>_<model>_<tag>`, no `.shard` suffix) and its number of shard folders; the runs are read as one look, each against its own baseline, no layer finished in two of them (`analysis_steer_partial_full2_knr_both.yaml`: the A100 run and the H200 run). |
| `steer_run` | analysis | E5, one run (the form before 2026-10-22, still read; not with `steer_runs`): the steer run still being written, by its plain run id; `grid.shards` names how many shard folders it has. |
| `prereg` | steer, evaluate | Optional since 2026-10-22 (the test rule: docs/experiment_design.md step 7). When given, the pre-registration file (docs/discussions/caa/prereg.md) must be filled and name the one setting of the test run; both stages record its sha256 and setting id. |
| `grid` | all | The stage's own settings for this run: `mc_modes`, `n_shuffles` (filter, old path), `kinds`, `orders`, `batch_size`, `mc_batch_size`, `noise_rerun`, `noise_batch_size`, `mass_check_orders`, `top_tokens` (filter, measure path of plan v3; the defaults are base.yaml `filter.measure`), `workers` (filter on OpenRouter), `batch_size` (gap), `method`, `aggregations`, `wmean_taus`, `n_shuffled`, `n_typical_papers`, `n_states_unknown` (old name `n_states_controls`, still read), `split_half_repeats`, `negatives`, `wmean_min_share`, `n_top_bins`, `norms_batch_size`, `checks` (false: no tune states and no checks.csv) (vectors; defaults base.yaml vectors); `mode`, `methods`, `aggregations`, `layers`, `alphas` (`multiples` or a list), `alpha_multiples`, `positions`, `positions_for_top`, `signs`, `settings`, `top_cells` (a continued run: the N best cells of `from_run` instead of its kept settings), `n_random_controls`, `n_shuffled_controls`, `batch_size`, `rerun_cut_off` (answers mode: a token budget above 96, e.g. `160`, the papers cut at 96 tokens are answered again with that budget), `keep` (steer; see its README); `n_permutations`, `n_bootstrap`, `n_null_teams`, `ci_level`, `proxy` (evaluate; `proxy` holds the four values of the proxy rule, all required); `entries` (the entry ids to compute, default all that read a filter run), `allow_partial` (true: read a filter run that is not complete, for a first look; default false), and for E5 (with `steer_runs` or `steer_run`) `shards` (the number of shard folders; with `steer_run` only), `metrics` (panel metrics, e.g. `[info, m, h, n_names]`) and `pool_layers` (a cell's controls are pooled with those of the same strength at the layers of the same run within this many, `2`; `0`: its own cell only); for E6 (with `split` and `papers`) `batch_size` (teacher-forced rows per forward pass), `n_folds` (cross-validation folds grouped by paper), `n_common_surnames` (the common-surname baseline: among the N most common surnames of all true authors), `seed` (the shuffle of the papers before the folds), `probe_l2` and `probe_iters` (the logistic probe's L2 penalty and L-BFGS iterations), `n_label_shuffles` (the null of the maxima: the labels permuted within each paper this many times; 0: none), all seven required (analysis). |

## Checks before a run

Every key at every level of the file is checked against the keys the script reads (common/config.check_keys):
a misspelt key, for example `mc_batch_sise` in `grid`, stops the run before anything is loaded instead of
falling back to a default (every stage that takes `--exp`: filter, gap, vectors, steer, evaluate and analysis; label and
split read base.yaml, whose keys are checked the same way; the audit of 2026-10-14 found a misspelt grid key that would
have run silently, docs/discussions/caa/code_audit_2026-10-14.md).

Upstream results are named by run id, never by path. Before anything is loaded, the script checks
that each upstream run (and the split's source run) exists, is complete (`status: complete` in its
`run.json`) and used the same model as this experiment (by model name: `qwen/qwen3-32b` on OpenRouter
and `Qwen/Qwen3-32B` on the cluster are both `qwen3-32b`; an upstream run from OpenRouter gets a
warning). If not, it prints a warning and stops. A smoke test (`--limit` on the command line) only
warns about another model and does not take the file's `tag` (without `--tag` its run is tagged `smoke<N>`), so
the documented smoke test -- the same command plus `--limit 5 --tag smoke-<name>`, on Qwen3-32B since the 0.6B
model is no longer kept (2026-10-14) -- runs against the real upstream runs without touching the real run's
folder. Its own tag keeps two smoke tests of one stage on one day in different folders.

The run's `run.json` records the experiment file and its sha256 (`experiment`).

## Worked example

`filter_cluster_full.yaml`: Step 1 on the cluster with the original Qwen3-32B weights, all 9,108
papers, every MC mode (collaborator_swap only for the papers that have the question), two shuffles.
The run folder will be `data/runs/filter/<date>_qwen3-32b_cluster_full/`.
