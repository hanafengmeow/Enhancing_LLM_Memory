# steer (Step 3; plan v3 steps 5-8) -- steering the open answer and measuring the effect

## What it does

Adds `alpha x typical_norm[L] x v[L]` to the output of decoder layer `L` (`llm/hooks.py`, position mode
`p1_and_generated` by default) while the model answers the open question, for every **setting** of a
grid, and measures the effect in one of three modes. The baseline (no push) is run in the same job with
the same batching, and the controls of every cell with it. **The selection uses the target papers
only** (plan v3 section 1.5: the papers steering is meant to help): `summary_<mode>.csv` holds the
effects, z and ranks on them, and the keep rule reads that table; guard and control papers get the same
numbers in `summary_<mode>_by_group.csv`, and the setting's z on the control papers comes back into the
selection table as `control_z_cell` (a gain on control papers above the nulls is a failure signature,
section 7). `-v` (sign -1) is the **sign control** of its +v setting: reported next to it in
`summary_<mode>_sign.csv`, never eligible for keeping, never counted as a real setting or a control.

| Mode | File | Measures | Cost per paper (10/8 speeds) |
|---|---|---|---|
| `score` | scores/<shard>.jsonl | the fast score (plan v3 section 5): the per-name log p of the 20 candidate lists (index 0 the true list; the first 8 names of a list, `names.scored_names`, a long list's "et al." never), each true author alone as a first name and the model's own first name (the single names with the gap stage's ";" rule and 6-word cap, `names.first_name_text`), under every setting; from them the margins | about 0.1 s per setting |
| `first_name` | first_names.jsonl | the first name generated (at most 10 tokens, greedy): FA@1 and "any true author first" (S3) | about 0.3 s per setting |
| `answers` | answers.jsonl | the full greedy answer (96 tokens) with the metric panel of section 1.2; with `rerun_cut_off: 160` in the grid, the papers cut at 96 tokens are answered again under the same push with 160 and both answers are stored (`generated_text_160`, `cut_off_160`; plan v3 section 8: how much the budget hides) | about 1.9 s per setting |

**A setting is data** (`settings.py`): `(kind, method, aggregation, seed, layer, alpha, position, sign)` with
a stable id such as `real-c1-mean-L28-a0.08-p1gen-plus`, `random-s7-L28-a0.08-p1gen-plus` or
`shuffled-c1-s3-L28-a0.08-p1gen-plus`. `alpha` is a fraction of the layer's typical hidden-state norm
(`typical_norm.csv` of the vectors run); unless the grid lists alphas, a layer's alphas are
`alpha_multiples` (0.5, 1, 2, 4) x the natural relative norm of the C1 mean vector at that layer, so
alpha = 1 x r_L is the push the data suggests. Controls share the **cell** (layer, alpha, position) of
the real settings: `random` directions (unit Gaussian drawn from the seed at run time, `settings.py`,
`Directions`) and `shuffled` vectors (read from the vectors runs by kind); `sign` -1 is -v (`is_eligible`
False: `is_control` stays random / shuffled). A continued run (`from_run`) takes the settings its
predecessor kept (`kept_settings.json`), each at its own layer, alpha, position mode and sign (a setting
kept at position `all` is re-run at `all`); only when the continuing grid names `positions` (or `signs`)
explicitly is the cross product with them run instead -- screen B does (the four position modes for the
top 2, -v for every real vector), the tune and test runs name `signs` only. With `grid.top_cells: N` a
continued run takes instead every eligible setting of the predecessor's N best cells (the `top` rule
re-applied to its selection table, cells ranked by their best z within the cell, no bar): the first-name
run of screen B (`steer_v3_screen_b_names.yaml`) reads the 8 best cells of the screen B score run, not
only the 3 settings it kept.

Batching (`plan_v3_code.md` section 4): the score path runs, per paper, all settings of one layer and
position in one push with a vector per row (candidates x settings rows, the prompt's cache built once);
the generate path runs several papers at one setting per left-padded batch. `batch_id` names the group
every row came from.

**Storage of the score path** (`shards.py`): a screen measures about 1.5 million (paper, setting) rows,
each with the per-candidate per-name log p (about 11 GB), and every raw measurement is kept (data.md).
The rows are appended to one shard per layer and position (`scores/L28_p1gen.jsonl`; the unsteered rows
to `scores/baseline.jsonl`), and `scores/index.json` lists every shard with its row count, bytes and
sha256 when the run ends. A resume scans the shards for the pairs already written and cuts a torn last
line (a job killed in the middle of a write) off its shard, so that row is redone. The summary and the
evaluate stage read the shards one at a time (`results.score_effects`: per-setting aggregates, nothing
else held). Plain JSON lines, not compressed: `common/files.py` has no gzip reader.

**Keep rules** (`report.py`, the `keep` section of the grid; base.yaml gives the default): `top`
(default) ranks the cells by the best `z_cell` of their eligible (real, +v) settings, keeps the
`top_cells` best cells (16 by default, plan v3 section 7) and inside them the `top_settings` best
settings by `z_cell` (ties by effect); `beats_all_controls` is a reported column, not a filter
(`keep.beats_all_controls: true` turns it into one; off by default: with 512 settings about 47 would beat
10 controls by chance). `spread` (the proxy check) keeps, from the ranking of the eligible settings by
effect, the `k_top` best, `k_middle` around the median and `k_bottom` worst, plus `k_controls` controls
spread evenly over the controls' ranking (defaults 4/4/4/4; the proxy check uses it plain, without the
bar: it needs the whole range). **The bar** (plan v3 section 7): with `keep.require_above_bar: true`
(screen B only; `false` in base.yaml, so screen A keeps cells to look at) only eligible settings whose
effect exceeds the largest effect any control reached in any cell of the run may be kept by `top` (with
`spread` they alone would enter the top band). Every kept setting carries its `effect`, `z_cell`,
`z_pooled`, `rank` (by effect among the eligible settings and controls of the run, 1 = the largest),
`above_bar` and, for `spread`, its `band` (`top`, `middle`, `bottom`, `control`); `kept_settings.json`
also records the `bar`, `n_kept`, the `reason` when nothing was kept and a `note` when the keep metric
fell back or a band of `spread` came out empty (no control ran; every setting already in an earlier
band). A keep metric the mode does not measure (`margin_all` asked of a `first_name` run) falls back to
the mode's first metric (`any_true_first`) and the run says so; a run that keeps nothing while real
settings ran prints a WARNING, and run.json records `n_kept: 0` with `kept_reason` (segment 4 of the run
sheet: the null is the result). `z_pooled` is reported only. The answers metrics of the summary are the
panel's measures (`authorship/metrics/panel.PANEL_METRICS`).

Worked example (score mode, one tune target with true list `S. Wu; J. Park`, setting
`real-c1-mean-L28-a0.08-p1gen-plus`): the 20 candidate lists are scored under the push and without it;
`margin_all` = mean over the two positions of (log p of the true name - mean over the 19 teams of their
name's log p). If it is -1.2 without the push and -0.7 with it, the setting's effect on this paper is
+0.5; the run's effect is the mean over the target papers, compared with the 10 random directions of the
same cell (`z_cell`, `rank_in_cell`) and with the best effect any control reached in the run (the bar).
If its -v was run with effect -0.3, the sign table shows +0.5, -0.3 and the difference +0.8; if the same
push also raises the margin on the control papers (`control_z_cell` 2.5), the push is not recall.

## Reads

| Input | What |
|---|---|
| vectors runs (`vectors_runs:` / `--vectors-runs`, one per method) | `vectors_*.pt` by kind, `manifest.csv` (natural norms), `typical_norm.csv`, through `stages/vectors/results.py`. |
| `data/splits/<name>/split.csv` (`split:`, default `v2`) | The papers of `papers.parts` x `papers.groups` (with limits per group), through `stages/split/results.py`. |
| `data/prepared/candidates.jsonl` (score mode) | The 20 candidate lists and `author_first` of every paper, through `stages/prepare/results.py`. |
| the filter run's `open_results.jsonl` (`filter_run:`, optional, score mode) | The model's own first name (`own_first_name`), through `stages/label/results.py`. |
| an earlier steer run (`from_run:`, optional) | Its `kept_settings.json`, or with `grid.top_cells` its `summary_<mode>.csv` (the selection table), through `stages/steer/results.py`. |
| `config/base.yaml -> steer`, `model.max_new_tokens` | Defaults: position, alpha multiples, the reference vector, control counts, batch size, the first-name length, the keep rule (`top`, metric `margin_all`, 16 cells, no `beats_all_controls` filter). |
| the experiment's `grid.rerun_cut_off` (answers mode, optional) | `160`: the cut-off answers are generated again with that budget (`generate.RERUN_MAX_NEW_TOKENS`; another number is refused, the columns carry it). |

Every upstream run is checked before the model is loaded (exists, complete, same model; a smoke test
only warns about another model).

## Writes

`data/runs/steer/<date>_<model>_<tag>/` (tag: the experiment's, default the mode):

| File | One line / row is |
|---|---|
| `grid.json` | one setting (the baseline first) |
| `scores/<shard>.jsonl` | one paper under one setting (score mode); one shard per layer and position (`L28_p1gen.jsonl`) plus `baseline.jsonl` |
| `scores/index.json` | the shards (`n_rows`, `n_shards`, `columns`, `shards`: one entry per shard with its rows, bytes and sha256), written when the run ends |
| `first_names.jsonl` | one paper under one setting (first_name mode) |
| `answers.jsonl` | one paper under one setting (answers mode) |
| `summary_<mode>.csv` | one setting and one metric, on the **target papers only**: the effect against the baseline, the comparison with the controls, the same setting's z on the control papers (the selection table) |
| `summary_<mode>_by_group.csv` | the same per group (`target`, `guard`, `control`), one row per group, setting and metric |
| `summary_<mode>_sign.csv` | one eligible (+v) setting whose -v was run, per metric: the effect of +v, of -v and their difference, on the target papers |
| `kept_settings.json` | the keep rule of the run's config and the settings it kept (`mode`, `metric`, `note`, `rule`, `bar`, `n_kept`, `reason`, `settings`: each setting with its `effect`, `z_cell`, `z_pooled`, `rank`, `band`, `above_bar`); only eligible settings (and, with `spread`, controls) |
| `run.json`, `README.md` | the run card (upstream runs, grid, papers, keep rule, `n_papers`, `n_target_papers`, `n_papers_by_group`, `n_kept`, `kept_reason`, `keep_note`) and the generated description |

## Metrics

Shared metrics (answers.jsonl), defined in [`authorship/metrics/README.md`](../../authorship/metrics/README.md):
`parse_class`, `n_names`, `names`, `m`, `h`, `u`, `hr2`, `info`, `truth`, `truth_x_info`, `f1`, `fa1`,
`first_is_any_true`, `first_author_anywhere`, `exact`, `m_strict`, `info_strict`, `first_author_full_name`,
`m_raw`, `h_raw`, `u_raw`, `hr2_raw`. This stage's own:

| Column | File | Meaning |
|---|---|---|
| `setting_id` | all | The setting's id (`settings.py`); `baseline` = no push. |
| `kind` | grid.json, summary | `real`, `random`, `shuffled`, or `baseline`. |
| `eligible` | summary | True for a real +v setting: the only settings a keep rule may keep. False for -v (the sign control), the controls and the baseline. |
| `group` | summary_<mode>_by_group.csv | The label-run group the row's papers belong to: `target`, `guard` or `control`. |
| `method` | grid.json, summary | `c1`, `c2`, or `none` (a random direction, the baseline). |
| `aggregation` | grid.json, summary | `mean`, `wmean`, `median`, `pca`, or `none`. |
| `seed` | grid.json, summary | The draw of a random direction or the flip seed of a shuffled vector; 0 for a real vector. |
| `layer` | grid.json, summary, scores/index.json | Decoder layer whose output is pushed (-1 for the baseline; in the index: the shard's layer). |
| `alpha` | grid.json, summary | Strength as a fraction of the layer's typical hidden-state norm (0 for the baseline). |
| `position` | grid.json, summary, scores/index.json | Where the push is added: a mode of `llm/hooks.py` (`p1_and_generated`, `assistant_turn`, `generated_only`, `all`); `none` for the baseline. |
| `sign` | grid.json, summary | +1 for v, -1 for -v. |
| `paper_id` | rows files | The paper. |
| `logp_true_per_position` | scores/<shard>.jsonl | log p of each true author given the true authors before it (the ";" after a name belongs to it), in list order. |
| `margin_pos1` | scores/<shard>.jsonl | log p(true first author) - mean over the 19 real teams of log p(their first author). |
| `margin_all` | scores/<shard>.jsonl | The same margin at every position of the true list, averaged (the selector of the screens). |
| `margin_any_first` | scores/<shard>.jsonl | max over the true authors written alone as the first name, minus the false mean at position 1. |
| `own_margin` | scores/<shard>.jsonl | log p(true first author) - log p(the model's own first name, capped at 6 words so this is not a length comparison); empty without the own name. |
| `candidate_logp` | scores/<shard>.jsonl | The per-name log p of each of the 20 candidate lists (index 0 the true list): every other rule can be recomputed from it. |
| `author_first_logp` | scores/<shard>.jsonl | log p of each true author written alone as the first name. |
| `own_logp` | scores/<shard>.jsonl | log p of the model's own first name written as the answer. |
| `n_fallback` | scores/<shard>.jsonl | Candidates whose join changed the prompt's tokens (tokenised apart). |
| `shard` | scores/index.json | The shard's name: `L<layer>_<position short name>` (`L28_p1gen`) or `baseline`. |
| `file` | scores/index.json | The shard's path inside the run (`scores/L28_p1gen.jsonl`). |
| `n_rows` | scores/index.json | Rows (lines) in the shard; the top-level `n_rows` is their sum. |
| `bytes` | scores/index.json | The shard's size in bytes. |
| `sha256` | scores/index.json | The shard's sha256 (a copy from the cluster is checked against it). |
| `generated_text` | answers.jsonl | The answer under the setting (greedy, the filter stage's prompt). |
| `finish_reason` | answers.jsonl | `stop` (an end token) or `length` (cut at max_new_tokens). |
| `n_tokens` | answers.jsonl | Tokens generated before the end token. |
| `generated_text_160` | answers.jsonl | With `rerun_cut_off: 160`: the answer generated again with 160 tokens under the same push, for the papers whose `finish_reason` is `length`; empty otherwise. Its panel is recomputed from the text when needed (`metrics/panel.py` is a pure function). |
| `cut_off_160` | answers.jsonl | 1 if that 160-token answer hit the limit too, 0 if it ended; empty without a re-run. |
| `first_name` | first_names.jsonl | The text before the first ";" of a 10-token generation. |
| `any_true_first` | first_names.jsonl | 1 if that first name matches any true author (`first_is_any_true` of the panel on it); `fa1` = it matches the first true author. |
| `batch_id` | rows files | The forward group the row came from: `<paper>:L<layer>:<position>` (score), `<setting>:<batch>` (generate). |
| `metric` | summary | The metric the row is about (score: `margin_all`, `margin_pos1`, `margin_any_first`, `own_margin`; first_name: `any_true_first`, `fa1`; answers: the panel rates and counts). |
| `n` | summary | Papers of the row's group (the selection table: targets) with the metric under both the setting and the baseline. |
| `mean` | summary | Mean of the metric under the setting over those papers. |
| `effect` | summary | Mean over those papers of (metric under the setting - under the baseline), paired. |
| `z_cell` | summary | (effect - mean effect of the cell's controls, random and shuffled) / their standard deviation (a control against the other controls of its cell; -v is neither). The ranking of cells and of settings within cells. |
| `z_pooled` | summary | The same against every control effect of the run. Reported only. |
| `rank_in_cell` | summary | Controls of the cell whose effect reaches the setting's (0 = beats them all). |
| `n_controls_in_cell` | summary | Controls in the cell. |
| `beats_all_controls` | summary | `rank_in_cell` = 0 with at least one control. Reported, not a filter (plan v3 section 7). |
| `bar` | summary | The largest effect any control reached in any cell of the run. |
| `above_bar` | summary | The effect beats the bar. |
| `control_z_cell` | summary_<mode>.csv | The same setting's `z_cell` on the control papers (from the by-group table); empty without control papers. A value well above 0 while the setting gains on targets: the push is not recall (a failure signature). |
| `effect_plus`, `effect_minus` | summary_<mode>_sign.csv | The effect of the +v setting of the row and of its -v (same layer, strength, position), on the target papers. |
| `difference` | summary_<mode>_sign.csv | `effect_plus` - `effect_minus`: a push that works lowers what its opposite raises; both rising together is a failure signature. |
| `minus_setting_id` | summary_<mode>_sign.csv | The id of the -v setting. |

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster.md). Smoke test with the small model first; the
grids of plan v3 section 7 are the experiment files:

```bash
python scripts/steer/run.py --exp config/experiments/steer_v3_screen_a.yaml --limit 3 --tag smoke-screen-a
python scripts/steer/run.py --exp config/experiments/steer_v3_proxy_score.yaml                      # the proxy check: a small grid, keep rule spread
python scripts/steer/run.py --exp config/experiments/steer_v3_proxy_answers.yaml                    # full answers for the 16 kept settings (then evaluate_v3_proxy.yaml)
python scripts/steer/run.py --exp config/experiments/steer_v3_screen_a.yaml                         # mode score, every 4th layer
python scripts/steer/run.py --exp config/experiments/steer_v3_screen_b.yaml                         # the kept cells, full controls, -v, positions
python scripts/steer/run.py --exp config/experiments/steer_v3_screen_b_names.yaml                   # first names (S3): the 8 best cells of screen B, tune targets
python scripts/steer/run.py --exp config/experiments/steer_v3_tune.yaml                             # full answers, the best 3 settings
python scripts/steer/run.py --exp config/experiments/steer_v3_test.yaml                             # once, the setting of prereg.md
```

`--score-only` is the old name of `--mode score`. Flags (`--mode`, `--layers`, `--alphas`, `--positions`,
`--vectors-runs`, `--from-run`, `--filter-run`) override the experiment file. Resumable: the same command
continues the run; the summary and the kept settings are rewritten at its end. The settings in run.json
hold `model_revision` and `chat_template_sha256` (`llm/loading.model_identity`): a later segment loaded
with other weights or another chat template is refused.
