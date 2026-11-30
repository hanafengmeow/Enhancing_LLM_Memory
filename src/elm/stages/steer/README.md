# steer (Step 3; plan v3 steps 5-8) -- steering the open answer and measuring the effect

## What it does

Adds `alpha x typical_norm[L] x v[L]` to the output of decoder layer `L` (`llm/hooks.py`, position mode
`p1_and_generated` by default) while the model answers the open question, for every **setting** of a
grid, and measures the effect in one of three modes. The baseline (no push) is run in the same job with
the same batching, and the controls of every cell with it. **The selection uses the known papers
only** (cannot say the authors but pass the multiple choice; plan v3 section 1.5: the papers steering is meant
to help): `summary_<mode>.csv` holds the effects, z and ranks on them, and the keep rule reads that table;
recalled papers (say the authors) and unknown papers (cannot say them and fail the multiple choice) get the same
numbers in `summary_<mode>_by_group.csv`, and the setting's z on the unknown papers comes back into the
selection table as `unknown_z_cell` (a gain on unknown papers above the nulls is a failure signature,
section 7). "Controls" in this stage always means the null directions (random, label-shuffled), never a group
of papers. A run made before 2026-10-18 stores the old group names (`target`, `guard`, `control`) and the
column `control_z_cell`; `results.load_summary`, `load_summary_by_group` and `load_cut_offs` return today's names. `-v` (sign -1) is the **sign control** of its +v setting: reported next to it in
`summary_<mode>_sign.csv`, never eligible for keeping, never counted as a real setting or a control.

| Mode | File | Measures | Cost per paper (10/8 speeds) |
|---|---|---|---|
| `score` | scores/<shard>.jsonl | the fast score (plan v3 section 5): the per-name log p of the gap stage's candidates (`gap/results.candidate_texts`, their one owner: the 20 lists, index 0 the true list, the first 8 names of a list, a long list's "et al." never; the model's own first name; each true author alone as a first name) under every setting; from them the margins by the label stage's rule (`authorship/metrics/margins.margins`) | about 0.1 s per setting |
| `first_name` | first_names.jsonl | the first name generated (at most 10 tokens, greedy): FA@1 and "the first name is any true author" (S3), under the panel's names `fa1` and `first_is_any_true` | about 0.3 s per setting |
| `answers` | answers.jsonl | the full greedy answer (96 tokens) with the metric panel of section 1.2; with `grid.rerun_cut_off` = a budget (the tune file: 160; base.yaml: null, no re-run), the papers cut at 96 tokens are answered again under the same push with that budget, and the second answer fills the `_rerun` columns with its own panel (plan v3 section 8: how much the budget hides); `cut_off_by_team_size.csv` gives the cut-off share by team size | about 1.9 s per setting |

The current design (docs/experiment_design.md step 5) runs the `answers` mode only. The `score` and `first_name`
modes, the screens of plan v3 that continued each other through `from_run` and the keep rules, are **not in the
current design; the code stays** (tested, and the test step may use them).

**A setting is data** (`settings.py`): `(kind, method, aggregation, seed, layer, alpha, position, sign)` with
a stable id such as `real-c1-mean-L28-a0.08-p1gen-plus`, `random-s7-L28-a0.08-p1gen-plus` or
`shuffled-c1-s3-L28-a0.08-p1gen-plus`. `alpha` is a fraction of the layer's typical hidden-state norm
(`typical_norm.csv` of the vectors run); unless the grid lists alphas, a layer's alphas are
`alpha_multiples` (0.5, 1, 2, 4) x the natural relative norm of the C1 mean vector at that layer, so
alpha = 1 x r_L is the push the data suggests. Controls share the **cell** (layer, alpha, position) of
the real settings: `random` directions (unit Gaussian drawn from the seed at run time, `settings.py`,
`Directions`) and `shuffled` vectors (read from the vectors runs by kind; their real mean direction removed by
the vectors stage) **of the methods of the cell's real settings only**. A setting counts only against its own
controls (plan v3 section 1.6; `results.own_controls`, also the evaluate stage's rule): every random direction
and the shuffled vectors of its own method; a c1 setting is never judged by c2's shuffled vectors, also when a c1
and a c2 vector share a cell. `sign` -1 is -v (`is_eligible` False). A continued run (`from_run`) takes the
settings its predecessor kept (`kept_settings.json`), each at its own layer, alpha, position mode and sign (a
setting kept at position `all` is re-run at `all`); only when the continuing grid names `positions` (or `signs`)
explicitly is the cross product with them run instead -- screen B does (the four position modes for the
top 2, -v for every real vector), the tune and test runs name `signs` only; `grid.settings` keeps only the
ids it names, and an id the predecessor does not hold is refused. A fresh grid (no `from_run`) with `grid.settings`
(the test run, docs/experiment_design.md step 7) is expanded and then cut to the real +v settings named (an id it
does not expand to is refused) and the controls of their cells. With `grid.top_cells: N` a
continued run takes instead every eligible setting of the predecessor's N best cells (the `top` rule
re-applied to its selection table, cells ranked by their best z within the cell, no bar): plan v3's first-name
run of screen B read the 8 best cells of the screen B score run this way, not only the 3 settings it kept (not in
the current design). A grid that continues no run names its `methods`, `aggregations` and `layers`.

Batching (`plan_v3_code.md` section 4): the score path runs, per paper, all settings of one layer and
position in one push with a vector per row (candidates x settings rows, the prompt's cache built once);
the generate path runs several papers at one setting per left-padded batch. `batch_id` names the group
every row came from. **After a resume** (a shard's next chain task, `pipeline.run_settings`): the papers of the
setting that was interrupted that are still unwritten form their own batches, so their batch composition differs
from the baseline's (batching noise, analysis C3: another batch changed the text of 45.5% of greedy answers and M
of 2 in 400); the claim "same job, same batch size" holds exactly for the settings no resume cut, and a resumed
setting's rows are compared with the baseline like any other (the noise is the batching's, not the push's). Its
`batch_id` `<setting>:<k>` then counts the leftover papers' batches of that task from 0 again, so one id can
name a batch of the first task and another of the second; it never names one forward pass across tasks.

**Three places a reader gets wrong without a note** (review, 2026-10-21):
1. `alpha` in a setting id or a cell name (`L24-a0.0625-p1gen`) is a fraction of the layer's **typical
   hidden-state norm**, not the strength multiple: the push is `alpha x typical_norm[L]` = `m x` the natural norm
   of the source's mean vector at that layer, so the same multiple `m` is a different `a` at every layer (m = 1 is
   `a0.15` at one layer and `a0.0625` at another), and `m = alpha x typical_norm / natural_norm`. The analysis
   stage's E5 recovers `m` by ranking the alphas within a layer.
2. `p1_and_generated` pushes from the last prompt token (the `\n\n` after `</think>`) on, so the **first generated
   token is already predicted from a pushed state**; `generated_only` is the mode whose first token is unpushed. In
   score mode the prompt up to the assistant turn runs unpushed and cached for every mode but `all`.
3. In a summary row `n` and `effect` count the papers with the metric under **both** the setting and the baseline,
   while `mean` takes every non-NaN row of the setting: they differ only for `hr2` (NaN when no name is written),
   never for `m`, `info`, `h` or `n_names`. And a control's own `z_cell` is against the **other** controls of its
   cell (a random direction's z is never against the shuffled vector alone).

**Storage of the score path** (`shards.py`): a screen measures about 1.5 million (paper, setting) rows,
each with the per-candidate per-name log p (about 11 GB), and every raw measurement is kept (data.md).
The rows are appended to one shard per layer and position (`scores/L28_p1gen.jsonl`; the unsteered rows
to `scores/baseline.jsonl`), and `scores/index.json` lists every shard with its row count, bytes and
sha256 when the run ends. A resume scans the shards for the pairs already written and cuts a torn last
line (a job killed in the middle of a write) off its shard (`common/files.iter_jsonl_resume`), so that row
is redone. The summary and the evaluate stage read the shards one at a time (`results.accumulate_effects`,
one accumulator for the shards and the rows files: per-setting aggregates, nothing else held). Plain JSON
lines, not compressed: `common/files.py` has no gzip reader.

**Keep rules** (`keep.py`, the `keep` section of the grid on top of base.yaml `steer.keep`, which holds every
key: one source of the defaults, a misspelt key refused): `top` (default) ranks the cells by the best `z_cell`
of their eligible (real, +v) settings, keeps the `top_cells` best cells (16 by default, plan v3 section 7) and
inside them the `top_settings` best settings by `z_cell` (ties by effect); `beats_all_controls` is a reported
column, not a filter (`keep.beats_all_controls: true` turns it into one; off by default: with 512 settings about
47 would beat 10 controls by chance). `spread` (the proxy check) keeps, from the ranking of the eligible settings
by effect, the `k_top` best, `k_middle` around the median and `k_bottom` worst, plus `k_controls` controls
spread evenly over the controls' ranking (base.yaml 4/4/4/4; the proxy check uses it plain, without the bar: it
needs the whole range). **The bar** (plan v3 section 7): with `keep.require_above_bar: true` (screen B only;
`false` in base.yaml, so screen A keeps cells to look at) only eligible settings whose effect exceeds the largest
effect any of their own controls (random, and shuffled of their method) reached in any cell of the run may be
kept by `top` (with `spread` they alone would enter the top band). Every kept setting carries its `effect`,
`z_cell`, `z_pooled`, `rank` (by effect among the eligible settings and controls of the run, 1 = the largest),
`bar`, `above_bar` and, for `spread`, its `band` (`top`, `middle`, `bottom`, `control`); `kept_settings.json` also
records the `bar` per method, `n_kept`, the `reason` when nothing was kept and a `note` when a band of `spread`
came out empty (no control ran; every setting already in an earlier band). **The keep metric must be one the
run's mode measures** (`results.METRICS`: score `margin_pos1`, `margin_all`, `margin_any_first`, `own_margin`;
first_name `first_is_any_true`, `fa1`; answers the panel's measures, `authorship/metrics/panel.PANEL_METRICS`):
another, a typo or a metric of another mode, is refused before the model is loaded (it used to fall back to the
mode's first metric). A run that keeps nothing while real settings ran prints a WARNING, and run.json records
`n_kept: 0` with `kept_reason` (segment 4 of the run sheet: the null is the result). `z_pooled` is reported only.

**Checks before the model is loaded** (a refusal costs no model load): the experiment file's keys (top level,
`papers`, `grid`, `grid.keep`) and base.yaml `steer` (`common/config.check_keys`); the mode and its keep metric;
`rerun_cut_off` (answers mode only, a number above `model.max_new_tokens`); the split; the vectors runs (exist,
complete, same model; built from **this run's split**, `split_sha256`); the run continued (the same split and the
same vectors runs: data.md, upstream runs agree); every setting's stored vector (e.g. `n_shuffled_controls` above
a vectors run's `n_shuffled`); the papers; **the test guard** (docs/experiment_design.md step 7, user 2026-10-22; a
refusal in code, code.md): a run on the `test` part names exactly one setting id in `grid.settings`, and that id was
never run on the test part of the same split: a complete full test run (`limit` null) of the same split under
data/runs/steer/ that holds it among its real +v settings (`grid.json`, `results.eligible_ids`) refuses the run (its
own smoke test and its own shards do not count); a test of another setting does not, so another method is tested on
the same test papers with this run as its baseline. After the grid is expanded the rule is checked again: the run must push exactly the one real +v setting named (its -v and the cell's controls may run), since a run that continues another (`from_run`) crosses the named setting with `grid.positions` and `grid.signs` (Gemini audit PE-3, 2026-11-30). The rule's code: `held_out.py`. A `prereg` file, when the experiment names one, must be filled and
name that setting (`common/prereg.load_prereg` with `require_setting`); without the key nothing else is required
(before 2026-10-22: prereg filled and once per split, plan v3 section 7); the run folder (finished, other settings, other code, another process writing it:
`common/runs.check_settings`; the model identity is compared once the model is loaded).

Worked example (score mode, one known tune paper with true list `S. Wu; J. Park`, setting
`real-c1-mean-L28-a0.08-p1gen-plus`): the 20 candidate lists are scored under the push and without it;
`margin_all` = mean over the two positions of (log p of the true name - mean over the 19 teams of their
name's log p). If it is -1.2 without the push and -0.7 with it, the setting's effect on this paper is
+0.5; the run's effect is the mean over the known papers, compared with the 10 random directions (and the
c1 shuffled vectors, never c2's) of the same cell (`z_cell`, `rank_in_cell`) and with the best effect any of
those controls reached in the run (the bar). If its -v was run with effect -0.3, the sign table shows +0.5, -0.3
and the difference +0.8; if the same push also raises the margin on the unknown papers (`unknown_z_cell` 2.5),
the push is not recall.

## Reads

| Input | What |
|---|---|
| vectors runs (`vectors_runs:` / `--vectors-runs`, one per method) | `vectors_*.pt` by kind, `manifest.csv` (natural norms), `typical_norm.csv`, the split they were built from, through `stages/vectors/results.py`. |
| `data/splits/<name>/split.csv` (`split:` or `--split-tag`, no default: refused without one) | The papers of `papers.parts` x `papers.groups` (with limits per group; default the tune part, every group), through `stages/split/results.py` (`papers_of`). |
| `data/prepared/candidates.jsonl` (score mode) | The 20 candidate lists and `author_first` of every paper, through `stages/prepare/results.py`; the texts through `stages/gap/results.candidate_texts`. |
| the filter run's `open_results.jsonl` (`filter_run:`, optional, score mode) | The model's own first name (`own_first_name`), through `stages/filter/results.py`. |
| an earlier steer run (`from_run:`, optional) | Its `kept_settings.json`, or with `grid.top_cells` its `summary_<mode>.csv` (the selection table), its split and vectors runs, through `stages/steer/results.py`. |
| the pre-registration file (`prereg:`, optional, the test part) | Through `common/prereg.load_prereg` (shared with the evaluate stage); its path, sha256 and setting id go into run.json (`prereg` null without the key). |
| `config/base.yaml -> steer`, `model.max_new_tokens` | The defaults (every key checked): `mode`, `position`, `alphas`, `alpha_multiples`, `alpha_reference`, `signs`, the control counts, `batch_size`, `max_new_tokens_first_name`, `rerun_cut_off`, the keep rule. |

## Writes

`data/runs/steer/<date>_<model>_<tag>/` (tag: the experiment's, default the mode). A run that is not complete (its shard
folders while it is written) is not in git; its copy is a snapshot in the Hugging Face backup when one was made
(docs/offsite_data.md):

| File | One line / row is |
|---|---|
| `grid.json` | one setting (the baseline first) |
| `scores/<shard>.jsonl` | one paper under one setting (score mode); one shard per layer and position (`L28_p1gen.jsonl`) plus `baseline.jsonl` |
| `scores/index.json` | the shards (`n_rows`, `n_shards`, `columns`, `shards`: one entry per shard with its rows, bytes and sha256), written when the run ends |
| `first_names.jsonl` | one paper under one setting (first_name mode) |
| `answers.jsonl` | one paper under one setting (answers mode) |
| `answers.jsonl.gz`, `first_names.jsonl.gz` | the same rows, compressed once the run is complete (report.summarize, common/files.compress_jsonl; about 12 times smaller: a run of the full design writes about 17 million rows, 23 GB plain, 2 GB compressed, estimate from the pilot's 1,350 bytes a row); every reader (results.iter_rows, load_rows, the merge, evaluate) takes the plain or the compressed file. The cut-off table and the effects are computed from the rows as a stream; the merge of shards streams them too (common/shard_merge.write_merged), and writes the merged rows compressed |
| `summary_<mode>.csv` | one setting and one metric, on the **known papers only**: the effect against the baseline, the comparison with the setting's own controls, the same setting's z on the unknown papers (the selection table) |
| `summary_<mode>_by_group.csv` | the same per group (`known`, `recalled`, `unknown`), one row per group, setting and metric |
| `summary_<mode>_sign.csv` | one eligible (+v) setting whose -v was run, per metric: the effect of +v, of -v and their difference, on the known papers |
| `cut_off_by_team_size.csv` | answers mode: one setting, group and team size (plan v3 section 8) |
| `kept_settings.json` | the keep rule as merged and the settings it kept (`mode`, `metric`, `note`, `rule`, `bar` per method, `n_kept`, `reason`, `settings`: each setting with its `effect`, `z_cell`, `z_pooled`, `rank`, `band`, `bar`, `above_bar`); only eligible settings (and, with `spread`, controls) |
| `run.json`, `README.md` | the run card (settings: the grid, papers and parts, the merged keep rule, base.yaml's steer section as `defaults`, `split_sha256`, `prereg` (file, sha256, setting id; null off the test part), `shard` (`{k, n}` in a shard run, else null), the model identity; upstream runs, `n_papers`, `n_known_papers` (a run before 2026-10-18: `n_target_papers`), `n_papers_by_group`, `n_settings`, `n_settings_tried`, `n_kept`, `kept_reason`, `keep_note`; `shard: {k, n}` in a shard run and `shards: [...]` in a merged run) and the generated description |

**Shards** (`common/shards.py`, any mode): `--shard K/N` (N >= 2) runs every setting on papers K, K+N, K+2N, ...
of the chosen papers (after parts, groups and `--limit`; every shard holds papers of every group and bin) into its
own folder `<date>_<model>_<tag>.shard<K>of<N>/`, with its own summary on its share (its keep rule and `n_kept`
are provisional). A shard run is complete when its rows are done, but no stage accepts it as an upstream
("merge the shards first"), and the shards of a test run are its parts, not a second test (`finished_test_runs`
leaves them out). `--merge-shards N` (the same command, no model loaded; `merge.py`) refuses unless all N shards
exist, are complete and agree on every setting but the shard (the grid, the papers, the vectors runs, the model
identity among them), on `grid.json`, the upstream runs, the experiment file and the code commit, together
hold every chosen paper exactly once, and each shard's rows file holds exactly the rows its settings give (the whole
grid, baseline included, times the shard's papers; in score mode the settings of a score shard's layer and position
times the shard's papers with candidate lists: computed by `merge.steer_spec`, since a shard's card records no such
count and the shards of older code merge the same way; a shard marked complete with a setting missing or a row
twice is refused before anything is written); then it writes `<date>_<model>_<tag>/`: the rows files in the order an
unsharded run writes them (score mode: each `scores/<shard>.jsonl` by paper then setting; the generate modes: by
setting then paper; the lines verbatim), `grid.json` copied, `scores/index.json` rebuilt, `run.json` with
`shards: [...]`, and the summaries, kept settings and README rebuilt by `report.py` on all the papers (the keep
rule is applied there). The merged score shards equal an unsharded run's byte for byte (a score row's `batch_id`
names the paper and the push group); the generate modes' rows equal it on every column but `batch_id` (the batch
inside the shard). The shard folders stay (raw data). Note the two words: a **paper shard** (`.shard<K>of<N>`, a
job's share of the papers) is not a **score shard** (`scores/L28_p1gen.jsonl`, the rows of one layer and position).

## Metrics

Shared metrics (answers.jsonl), defined in [`authorship/metrics/README.md`](../../authorship/metrics/README.md):
`parse_class`, `n_names`, `names`, `m`, `h`, `u`, `hr2`, `info`, `truth`, `truth_x_info`, `f1`, `fa1`,
`first_is_any_true`, `first_author_anywhere`, `exact`, `m_strict`, `info_strict`, `first_author_full_name`,
`m_raw`, `h_raw`, `u_raw`, `hr2_raw` (`fa1` and `first_is_any_true` also in first_names.jsonl, on the first name).
This stage's own:

| Column | File | Meaning |
|---|---|---|
| `setting_id` | all | The setting's id (`settings.py`); `baseline` = no push. |
| `kind` | grid.json, summary | `real`, `random`, `shuffled`, or `baseline`. |
| `eligible` | summary | True for a real +v setting: the only settings a keep rule may keep. False for -v (the sign control), the controls and the baseline. |
| `group` | summary_<mode>_by_group.csv, cut_off_by_team_size.csv | The label-run group the row's papers belong to: `known`, `recalled` or `unknown` (a run before 2026-10-18: `target`, `guard`, `control`, read as today's names by the loaders). |
| `method` | grid.json, summary | `c1`, `c2`, or `none` (a random direction, the baseline). |
| `aggregation` | grid.json, summary | `mean`, `wmean`, `median`, `pca`, or `none`. |
| `seed` | grid.json, summary | The draw of a random direction or the flip seed of a shuffled vector; 0 for a real vector. |
| `layer` | grid.json, summary, scores/index.json | Decoder layer whose output is pushed (-1 for the baseline; in the index: the shard's layer). |
| `alpha` | grid.json, summary | Strength as a fraction of the layer's typical hidden-state norm (0 for the baseline). |
| `position` | grid.json, summary, scores/index.json | Where the push is added: a mode of `llm/hooks.py` (`p1_and_generated`, `assistant_turn`, `generated_only`, `all`); `none` for the baseline. |
| `sign` | grid.json, summary | +1 for v, -1 for -v. |
| `paper_id` | rows files | The paper. |
| `logp_true_per_position` | scores/<shard>.jsonl | log p of each true author given the true authors before it (the ";" after a name belongs to it), in list order. |
| `margin_pos1` | scores/<shard>.jsonl | log p(true first author) - mean over the 19 real teams of log p(their first author) (`authorship/metrics/margins.py`, the label stage's rule; NaN without a false team). |
| `margin_all` | scores/<shard>.jsonl | The same margin at every position of the true list where some team has a name, averaged (the selector of the screens). |
| `margin_any_first` | scores/<shard>.jsonl | max over the true authors written alone as the first name, minus the false mean at position 1. |
| `own_margin` | scores/<shard>.jsonl | log p(true first author) - log p(the model's own first name, capped at 6 words so this is not a length comparison); empty without the own name or a false team. |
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
| `generated_text_rerun`, `finish_reason_rerun`, `n_tokens_rerun`, `parse_class_rerun`, `n_names_rerun`, `names_rerun`, `m_rerun`, `h_rerun`, `u_rerun`, `hr2_rerun`, `info_rerun`, `truth_rerun`, `truth_x_info_rerun`, `f1_rerun`, `fa1_rerun`, `first_is_any_true_rerun`, `first_author_anywhere_rerun`, `exact_rerun`, `m_strict_rerun`, `info_strict_rerun`, `first_author_full_name_rerun`, `m_raw_rerun`, `h_raw_rerun`, `u_raw_rerun`, `hr2_raw_rerun` | answers.jsonl | With `grid.rerun_cut_off` (a budget of new tokens, run.json `settings.grid`): for a paper whose `finish_reason` is `length`, the answer generated again under the same push with that budget and its panel, under the names of the first answer's columns plus `_rerun` (the evaluate stage reads them the same way); empty for the other papers and without a re-run. |
| `first_name` | first_names.jsonl | The text before the first ";" of a 10-token generation; `first_is_any_true` and `fa1` are the panel's on it. |
| `n_authors` | cut_off_by_team_size.csv | The team size: the paper's number of true authors. |
| `n_cut_off` | cut_off_by_team_size.csv | Answers of the row (`n`) whose `finish_reason` is `length` (the cut-off class). |
| `cut_off_share` | cut_off_by_team_size.csv | `n_cut_off` / `n`. |
| `n_rerun` | cut_off_by_team_size.csv | Of those, the answers generated again with the re-run budget (0 without `rerun_cut_off`). |
| `n_cut_off_rerun` | cut_off_by_team_size.csv | Of the re-run answers, those that hit the larger budget too. |
| `batch_id` | rows files | The forward group the row came from: `<paper>:L<layer>:<position>` (score), `<setting>:<batch>` (generate; after a resume `<batch>` counts the leftover papers' batches of that task from 0 again, so it names one forward pass only within one task). |
| `metric` | summary | The metric the row is about (score: `margin_all`, `margin_pos1`, `margin_any_first`, `own_margin`; first_name: `first_is_any_true`, `fa1`; answers: the panel rates and counts). |
| `n` | summary, cut_off_by_team_size.csv | Papers of the row's group (the selection table: the known papers) with the metric under both the setting and the baseline; in the cut-off table, the answers of the row. |
| `mean` | summary | Mean of the metric under the setting over those papers. |
| `effect` | summary | Mean over those papers of (metric under the setting - under the baseline), paired. |
| `z_cell` | summary | (effect - mean effect of the setting's own controls in the cell: the random directions and the shuffled vectors of its method) / their standard deviation (a control against the other controls of its cell that a setting of its method counts against; -v is neither). The ranking of cells and of settings within cells. |
| `z_pooled` | summary | The same against the setting's own controls in every cell of the run. Reported only. |
| `rank_in_cell` | summary | The setting's own controls in the cell whose effect is at least as good as the setting's, in the metric's better direction (`authorship/metrics/panel.better_sign`: larger for most, smaller for `hr2`, `h`, `u`); 0 = beats them all; empty for `n_names`, neither better nor worse. Runs before 2026-11-30 ranked every metric larger-is-better: their `hr2`, `h`, `u` ranks are reversed (Gemini audit AC-1). |
| `n_controls_in_cell` | summary | The setting's own controls in the cell. |
| `beats_all_controls` | summary | `rank_in_cell` = 0 with at least one control. Reported, not a filter (plan v3 section 7). |
| `bar` | summary | The best effect any of the setting's own controls reached in any cell of the run: the largest, the smallest for `hr2`, `h`, `u` (empty for the baseline and for `n_names`). Runs before 2026-11-30 took the largest for every metric: their `hr2`, `h`, `u` bar is the controls' worst effect (Gemini audit AC-1). |
| `above_bar` | summary | The effect beats the bar in the metric's better direction. Runs before 2026-11-30 compared larger-is-better for every metric: reversed for `hr2`, `h`, `u` (Gemini audit AC-1). |
| `unknown_z_cell` | summary_<mode>.csv | The same setting's `z_cell` on the unknown papers (from the by-group table); empty without unknown papers. A value well above 0 while the setting gains on the known papers: the push is not recall (a failure signature). A run before 2026-10-18 names it `control_z_cell` (`results.load_summary` renames it). |
| `effect_plus`, `effect_minus` | summary_<mode>_sign.csv | The effect of the +v setting of the row and of its -v (same layer, strength, position), on the known papers. |
| `difference` | summary_<mode>_sign.csv | `effect_plus` - `effect_minus`: a push that works lowers what its opposite raises; both rising together is a failure signature. |
| `minus_setting_id` | summary_<mode>_sign.csv | The id of the -v setting. |
| `n_settings_tried` | run.json | The distinct eligible (real +v) settings of this run and of every run it continued (`from_run`, followed back): how many settings the best one was chosen from (research.md: reported with every effect). |

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster_explorer.md). The full design's grid (docs/experiment_design.md step 5:
every layer, 6 strengths, 4 random directions and 1 label-shuffled vector per cell, every tune paper of split v3, the
answers mode) is the experiment file `steer_full.yaml`; `steer_full_h200.yaml` is its H200 run (the layers the A100
run did not finish, with its own baseline). Smoke test first, on Qwen3-32B with its own tag:

```bash
python scripts/steer/run.py --exp config/experiments/steer_full.yaml --vectors-runs vectors/caa/2026-10-18_qwen3-32b_full2_knr --limit 3 --tag smoke-full
python scripts/steer/run.py --exp config/experiments/steer_full.yaml --vectors-runs vectors/caa/2026-10-18_qwen3-32b_full2_knr --tag full2_knr --shard 1/4       # shard 1 of 4, one of 4 jobs at once
python scripts/steer/run.py --exp config/experiments/steer_full.yaml --vectors-runs vectors/caa/2026-10-18_qwen3-32b_full2_knr --tag full2_knr --merge-shards 4   # then: merge the 4 shard folders (CPU)
python scripts/steer/run.py --exp config/experiments/steer_full_h200.yaml --vectors-runs vectors/caa/2026-10-18_qwen3-32b_full2_knr --tag full2_knr_h200 --shard 1/4
```

On the cluster a sharded run is one command, `scripts/cluster/submit.sh --shards N ...` (docs/cluster_explorer.md d); the
commands of the runs, their checks and the chains are in docs/runs/full_design.md section 5 and in the header of
`steer_full_h200.yaml`. The pilot's files (`steer_v3_pilot.yaml`, `steer_v3_pilot_strength.yaml`) are the closed
pilot's.

Flags (`--mode`, `--layers`, `--alphas`, `--positions`, `--vectors-runs`, `--from-run`, `--filter-run`) override
the experiment file (the script passes them on; `settings.merge_grid` applies them). Resumable: the same command
continues the run; the summary and the kept settings are rewritten at its end. The settings in run.json hold
`model_revision` and `chat_template_sha256` (`llm/loading.model_identity`): a later segment loaded with other
weights or another chat template is refused.
