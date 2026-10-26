# Run `2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16` -- analysis E5: a partial look at a steer run (not a pipeline step)

Written by the code (`elm.stages.analysis.report`). Every file and column is defined in `src/elm/stages/analysis/README.md`; the runs read and every input file's sha256 are in `run.json`.

**A partial look at unfinished runs, no conclusion.** 2 steer run(s) still being written (each read against its own baseline; the `run` column of every table says which). Only the settings with a row for every paper in every shard are read: 873 of 6266 (the baselines included); 153 still being written in some shard are left out, 5240 had not started. A cell (layer x strength x position) is read only when all its settings are finished: 96 of 696. The ranks are among few controls and over part of the grid; tune ranks the settings and test confirms them (docs/experiment_design.md steps 6-7).

Every effect carries its 2000-resample percentile bootstrap interval over the papers (`ci_low`, `ci_high`; seed 0), and every finished cell the condition `<cell>:controls` (kind `controls`): per paper the mean over the cell's controls, with its own interval. Metrics: info, m, hr2, h, n_names.

## Steer run `steer/2026-10-18_qwen3-32b_full2_knr` (4 shards)

| Shard | Status | Rows read | Repeated rows |
|---|---|---|---|
| `data/runs/steer/2026-10-18_qwen3-32b_full2_knr.shard1of4` | started | 315792 | 0 |
| `data/runs/steer/2026-10-18_qwen3-32b_full2_knr.shard2of4` | started | 299990 | 0 |
| `data/runs/steer/2026-10-18_qwen3-32b_full2_knr.shard3of4` | started | 324722 | 0 |
| `data/runs/steer/2026-10-18_qwen3-32b_full2_knr.shard4of4` | started | 319226 | 0 |

Papers (split `v3`): 1833, known 566, notsure 99, recalled 54, unknown 1114. Settings finished: 655 of 3457; cells finished: 72 of 384.

| Position | Strength | Layers finished (in the run's order) |
|---|---|---|
| p1_and_generated | 1 | 0, 32, 16, 48, 8, 24, 40, 56, 4, 12, 20, 28 |
| p1_and_generated | 2 | 0, 32, 16, 48, 8, 24, 40, 56, 4, 12, 20, 28 |
| p1_and_generated | 4 | 0, 32, 16, 48, 8, 24, 40, 56, 4, 12, 20, 28 |
| p1_and_generated | 6 | 0, 32, 16, 48, 8, 24, 40, 56, 4, 12, 20, 28 |
| p1_and_generated | 8 | 0, 32, 16, 48, 8, 24, 40, 56, 4, 12, 20, 28 |
| p1_and_generated | 16 | 0, 32, 16, 48, 8, 24, 40, 56, 4, 12, 20, 28 |

## Steer run `steer/2026-10-19_qwen3-32b_full2_knr_h200` (4 shards)

| Shard | Status | Rows read | Repeated rows |
|---|---|---|---|
| `data/runs/steer/2026-10-19_qwen3-32b_full2_knr_h200.shard1of4` | started | 145503 | 0 |
| `data/runs/steer/2026-10-19_qwen3-32b_full2_knr_h200.shard2of4` | started | 99844 | 0 |
| `data/runs/steer/2026-10-19_qwen3-32b_full2_knr_h200.shard3of4` | started | 139690 | 0 |
| `data/runs/steer/2026-10-19_qwen3-32b_full2_knr_h200.shard4of4` | started | 143354 | 0 |

Papers (split `v3`): 1833, known 566, notsure 99, recalled 54, unknown 1114. Settings finished: 218 of 2809; cells finished: 24 of 312.

| Position | Strength | Layers finished (in the run's order) |
|---|---|---|
| p1_and_generated | 1 | 26, 22, 60, 36 |
| p1_and_generated | 2 | 26, 22, 60, 36 |
| p1_and_generated | 4 | 26, 22, 60, 36 |
| p1_and_generated | 6 | 26, 22, 60, 36 |
| p1_and_generated | 8 | 26, 22, 60, 36 |
| p1_and_generated | 16 | 26, 22, 60, 36 |

Controls pooled per real vector (`n_controls_pooled` in `e5.csv`): the cell's own and those of the same strength and position at the finished layers of the same run within 0: 5 (the design's 25 once the layers within 2 are finished). Check `e5_controls.csv` first: the controls' effect should not change with the layer before they are pooled.

## Figures (`figures/`: the effect by layer, one panel per strength, every real vector with its interval and the controls' mean as a dashed line; `figures/README.md` names the commit that drew them)

- `figures/layer_curves_m_known.png`
- `figures/layer_curves_hr2_known.png`
- `figures/layer_curves_info_known.png`
- `figures/layer_curves_m_recalled.png`

## Files and columns

Each column as `src/elm/stages/analysis/README.md` -> Metrics defines it.

`e5.csv`:

| Column | Meaning |
|---|---|
| `run` | The steer run the row is from (its plain reference, `steer/<date>_<model>_<tag>`): every effect is against that run's own baseline; a look may read several runs (the A100 and the H200 run), each holding other layers. |
| `group` | The papers of the row: `all` (every paper the steer run answers), or one paper group of the steer run's split (`known`, `notsure`, `recalled`, `unknown`). |
| `metric` | The panel's measure of an answer that the row's numbers are about (experiment `grid.metrics`; shared metrics README): `info` (share of the true authors named), `m` (true authors named), `h` (made-up names), `n_names` (names written). |
| `position` | Where the push is added (`p1_and_generated`: the last prompt token and every generated token, as in CAA). |
| `strength` | The push in multiples of the natural norm of the source's mean vector at the layer (1, 2, 4, 6, 8, 16), the same at every layer, so cells of one strength can be pooled; a run with explicit alphas: the alpha. Empty for the baseline; a `<cell>:controls` condition has its cell's. |
| `layer` | The layer pushed (0-based; -1 for the baseline). |
| `alpha` | The push as a fraction of the layer's typical hidden-state norm (grid.json); one strength has another alpha at each layer. |
| `setting_id` | The steer setting (its grid.json), e.g. `real-c1-mean-L32-a0.06-p1gen-plus`; `baseline` = no push; in e5_settings.csv also `<cell>:controls` for every finished cell (`L24-a0.08-p1gen:controls`, the cell named as the steer stage names it): per paper the mean over the cell's controls (random directions and label-shuffled vectors; `evaluate/results.controls_mean`), a condition of its own with its mean, effect and interval, never a control of the ranks. |
| `method`, `aggregation` | The vector's method (`c1`) and how the per-paper differences were averaged (`mean`, `wmean`, `median`, `pca`); `none` for a random direction, the baseline and a `<cell>:controls` condition. |
| `n` | Papers of the group with the metric under the setting and under the baseline (the baseline's row: papers with the metric; a `<cell>:controls` row: papers with a control value and a baseline value). A NaN value leaves its paper out. |
| `effect` | Mean over the papers of (metric under the setting - metric without a push), paired per paper against the row's run's baseline; 0 for the baseline. E.g. 0.01 on `info`: on average 1 more true author named per 100 true authors. The figures draw it x 100. |
| `ci_low`, `ci_high` | 95% percentile bootstrap interval of `effect` over base.yaml `analysis.n_bootstrap` resamples of the papers of the group with replacement (seed `analysis.bootstrap_seed`; papers are the unit, not author blocks: the 566 known tune papers of split v3 fall in 564 blocks); [0, 0] for the baseline. |
| `rank_in_cell` | How many of the cell's own controls (its random directions and the label-shuffled vector of its method, steer `own_controls`) reach the vector's effect: 0 = it beats them all. |
| `n_controls_in_cell` | The cell's own controls with an effect (5 in the design). |
| `p_cell` | (rank_in_cell + 1) / (n_controls_in_cell + 1): 1/6 when the vector beats all 5, the smallest possible. |
| `rank_pooled`, `n_controls_pooled` | The same against the own controls of the same strength and position in every finished cell of the same run whose layer is within `pool_layers` of the vector's (its cell included; never another run's): 25 controls once the 5 layers are finished, fewer before; `p_pooled` 1/26 when it beats all 25. |
| `pooled_layers` | The finished layers whose controls were pooled, e.g. `30;31;32;33;34` (only `32` while its neighbours are still to come). |
| `p_pooled` | The same against the own controls of the same strength and position in every finished cell of the same run whose layer is within `pool_layers` of the vector's (its cell included; never another run's): 25 controls once the 5 layers are finished, fewer before; `p_pooled` 1/26 when it beats all 25. |

`e5_settings.csv`:

| Column | Meaning |
|---|---|
| `run` | The steer run the row is from (its plain reference, `steer/<date>_<model>_<tag>`): every effect is against that run's own baseline; a look may read several runs (the A100 and the H200 run), each holding other layers. |
| `group` | The papers of the row: `all` (every paper the steer run answers), or one paper group of the steer run's split (`known`, `notsure`, `recalled`, `unknown`). |
| `metric` | The panel's measure of an answer that the row's numbers are about (experiment `grid.metrics`; shared metrics README): `info` (share of the true authors named), `m` (true authors named), `h` (made-up names), `n_names` (names written). |
| `setting_id` | The steer setting (its grid.json), e.g. `real-c1-mean-L32-a0.06-p1gen-plus`; `baseline` = no push; in e5_settings.csv also `<cell>:controls` for every finished cell (`L24-a0.08-p1gen:controls`, the cell named as the steer stage names it): per paper the mean over the cell's controls (random directions and label-shuffled vectors; `evaluate/results.controls_mean`), a condition of its own with its mean, effect and interval, never a control of the ranks. |
| `kind` | What the setting pushes: `real` (a vector built from the labels), `random` (a random direction of the same norm, a control), `shuffled` (the vector built from shuffled labels, a control), `baseline` (no push), `controls` (the `<cell>:controls` condition). |
| `method`, `aggregation` | The vector's method (`c1`) and how the per-paper differences were averaged (`mean`, `wmean`, `median`, `pca`); `none` for a random direction, the baseline and a `<cell>:controls` condition. |
| `seed` | A control's seed (random directions 1-4; a shuffled vector, its shuffle); 0 for a real vector, the baseline and a `<cell>:controls` condition. |
| `layer` | The layer pushed (0-based; -1 for the baseline). |
| `alpha` | The push as a fraction of the layer's typical hidden-state norm (grid.json); one strength has another alpha at each layer. |
| `strength` | The push in multiples of the natural norm of the source's mean vector at the layer (1, 2, 4, 6, 8, 16), the same at every layer, so cells of one strength can be pooled; a run with explicit alphas: the alpha. Empty for the baseline; a `<cell>:controls` condition has its cell's. |
| `position` | Where the push is added (`p1_and_generated`: the last prompt token and every generated token, as in CAA). |
| `sign` | 1 = the vector pushed as it is (+v), -1 = its opposite (-v); 0 for the baseline; empty for a `<cell>:controls` condition. Only +v real vectors are ranked. |
| `n` | Papers of the group with the metric under the setting and under the baseline (the baseline's row: papers with the metric; a `<cell>:controls` row: papers with a control value and a baseline value). A NaN value leaves its paper out. |
| `mean` | Mean of the metric under the setting over those papers (a `<cell>:controls` row: the mean of the per-paper control means). |
| `effect` | Mean over the papers of (metric under the setting - metric without a push), paired per paper against the row's run's baseline; 0 for the baseline. E.g. 0.01 on `info`: on average 1 more true author named per 100 true authors. The figures draw it x 100. |
| `ci_low`, `ci_high` | 95% percentile bootstrap interval of `effect` over base.yaml `analysis.n_bootstrap` resamples of the papers of the group with replacement (seed `analysis.bootstrap_seed`; papers are the unit, not author blocks: the 566 known tune papers of split v3 fall in 564 blocks); [0, 0] for the baseline. |

`e5_controls.csv`:

| Column | Meaning |
|---|---|
| `run` | The steer run the row is from (its plain reference, `steer/<date>_<model>_<tag>`): every effect is against that run's own baseline; a look may read several runs (the A100 and the H200 run), each holding other layers. |
| `group` | The papers of the row: `all` (every paper the steer run answers), or one paper group of the steer run's split (`known`, `notsure`, `recalled`, `unknown`). |
| `metric` | The panel's measure of an answer that the row's numbers are about (experiment `grid.metrics`; shared metrics README): `info` (share of the true authors named), `m` (true authors named), `h` (made-up names), `n_names` (names written). |
| `position` | Where the push is added (`p1_and_generated`: the last prompt token and every generated token, as in CAA). |
| `strength` | The push in multiples of the natural norm of the source's mean vector at the layer (1, 2, 4, 6, 8, 16), the same at every layer, so cells of one strength can be pooled; a run with explicit alphas: the alpha. Empty for the baseline; a `<cell>:controls` condition has its cell's. |
| `layer` | The layer pushed (0-based; -1 for the baseline). |
| `alpha` | The push as a fraction of the layer's typical hidden-state norm (grid.json); one strength has another alpha at each layer. |
| `n_controls` | The cell's controls with an effect (random directions and label-shuffled vectors). |
| `control_mean`, `control_sd`, `control_min`, `control_max` | Their effects' mean, standard deviation (NaN with fewer than 2), smallest and largest. Read along the layers at one strength: a drift with the layer means the controls should not be pooled there. |
| `random_mean`, `shuffled_mean` | The mean effect of the random directions alone, and of the label-shuffled vectors alone. |
