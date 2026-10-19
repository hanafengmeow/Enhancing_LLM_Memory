# analysis -- what a finished run shows (a side stage, not a pipeline step)

## What it does

Computes the entries of the analysis plan ([docs/discussions/analysis/README.md](../../../../docs/discussions/analysis/README.md),
decided with the user on 2026-10-15) from one filter run of plan v3 (a measure run) and, for A2, a second filter run;
E5, a run of its own, from the shard folders of a steer run still being written (below). Nothing is labelled or decided here: the recall level, the multiple-choice outcome and the groups are the label stage's
own rules, called through `stages/label/results.py` (`recall_levels`, `label_papers`, `pass_agreement`), and every
answer is scored by the shared panel (`authorship/metrics/panel.py`). The conclusions are written by hand under each
entry of the plan, not here.

| Entry | File | What it computes | Code |
|---|---|---|---|
| A1 | `a1.csv` | Per citation bin: papers naming at least one true author, the shares R0 / R1 / R2, mean M, H, U, Info, Truth. | open_answers.py |
| A2 | `a2.csv` | The papers of both runs: same recall level, same text, the 3 x 3 transitions (both answers scored by today's panel). | open_answers.py |
| B1 | `b1.csv` | The share of each parse class (refusal, cut_off, ...) and the number of names. | open_answers.py |
| B2 | `b2.csv` | The made-up names written most often across papers (top base.yaml `analysis.top_names`). | open_answers.py |
| B3 | `b3.csv` | Near misses: a made-up name with the surname of a true author not named. | open_answers.py |
| B4 | `b4.csv`, `b4_positions.csv` | FA@1 vs any true author first; the position of each match in the model's list and in the true list. | open_answers.py |
| C1 | `c1.csv` | Answers cut at the token limit, per team size (base.yaml `analysis.team_sizes`). | open_answers.py |
| C2 | `c2.csv` | Answers that ended with the end-of-turn token (`stop`), were cut (`length`), or neither. | open_answers.py |
| C3 | `c3.csv` | The noise re-run: text changed, recall level changed. | open_answers.py |
| D1 | `d1.csv` | Per bin: papers passing the team question (a >= 3; strong a = 4), mean a and mean p(true). | mc.py |
| D2 | `d2.csv` | Letter bias: each letter's chosen share and mean probability, accuracy per position of the true list. | mc.py |
| D3 | `d3.csv` | team vs team_b on the sampled papers: pass agreement and Cohen's kappa. | mc.py |
| D4 | `d4.csv` | The known group (R0 or R1 and a pass) per bin, also under the tightened rule. | mc.py |
| E4 | `e4.csv` | Per vectors run, vector, layer: the share of tune papers whose stored contrast lies along the vector, for known papers, unknown papers that chose the same false team in >= 3 orders, and the other unknown papers ("true" or "what the model picks"?). | vector_states.py |
| E5 | `e5.csv`, `e5_settings.csv`, `e5_controls.csv` | A partial look at a steer run still being written (a run of its own, below): per finished setting the paired effect against the baseline (all papers and per group); per real vector of a finished cell its rank among the cell's own controls and among the controls of the same strength pooled over the finished layers within `pool_layers`; per finished cell the controls' effects (do they change with the layer?). | steer_partial.py |

`inputs.py` loads every input once (and records what is missing), `pipeline.py` checks the runs and calls the
entries, `report.py` writes the files.

**E5, a partial look at a steer run.** E5 reads no filter run: `steer_run` (the plain id, `steer/<date>_<model>_<tag>`)
and `shards` N name the N shard folders `<run id>.shard<K>of<N>/` of a steer run in answers mode that is still being
written (common/shards.py). Each shard runs every setting on its share of the papers, the settings cell by cell (a cell
= layer x strength x position: its real vectors, then its controls; the baseline first). A setting is **finished** when
every shard holds a row for every paper of its share (the papers the steer run chose: its split, parts, groups and limit
from run.json, `split/results.papers_of`, then `common/shards.take_shard`); one still being written in any shard is left
out and counted (`partial.n_being_written`). A cell is finished when every setting of it in grid.json is; a cell with
one control missing is not read. The effects are the steer stage's own (`steer/results.accumulate_effects`, paired per
paper; a (paper, setting) written twice counts once; a NaN value leaves that paper out of that metric), the ranks too
(`own_controls`, `rank_among_controls`). Worked example: at strength x1, layers 31-35 finished: the mean vector of
layer 33 is ranked among the 5 controls of its cell (`rank_in_cell` 0: none reaches it, `p_cell` 1/6) and among the
25 controls of layers 31-35 (`rank_pooled` 1, `p_pooled` 2/26); with only layer 32 finished near it (the run goes
0, 32, 16, 48, 8, ... and fills in the neighbours late), its pooled controls are its cell's 5. A partial look, no
conclusion: tune ranks the settings and test confirms them.

**Missing inputs.** An entry whose input is missing (no multiple-choice rows yet, no noise file, a compare run that
does not exist, is not complete, used another model or another papers file, a column the run did not write) is
skipped: its reason is in README.md and run.json (`skipped`), and the other entries are written. A filter run that is
not complete is refused unless `allow_partial: true` (a first look at a run still being written); the run's README
then says "partial: N papers" and every share is over the papers answered so far.

**Scored again.** A filter run stores the panel's columns (parse class, names, M, H, U, HR2, FA@1, ...) but not the
names behind the counts, nor Info and Truth. The stage scores every stored answer again with today's panel and its
stored finish reason (`answer_matches` for the names) and **uses the panel's values everywhere** (the first answers,
the noise re-run and the compare run: one scorer for every table; the recall level is the label rule on the panel's
m and hr2). The stored m, h, u, hr2 are compared with the panel's, and run.json counts the answers where one differs
(`checks.open_answers.n_rescore_mismatch`; the noise rows under `checks.open_answers.noise`): 0 unless the scorer
changed since the run, or a row is broken (a NaN count). A count above 0 means a label run built from the stored
counts (the label stage reads them as stored) would place some papers in other groups than D4 shows; on the 10/5
OpenRouter rows, scored the old way, 52 of 9,108 differ (checked 2026-10-15). The compare run's answers are scored
by the same panel (no finish reason: the old runs stored none), so A2 compares answers, not scorers.

## Reads

| Input | How |
|---|---|
| A filter run of plan v3 (measure), by run id: `open_results.jsonl`, `mc_results.jsonl`, `open_results_noise.jsonl` | `stages/filter/results.py` (`load_measure_open`, `load_measure_mc`, `load_noise_rows`); checked: exists, `settings.mode` measure, `settings.papers_sha256` = today's papers file, complete (or `allow_partial`) |
| The compare run (A2), by run id: its `open_results.jsonl` | `stages/filter/results.load_open_answers`; checked by `common/upstream.check_upstream` (complete, the same model), and its papers file |
| Vectors runs (E4), by run id: `states_tune.pt` and `vectors_*.pt` | `stages/vectors/results.py` (`load_states`, `load_vectors`); checked by `common/upstream.check_upstream` (complete) and the filter run's model; `states_tune.pt` is not in git (about 1 GB): E4 runs where the clone holds it (the cluster, as a CPU job) |
| `data/prepared/papers_9108.csv` | `authorship/papers.load_candidate_papers` (title, citation bin, field, true authors) |
| `config/base.yaml` -> `analysis` | `n_examples`, `top_names`, `team_sizes`, `n_bootstrap`, `bootstrap_seed` (every key required, no other); the label thresholds come from `label` through the label stage |
| E5: the N shard folders of a steer run, by its plain run id: `run.json`, `grid.json`, `answers.jsonl` (or `.gz` once a shard is complete) | `stages/steer/results.py` (`load_grid`, `iter_rows`: a torn last line, the one being written, is left out); checked: every shard exists, is shard K of N (`common/shards.shard_of_card`) of a steer run in answers mode, has the settings of shard 1 but the shard and the same grid.json (`common/shard_merge.check_identical`); its rows are only of papers of its share; the baseline is finished in every shard |
| E5: the steer run's split (`data/splits/<name>/split.csv`) | `stages/split/results.py` (`load_split`, `papers_of`); refused unless its sha256 is the run's `split_sha256` |

## Writes

`data/runs/analysis/<date>_<model>_<tag>/` (the model of the filter run):

| File | What |
|---|---|
| `<entry>.csv` | One table per entry computed (`a1.csv` ... `d4.csv`; B4 also `b4_positions.csv`); columns below. Per-bin tables have one row per citation bin present, in base.yaml order, then `all`. |
| `examples.md` | For the A, B and D entries, `n_examples` papers evenly spaced through the papers that show what the entry counts: title, bin, true authors (as stored, and as the model sees them in a multiple-choice option: "initial. surname"), the model's raw answer, the panel's counts of it (parse class, M, H, U, HR2, Info) and the entry's note (e.g. the near-miss pairs, a and p(true)). |
| `README.md` | Written by the code: the runs read, partial or not, the skipped entries and why, each entry's question and table, and every file written with each column's meaning (read from the Metrics table below, the one place they are defined). |
| `run.json` | Settings (the runs, the entries, `allow_partial`, base.yaml `analysis`, the papers file's sha256), `upstream_runs`, `inputs` (every file read with its sha256), `entries_done`, `skipped`, `missing_inputs`, `partial` (null, or the filter run's status and the papers read), `checks` (`open_answers`: the rows read, those of no paper in the papers file, `n_rescore_mismatch`, the same three for the noise rows under `noise`; then each entry's counts). |

An E5 run writes `e5.csv`, `e5_settings.csv`, `e5_controls.csv`, a short `README.md` (the shards read, that it is a
partial look with no conclusion, the papers per group, the finished cells per position and strength, how many controls
were pooled, every column) and `run.json`: settings `steer_run`, `shards`, `entries` [E5], `metrics`, `pool_layers`;
`upstream_runs` = the shard folders; `inputs` = the split and each shard's grid.json with their sha256 (the growing
answers files have no fixed sha256: their rows read are in `partial`); `partial` = per shard its status, rows read and
repeated (paper, setting) pairs, `n_settings` (the baseline included), `n_finished`, `n_being_written` (rows in some
shard, not finished), `n_not_started`, `n_cells`, `n_cells_finished`, `finished_cells` (layer, strength, position, in the
run's order), `n_papers`, `n_papers_by_group`, `split`; `checks.E5` = rows read, repeated, baseline papers.

## Metrics

A share is a fraction (0-1) and NaN when its denominator is 0. M, H, U, HR2, Info, Truth, FA@1, `parse_class`,
`first_is_any_true`, `first_author_anywhere` are the panel's (shared metrics README); R0 / R1 / R2, a, the outcomes and
the groups are the label stage's (`stages/label/README.md`).

| Column | File | Meaning |
|---|---|---|
| `bin` | per-bin tables | Citation bin, or `all` (every paper). |
| `n` | per-bin tables, c1.csv | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `named_share` | a1.csv | Share of papers with M >= 1 (at least one true author named). |
| `r0_share`, `r1_share`, `r2_share` | a1.csv | Share of papers at recall level R0 (M = 0), R1 (M >= 1, HR2 > 0.5), R2 (HR2 <= 0.5). |
| `mean_m`, `mean_h`, `mean_u`, `mean_info`, `mean_truth` | a1.csv | Means of M, H, U, Info and Truth (Info NaN when M + U = 0 is left out). |
| `same_level_share` | a2.csv | Share of the papers of both runs whose recall level is the same. |
| `identical_text_share` | a2.csv | Share whose answer text is the same (surrounding whitespace stripped). |
| `n_R0_R0`, `n_R0_R1`, `n_R0_R2`, `n_R1_R0`, `n_R1_R1`, `n_R1_R2`, `n_R2_R0`, `n_R2_R1`, `n_R2_R2` | a2.csv | Papers by level in the compare run (first) and in this run (second): `n_R0_R1` = R0 on 10/5, R1 now. |
| `clean_list_share`, `preamble_share`, `refusal_share`, `empty_share`, `cut_off_share` | b1.csv | Share of answers of each parse class. |
| `mean_n_names` | b1.csv | Mean number of names over all answers. |
| `mean_n_names_listed` | b1.csv | Mean number of names over the answers with at least one. |
| `rank` | b2.csv | 1 = the made-up name found in the most papers. |
| `name` | b2.csv | The made-up name as written (whitespace normalised). |
| `n_papers` | b2.csv | Papers whose answer has the name among its made-up names. |
| `n_mentions` | b2.csv | Times it was written (a paper may write it twice). |
| `n_bins` | b2.csv | Citation bins of those papers. |
| `first_paper_id` | b2.csv | The first such paper in the run's file. |
| `n_with_made_up` | b3.csv | Papers with at least one made-up name (H >= 1). |
| `n_near_miss_papers`, `near_miss_share` | b3.csv | Papers with at least one near miss, and their share of `n_with_made_up`. A near miss: a made-up name whose surname (the project's identity key, `authorship/names.shown_key`, without its initial: "P. van Gelderen" -> gelderen, "Sanghyun (Hugh) Kim" -> kim) is the surname of a true author not named (in `unretrieved`), e.g. "J. Smith" for the true "A. Smith"; the surname of a true author who is named does not count. |
| `n_made_up_names`, `n_near_miss_names`, `near_miss_name_share` | b3.csv | Made-up names, those that are near misses, and their share. |
| `n_with_names` | b4.csv | Papers whose answer has at least one name; the three shares below are over them. |
| `fa1_share`, `first_is_any_true_share`, `first_author_anywhere_share` | b4.csv | Share whose first name is the first true author / any true author / that name the first true author anywhere. |
| `n_matched` | b4.csv | Matched pairs (model's name, true author) behind M. |
| `mean_model_position`, `mean_true_position` | b4.csv | Mean 1-based position of a matched name in the model's list and of its author in the true list. |
| `matched_at_model_pos1_share` | b4.csv | Share of the matched pairs written as the model's first name. |
| `model_position`, `true_position`, `n_pairs` | b4_positions.csv | Matched pairs with the matched name at that position of the model's list and its author at that position of the true list (pairs whose name is not found in the list are left out; run.json `checks.B4.n_pairs_not_in_names`). |
| `team_size` | c1.csv | Team-size bin (number of true authors; base.yaml `analysis.team_sizes`: 1, 2-3, 4-8, 9-20, which cover every team size of papers_9108.csv; the bins must be in rising order and disjoint, `pipeline.check_team_sizes`), `other` outside them, then `all`. |
| `n_cut`, `cut_share` | c1.csv | Answers cut at the token limit (`finish_reason` length) and their share. |
| `mean_n_tokens` | c1.csv | Mean tokens of the answers. |
| `n_stop`, `stop_share` | c2.csv | Answers that ended with the end-of-turn token (`finish_reason` stop). |
| `n_length`, `length_share` | c2.csv | Answers cut at the token limit. |
| `n_other` | c2.csv | Answers with any other or no finish reason. |
| `n_changed`, `changed_share` | c3.csv | Re-answered papers whose text differs from the first answer (compared again here). |
| `n_level_changed`, `level_changed_share` | c3.csv | Re-answered papers whose recall level differs (both answers scored by today's panel). |
| `n_flag_mismatch` | c3.csv | Rows whose stored `changed` disagrees with the text comparison (0 expected). |
| `vectors_run` | e4.csv | The vectors run read (its reference). |
| `vector` | e4.csv | The stored vector: an aggregation (`mean`, `median`, `pca`, ...) or a label-shuffled control (`shuffled<seed>`). |
| `kind` | e4.csv | `real` (built from the labels) or `shuffled` (the null). |
| `layer` | e4.csv | The layer of the state and of the vector (0-based). |
| `subset` | e4.csv | `known` (known tune papers), `unknown_same_false_team` (unknown tune papers whose multiple choice chose the same false team in at least 3 orders: the label stage's `mc_team_consistent_wrong`), `unknown_other` (the other unknown tune papers); the groups are the split's, as states_tune.pt stores them. A run before 2026-10-18 wrote `target`, `control_same_false_team`, `control_other`; `results.load_entry` reads them as today's. |
| `separation` | e4.csv | Share of the subset's papers whose contrast (pos - neg: the state at the answer letter when it names the true list, minus when it names a false list, averaged over the three false lists) has a positive dot product with the vector; 0.5 = chance. |
| `ci_low`, `ci_high` | e4.csv | 95% percentile interval of `separation` over base.yaml `analysis.n_bootstrap` resamples of the subset's papers (seed `analysis.bootstrap_seed`). |
| `mean_projection` | e4.csv | Mean dot product of the subset's contrasts with the vector (unit length). |
| `group` | e5.csv, e5_settings.csv, e5_controls.csv | The papers of the row: `all` (every paper the steer run answers), or one paper group of the steer run's split (`known`, `notsure`, `recalled`, `unknown`). |
| `metric` | e5.csv, e5_settings.csv, e5_controls.csv | The panel's measure of an answer that the row's numbers are about (experiment `grid.metrics`; shared metrics README): `info` (share of the true authors named), `m` (true authors named), `h` (made-up names), `n_names` (names written). |
| `setting_id` | e5.csv, e5_settings.csv | The steer setting (its grid.json), e.g. `real-c1-mean-L32-a0.06-p1gen-plus`; `baseline` = no push. |
| `kind` | e5_settings.csv | What the setting pushes: `real` (a vector built from the labels), `random` (a random direction of the same norm, a control), `shuffled` (the vector built from shuffled labels, a control), `baseline` (no push). |
| `method`, `aggregation` | e5.csv, e5_settings.csv | The vector's method (`c1`) and how the per-paper differences were averaged (`mean`, `wmean`, `median`, `pca`); `none` for a random direction and the baseline. |
| `seed` | e5_settings.csv | A control's seed (random directions 1-4; a shuffled vector, its shuffle); 0 for a real vector and the baseline. |
| `sign` | e5_settings.csv | 1 = the vector pushed as it is (+v), -1 = its opposite (-v); 0 for the baseline. Only +v real vectors are ranked. |
| `layer` | e5.csv, e5_settings.csv, e5_controls.csv | The layer pushed (0-based; -1 for the baseline). |
| `alpha` | e5.csv, e5_settings.csv, e5_controls.csv | The push as a fraction of the layer's typical hidden-state norm (grid.json); one strength has another alpha at each layer. |
| `strength` | e5.csv, e5_settings.csv, e5_controls.csv | The push in multiples of the natural norm of the source's mean vector at the layer (1, 2, 4, 6, 8, 16), the same at every layer, so cells of one strength can be pooled; a run with explicit alphas: the alpha. Empty for the baseline. |
| `position` | e5.csv, e5_settings.csv, e5_controls.csv | Where the push is added (`p1_and_generated`: the last prompt token and every generated token, as in CAA). |
| `n` | e5.csv, e5_settings.csv | Papers of the group with the metric under the setting and under the baseline (the baseline's row: papers with the metric). A NaN value leaves its paper out. |
| `mean` | e5_settings.csv | Mean of the metric under the setting over those papers. |
| `effect` | e5.csv, e5_settings.csv | Mean over the papers of (metric under the setting - metric without a push), paired per paper; 0 for the baseline. E.g. 0.01 on `info`: on average 1 more true author named per 100 true authors. |
| `rank_in_cell` | e5.csv | How many of the cell's own controls (its random directions and the label-shuffled vector of its method, steer `own_controls`) reach the vector's effect: 0 = it beats them all. |
| `n_controls_in_cell` | e5.csv | The cell's own controls with an effect (5 in the design). |
| `p_cell` | e5.csv | (rank_in_cell + 1) / (n_controls_in_cell + 1): 1/6 when the vector beats all 5, the smallest possible. |
| `rank_pooled`, `n_controls_pooled`, `p_pooled` | e5.csv | The same against the own controls of the same strength and position in every finished cell whose layer is within `pool_layers` of the vector's (its cell included): 25 controls once the 5 layers are finished, fewer before; `p_pooled` 1/26 when it beats all 25. |
| `pooled_layers` | e5.csv | The finished layers whose controls were pooled, e.g. `30;31;32;33;34` (only `32` while its neighbours are still to come). |
| `n_controls` | e5_controls.csv | The cell's controls with an effect (random directions and label-shuffled vectors). |
| `control_mean`, `control_sd`, `control_min`, `control_max` | e5_controls.csv | Their effects' mean, standard deviation (NaN with fewer than 2), smallest and largest. Read along the layers at one strength: a drift with the layer means the controls should not be pooled there. |
| `random_mean`, `shuffled_mean` | e5_controls.csv | The mean effect of the random directions alone, and of the label-shuffled vectors alone. |
| `n_complete` | d1.csv | Papers with all four team orders (the others are `incomplete`, no outcome). |
| `n_pass`, `pass_share` | d1.csv | Papers passing (a >= 3 of 4 orders, label rule), and their share of `n_complete`. |
| `n_strong`, `strong_share` | d1.csv | Papers with a = 4, and their share of `n_complete`. |
| `mean_a`, `mean_p_true` | d1.csv | Mean a and mean probability of the true letter over the complete papers. |
| `pass_share_tight` | d1.csv | Share passing under the tightened rule (a = 4 and p(true) >= 0.5). |
| `kind` | d2.csv | Multiple-choice kind (team, team_b, coauthor). |
| `letter` | d2.csv | A-D, or `none` (no letter found: `chosen` empty). |
| `n_orders` | d2.csv | Orders of the kind. |
| `n_chosen`, `chosen_share` | d2.csv | Orders whose stored `chosen` (the argmax letter) is this letter, and their share (0.25 each without bias). |
| `mean_prob` | d2.csv | Mean probability of the letter over the orders. |
| `n_true_here`, `accuracy_true_here` | d2.csv | Orders whose true list sat at this letter, and the share of them answered right (stored `correct`). |
| `n_second_draw`, `n_compared`, `n_both`, `n_one`, `n_neither`, `pass_agree_rate`, `pass_kappa`, `strong_both_share` | d3.csv | The label stage's second-draw agreement (`stages/label/README.md`): papers with team_b orders, those compared, passing under both / one / neither draw, the share that agree, Cohen's kappa, the share strong under both. |
| `n_known`, `known_share` | d4.csv | Papers in the known group (R0 or R1 and a pass) and their share of `n` (a run before 2026-10-18: `n_target`, `target_share`, renamed by `results.load_entry`, like the columns below). |
| `n_known_r0`, `n_known_r1` | d4.csv | Known papers at R0 and at R1. |
| `n_unknown`, `n_recalled`, `n_notsure` | d4.csv | Papers in the other groups (old: `n_control`, `n_guard`, `n_excluded`). |
| `n_known_tight`, `known_share_tight` | d4.csv | The known group under the tightened rule (`group_tight`). |

Worked example (B3, B4). True authors "A. Smith; B. Jones", answer "J. Smith; B. Jones": M = 1, H = 1, U = 1;
"J. Smith" is a near miss of "A. Smith"; the matched pair (B. Jones, B. Jones) sits at position 2 of the model's
list and 2 of the true list, so FA@1 = 0 and first_is_any_true = 0.

## How to run

CPU, laptop, a few minutes for 9,108 papers:

```bash
.venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_v3_step1.yaml
.venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_v3_step1.yaml --allow-partial --tag first-look   # a run still being written
.venv/bin/python scripts/analysis/run.py --filter-run filter/<run id> --entries A1 B3 --tag b3-only
```

E5 reads the steer run's rows, which are in the cluster's clone only while the run goes: a CPU job there (it reads every
shard's answers three times, as streams: the settings finished, then the effects per group, then over all papers):

```bash
scripts/cluster/submit.sh --gpu none --hours 1 --mem 32G --name analysis-steer-partial scripts/analysis/run.py \
    --exp config/experiments/analysis_steer_partial_full2_knr.yaml            # a second look the same day: add --tag <new tag>
```

The experiment file (`stage: analysis`) may hold `description`, `tag`, `filter_run`, `compare_run`, `vectors_runs`,
`steer_run` and `grid` with `entries` and `allow_partial` (a filter run) or `entries` [E5], `shards`, `metrics` (panel
metrics of steer/results.METRICS answers) and `pool_layers` (a steer run; all three required); any other key is refused.
Flags (`--steer-run`, `--shards`) override it. A finished run is never rewritten (a new `--tag`).
