# evaluate (Step 4; docs/experiment_design.md steps 6-7, CPU) -- the statistics of the tune and test steer runs

## What it does

Reads steer runs made with full answers (mode `answers`), joins every answer with the paper's labels
(group, recall level, multiple-choice outcome, citation bin), its part in the split and whether it
shares an author key with a build paper, adds the chance-corrected M, and writes, per condition (a
setting of the run: the real vector, -v, the baseline, the random and shuffled controls) and group:

| Table | What |
|---|---|
| `groups.csv` | the metric panel means per condition x group x variant (every paper = `all`; `known`, `recalled`, `unknown`; known papers also by outcome `known:strong` / `known:pass` and by recall level `known:R0` / `known:R1`) |
| `bins.csv` | the same per citation bin (the curves over citations; groups without the `:` subgroups) |
| `papers.csv` | one row per paper and condition: the panel (its strict variant included), the chance-corrected M, the labels, the paper's part and author block of the split, and the effect `d_<metric>` against the baseline of the same paper |
| `tests.csv` | for every real **+v** setting, group, variant and metric: the paired permutation test against the baseline (statistic = the mean paired difference; p from random sign flips of whole **author blocks**, the unit of the split: the papers of one block keep their signs together, the observed statistic counted so p is never 0; a percentile bootstrap interval that resamples the same author blocks: the papers of one block are drawn together, so papers sharing an author are not counted as independent, plan v3 section 8), the rank of its effect among the effects of **the controls of its own cell** (same layer, alpha and position, named in `cell`: a setting counts only against its own controls, plan v3 section 1.6), the shares of papers helped and hurt; the same paired test against each random or shuffled control of the run; and against its own **-v** (the sign control: the paired difference +v minus -v, `comparison` = the -v id). -v is never tested as a setting of its own; it stays a condition of the other tables, and is never the headline |
| `known_minus_unknown.csv` | for every real **+v** setting, variant and metric: the effect on the known papers minus the effect on the unknown papers (plan v3 section 8: the gain on the known papers must exceed the gain on the unknown ones, the plan's "target gain above the control gain"), with a percentile interval over author-block resamples; over all papers, **matched within citation bins** (the unknown papers weighted to the known papers' bin mix, so a difference that only follows fame cancels), and within each bin (`stats.group_difference`, `tables.difference_table`) |
| `bin_intervals.csv` | the curves over citation bins with error bars (figure A, 2026-10-22): for every condition, the groups of `bins.csv`, every bin in order and every metric, the mean over the bin's papers with its percentile bootstrap interval over author blocks (the same resampling as `tests.csv`). One condition more than the other tables: for every real **+v** setting, `<setting id>:controls` (kind `controls`), the mean per paper over the controls of the setting's own cell (the set its `rank` in `tests.csv` counts against), so the third curve of a figure says what a random direction of the same norm at the same place did |
| `figures/bins_<metric>_<group>_<setting id>.png` (`bins_<metric>_<group>_<steer run id>_<setting id>.png` when the run read several steer runs) | per real **+v** setting, the curve of `m` and of `info` on the known papers and of `m` on the recalled papers (variant `all`), only when that metric has rows: the baseline (dark grey), the setting (in colour, named in words from its steer run's grid.json and its vectors run, e.g. "mean vector, layer 24, 2x natural norm", the share of the hidden-state norm in figures/README.md, or there "the multiple of the natural norm is not known (<why>)" when the run card or the reference method's vectors run is not here; by its id when that grid.json is not here, as figures/README.md then says; the title names the steer run when the table holds several) and `<setting id>:controls` (grey, dashed), with the intervals of `bin_intervals.csv` as error bars, drawn at `plots.SLIDE_WIDTH` with every text >= 11 pt (rules/figures.md), two rows of one bin refused, drawn by `figures.py` from the written csv after the tables (never inside report.py), `figures/README.md` naming the commit that drew them (common/plots.stamp); `scripts/figures.py <run>` draws them again from the run's own csv (figures/ is the one part of a finished run that may be redrawn, data.md); listed in the run's README |
| `rescues.csv` | per condition but the baseline (the real vectors, -v, the random and shuffled controls), group (as `groups.csv`) and variant: the papers rescued (M 0 under the baseline, above 0 under the condition) and lost (the reverse), the net change of M, and the rescued papers by the best match level of their names (`rescued_L1` exact ... `rescued_L4` surname + first initial; the levels are read from the stored answer with the panel's matcher, `answer_matches`). Worked example: the per-paper check of layer 24 on 2026-10-21 found 15 known papers rescued at 2x, 13 of them by surname + initial only: here `n_rescued` 15, `rescued_L4` 13 |
| `proxy.csv`, `proxy_rule.json` | the proxy check (`proxy.py`; only with `proxy` in the grid): per setting the steer score run kept, the fast score's effect, its z within the cell and its rank against the generation deltas; the correlations and the pre-registered rule's outcome, on the z ranking (which decides) and on the raw effect |

**The proxy check** (plan v3 sections 5 and 7; not in the current design, which has no screens, docs/experiment_design.md;
the code stays): the screens rank thousands of settings
by the fast score S2 (`margin_all`, teacher forcing) because full generation is 20 times slower. The check
asks whether S2 ranks settings the way full generation does. Its input is one steer run of mode `answers`
that continued (`from_run`) a score run whose keep rule was `spread` (the top, middle and bottom real
settings by S2 and some controls, so the S2 effects cover the whole range). For each kept setting,
`proxy.csv` holds the S2 effect recomputed from the score run's shards on the **known** papers of the
answers run (the screens select on the known papers only), its **z within the cell** (`z_cell` of the score run's
kept settings: the effect minus the mean effect of the random controls of the same layer, strength and
position, divided by their standard deviation), the setting's rank in the score run, and the generation
deltas against the baseline on the same papers (delta Info, delta H, delta n_names, delta FA@1, the
first_is_any_true gain). **The rule is read on the z ranking**, because the screens rank by z within the
cell, and the two rankings differ when the controls' spread differs between layers (user, 2026-10-14,
audit STE-F2). Worked example: setting a sits in a cell whose controls spread widely (effect 1.0, z 1.0),
b and c in tight cells (effects 0.6 and 0.5, z 6 and 5); if generation gains most under b and c, the top-2
by z are b and c and the correlation with delta Info is 0.66 (S2 is the selector), while by the raw effect
the top-2 are a and b and the correlation is 0.14. `proxy_rule.json` holds, on the z ranking (`_z`, which
decides) and next to it on the raw S2 effect (`_effect`, reported only): the Spearman rank correlation with
each delta over the kept settings (every setting, the controls included: they widen the range), the top
`k_top` **real** settings, whether they hold the top `k_top_delta` **real** settings by delta Info (the
controls are excluded from the top condition: the question is which real vectors the screen would pick),
and whether the correlation reaches the threshold; and the line "top-4 by S2 (z within the cell) contains
the top-2 by delta Info: yes/no; by the raw S2 effect: yes/no". **Pre-registered rule (2026-10-14):** on
the z ranking, the correlation with delta Info is at least 0.5 **and** the top-4 contain the top-2 by delta
Info -> the screen selects on S2 (mode `score`, metric `margin_all`); otherwise the screen selects on the
first-name generation score (mode `first_name`, metric `first_is_any_true`, the panel's name). The rule's
four values (`k_top` 4, `k_top_delta` 2, `min_correlation` 0.5, `delta` `d_info`) are written in
the experiment file's `grid.proxy` and nowhere else (no default in code or base.yaml: `proxy: true`
without them is refused, `proxy.read_rule`), and recorded in run.json. **Same papers:** z comes from the
score run (its known papers), the deltas from the answers run; the S2 effects recomputed on the answers run's
known papers must equal the effects the score run kept, else the two runs held different papers and the check
is refused (`proxy.check_same_papers`; so is a score run that kept its settings by another metric than
`margin_all`). **No spread:** when the range of delta Info over the settings is below 1e-6 (no setting
changed generation at all, run sheet segment 3b: the strengths are too small), the rule cannot be read:
`selector` is `first_name`, `reason` is `no spread`, and every correlation that cannot be computed is
`null` (strict JSON, never NaN).

**Known minus unknown** (the plan's "target minus control"; plan v3 section 8; audit STE-F5): the unknown group
(cannot say the authors and fails the multiple choice) is the one the multiple choice did not predict to gain, so
a push that only makes the model name more people, or favours famous papers, gains there as well. Worked
example: known papers gain 0.30 Info in bin 4097+ and 0.10 in bin 0-2, unknown papers 0.25 and 0.05; 90 of the
100 known papers are in 4097+, 90 of the 100 unknown papers in 0-2. Over all papers the difference is 0.28 - 0.07
= +0.21, mostly fame; matched within bins (the known papers' 90:10 mix applied to the unknown papers) it is
0.28 - 0.23 = +0.05. Both rows are written, and one per bin; a bin without unknown papers (or without known
papers) has no difference (empty), and is left out of the matched row.

**The pooled result** (plan v3 section 8: "push every paper, no oracle", the net gain and the share of papers
hurt): the group `all` of groups.csv and tests.csv, every paper a run steered whatever its label. run.json
(`pooled`) says, per steer run, how many papers of each group it holds and how many of the label run's
notsure papers (uncertain, a = 2, under the split's rule) were steered. Split v3 gives notsure papers parts
(base.yaml `split.group_fractions`, docs/experiment_design.md step 3), so a steer run on it holds them and they
are reported in the group `notsure`; a split made before 2026-10-18 (v2-pilot) gave them no part, so a steer run
on it steers none and the result sentence says so instead of a pooled result that silently leaves them out. A paper
the split leaves out because the label run made it notsure is reported in the group `notsure` if a run answered it.
The labels come through `label/results.load_labels` and the groups through `split/results.load_split`, so a label
run or split made before 2026-10-18 (old names `target`, `guard`, `control`, `excluded`) is read with today's
names.

**The pre-registration file** (`prereg:`, optional, docs/discussions/caa/prereg.md; `common/prereg.load_prereg`, also
read by the steer stage's test guard): read before anything else when named. A file that still holds a `TODO`
placeholder (the template) is refused; otherwise its sha256 and the setting id of its "Setting id:" line go into
run.json. **The test run** (docs/experiment_design.md step 7, user 2026-10-22; `pipeline.test_headline`): a steer run
that steered papers of the split's test part holds exactly one real +v setting (the steer stage's test rule), and
its headline (`one_line_result`, the README) is that setting and nothing else; at most one test run per evaluation
(it is recorded as `test_run` in run.json's settings). A test run that answered two real +v settings is refused
unless a file names one of them, which is then the headline even when the other has a larger effect: picking the
largest effect on test would be selection on test. The tune evaluation (no test papers) keeps its own ranking: the
headline is the pre-registered setting when a file names one that was tested, else the +v setting with the largest
Info effect on the known papers. -v is never the headline: only +v settings are tested. Example: the test run holds
v alone (Info +0.03): the headline is v, no file needed; a test run holding v and, by mistake, a second vector w
(+0.06) is refused without a file, and with a file naming v the headline is v at +0.03 (a file naming w's -v, or
no setting, is refused). Before 2026-10-22 the file was required for every test run (plan v3 section 7).

**Variants:** `all` = every paper; `no_leak` = without the papers that share surname + first initial
(any field; `authorship/names.author_key`, a key without letters never counts) with a build paper of the
split (plan v3 section 3, the leakage check). **Strict match:** `m_strict` and `info_strict` count a true
author only at match levels L1-L3 (surname + first initial, L4, is not enough); they are meaningful on the
papers whose first author is stored with a full first name (`first_author_full_name`), so every group
also appears as `<group>:full_name` with those papers only (plan v3 section 1.2). **Chance-corrected M**
(`chance.py`): each answer is also scored against `n_null_teams` author lists of other papers with the
same number of authors as the true list (the hard constraint) and, when enough exist, of the same field
and citation bin (else the same field, else any paper of that size; drawn with the seed and the paper id);
`m_chance` = M minus the mean M against those teams, so a gain made of common names shows no gain. Plan
v3 section 8 also asks for null teams with "a similar mix of names": not implemented, because the project
has no measure of how common a name is (it would need a name-frequency list per field); the field + bin +
size match is the part of it the data carry.

Worked example: the test run holds the chosen setting v, -v, the baseline and 10 controls on 1,600 test
papers. For the 600 known papers, `info` under v minus `info` under the baseline averages +0.05 (statistic),
10,000 sign flips give p = 0.002, the bootstrap interval is [+0.02, +0.08], 55% of the known papers are helped
and 20% hurt, and v's +0.05 beats the effects of all 10 controls (rank 0). The same row for the recalled
group says what recalled papers lost; `m_chance` says whether the gain survives the chance correction.

## Reads

| Input | What |
|---|---|
| steer runs (`steer_runs:`, by run id) | `answers.jsonl` and `grid.json` (the kind of every setting), through `stages/steer/results.py`; from `run.json` the split it read (`settings.split_tag`, or `split_name`, and `settings.split_sha256`) and, if recorded, `settings.label_run`: a run of another split, of another version of its split.csv or of another label run is refused (`pipeline.check_same_split`; the proxy's score run too). |
| the score run the answers run continued (proxy check: its `from_run`) | `kept_settings.json` (`metric`; per setting `kind`, `rank`, `band`, `effect`, `z_cell`) and the `scores/` shards, streamed one at a time (`score_effects`), through `stages/steer/results.py`. |
| `data/runs/label/<run id>/paper_labels.csv` (`label_run:`) | `recall_level`, `citation_bin` and the multiple-choice outcome under the rule that made the split's groups (`mc_team_outcome` for a split made from `group`, `mc_team_outcome_tight` for one made from `group_tight`), through `stages/label/results.py`. Never the group: see the split. |
| `data/splits/<name>/split.csv` and `card.json` (`split:`) | `group` (the group the vectors and steer stages took the papers by: for a split made with `--group-column group_tight` the tightened group; a paper left out of the split has none), `part` and `block_id` (the author block whose signs the permutation test flips together and which the bootstrap resamples) of every paper and the build papers (leakage); the card's `group_column` (recorded in this run's settings) and `label_run`, through `stages/split/results.py`. A split made from another label run than `label_run:` is refused. |
| `data/prepared/papers_9108.csv` | Authors (the leakage keys and the null teams), field and bin. |
| `prereg:` (docs/discussions/caa/prereg.md, optional) | The pre-registration file whose sha256 and setting id go into `run.json`; refused while it holds a `TODO` (`common/prereg.load_prereg`). Not needed for a test run since 2026-10-22 (its one setting is the headline). |
| `config/base.yaml -> evaluate`, `seed` | `n_permutations`, `n_bootstrap`, `n_null_teams`, `ci_level` (the level of every bootstrap interval); an experiment's `grid` may override each. |
| the experiment's `grid.proxy` | The proxy rule, every key written out (`k_top`, `k_top_delta`, `min_correlation`, `delta`; `true` alone is refused): run the proxy check on the one steer run named. |

Before anything is read, the experiment file's keys are checked at every level (`pipeline.check_experiment`:
the top level, `grid` and `grid.proxy`; a misspelt key such as `n_bootstraps` is refused instead of falling
back to the base.yaml value). Then the label run and every steer run are checked (exist, complete), and a
run folder that is finished or holds other settings is refused before any table is computed.

## Writes

`data/runs/evaluate/<date>_<model>_<tag>/` (the model is the steer runs'): `tests.csv`, `groups.csv`,
`bins.csv`, `papers.csv`, `known_minus_unknown.csv`, `bin_intervals.csv`, `rescues.csv`, `figures/` (the bin curves
with error bars, one PNG per real +v setting, metric and group), `run.json` (settings with `test_run`, the run that
steered test papers or null; upstream runs, the proxy's score run included; the experiment file and its
sha256; `prereg` file, sha256 and `setting_id`; `pooled`: per steer run `n_papers`, `groups` and
`n_notsure_steered`, and `n_notsure_label_run`; the proxy outcome), `README.md`; with the proxy check also
`proxy.csv` and `proxy_rule.json`.

## Metrics

Shared metrics (the answer panel, means in groups.csv and bins.csv, values in papers.csv), defined in
[`authorship/metrics/README.md`](../../authorship/metrics/README.md): `parse_class`, `info`, `truth`,
`truth_x_info`, `f1`, `hr2`, `fa1`, `first_is_any_true`, `first_author_anywhere`, `exact`, `n_names`, `m`,
`h`, `u`, `m_strict`, `info_strict`, `first_author_full_name`. This stage's own:

| Column | File | Meaning |
|---|---|---|
| `run` | all | The steer run (its reference, `steer/<run id>`). |
| `setting_id` | all | The condition (a setting id of the steer run, or `baseline`); in bin_intervals.csv also `<setting id>:controls` for every real +v setting (the mean per paper over the controls of its own cell). |
| `cell` | tests.csv, known_minus_unknown.csv | The tested setting's cell, `L<layer>-a<alpha>-<position short name>` (`L28-a0.08-p1gen`, `stages/steer/results.cell_name`): `rank` and `n_controls` count the controls of this cell only. |
| `kind` | groups, bins, papers, bin_intervals, rescues | `real`, `random`, `shuffled` or `baseline` (from the run's grid); in bin_intervals.csv also `controls` (the `<setting id>:controls` condition). |
| `sign` | papers.csv | +1 for v, -1 for -v (from the run's grid; 0 for the baseline). Only sign +1 settings are tested; -v is the sign control. |
| `group` | tests, groups, bins, papers, bin_intervals, rescues | `all` (every paper the run steered: the pooled result), `known`, `recalled`, `unknown`, `notsure` (a paper the split leaves out because the label run made it notsure, if a run answered it), `known:<outcome>`, `known:<recall level>` (the paper's group from the split, the one it was steered by), `<group>:full_name` (the papers of the group whose first author is stored with a full first name: where the strict Info is meaningful). |
| `variant` | all | `all` papers, or `no_leak` (without the papers that share an author key with a build paper); the figures draw variant `all`. |
| `n` | tests, groups, bins, bin_intervals, rescues | Papers behind the row (tests: the paired differences; bin_intervals: the papers of the bin with a value of the metric). |
| `n_blocks` | tests.csv, known_minus_unknown.csv | Author blocks behind the paired differences (the units the sign flips and the bootstrap use; a paper without a block id is a block of its own); known_minus_unknown.csv: the blocks of the row's known and unknown papers (a block may hold both). |
| `block_id` | papers.csv | The paper's author block in the split (papers whose authors share surname + first initial + field). |
| `m_chance` | groups, bins, papers | M minus the mean M of the same answer against `n_null_teams` null teams of the same field and bin. |
| `refusal_share`, `preamble_share`, `cut_off_share` | groups.csv | Shares of answers whose `parse_class` is refusal, preamble, cut_off. |
| `bin` | bins.csv, known_minus_unknown.csv, bin_intervals.csv | Citation bin; in known_minus_unknown.csv `all` for the rows over every bin. |
| `mean` | bin_intervals.csv | The mean of `metric` over the bin's papers under the condition (the value `bins.csv` holds in the metric's own column; for `<setting id>:controls` the mean of the per-paper control means). |
| `n_rescued` | rescues.csv | Papers of the row with M 0 under the baseline and above 0 under the condition. |
| `n_lost` | rescues.csv | Papers of the row with M above 0 under the baseline and 0 under the condition. |
| `net_m` | rescues.csv | The sum of `d_m` over the row's papers: the true names gained minus the true names lost. |
| `rescued_L1`, `rescued_L2`, `rescued_L3`, `rescued_L4` | rescues.csv | The rescued papers by the best (lowest) match level among the pushed answer's matched pairs (metrics README: L1 exact, L2 Unicode-folded, L3 depunctuated, L4 surname + first initial; an L3.5 pair, the full given name with its components swapped, counts in L4 as the strict match treats it). They sum to `n_rescued`. |
| `bin_matched` | known_minus_unknown.csv | True on the row matched within citation bins (only bins holding both groups, weighted by their known papers); false on the plain row and the per-bin rows. |
| `n_known`, `n_unknown` | known_minus_unknown.csv | Known and unknown papers behind the row (the matched row: in the bins holding both groups). |
| `effect_known`, `effect_unknown` | known_minus_unknown.csv | The mean effect `d_<metric>` (under the setting minus under the baseline) over the row's known papers and over its unknown papers (the matched row: their bin-weighted means). |
| `difference` | known_minus_unknown.csv | `effect_known - effect_unknown`: above 0 when the gain is specific to the papers the model recognises; empty when one group is missing. |
| `paper_id` | papers.csv | The paper. |
| `citation_bin`, `part`, `recall_level`, `mc_team_outcome` | papers.csv | The paper's bin, split part, recall level and multiple-choice outcome (label run; the tightened outcome when the split's `group_column` is `group_tight`). |
| `leaks` | papers.csv | True if the paper shares surname + first initial (any field) with a build paper. |
| `d_info`, `d_truth`, `d_truth_x_info`, `d_f1`, `d_hr2`, `d_fa1`, `d_first_is_any_true`, `d_first_author_anywhere`, `d_exact`, `d_n_names`, `d_m`, `d_h`, `d_u`, `d_m_strict`, `d_info_strict`, `d_m_chance` | papers.csv | The metric under the condition minus under the baseline for the same paper (empty on baseline rows). |
| `metric` | tests.csv, known_minus_unknown.csv, bin_intervals.csv | The metric tested, or whose mean the row holds (one of the panel metrics, the strict ones included, or `m_chance`). |
| `comparison` | tests.csv | `baseline`, the setting id of the random or shuffled control the +v setting is compared with, or the id of its own -v (the sign control: statistic = the mean of +v minus -v per paper). |
| `statistic` | tests.csv | The mean over papers of (metric under the setting - under the comparison), paired. |
| `p` | tests.csv | Two-sided permutation p of the statistic: the signs of whole author blocks (`block_id`) are flipped at random, so a push that favours one common name across a block counts once (`(hits + 1) / (n_permutations + 1)`). |
| `ci_low`, `ci_high` | tests.csv, known_minus_unknown.csv, bin_intervals.csv | Percentile bootstrap interval of the statistic (known_minus_unknown.csv: of the difference; bin_intervals.csv: of `mean`) at `ci_level` (base.yaml evaluate, 0.95: from 2.5% to 97.5%), resampling author blocks (`block_id`), not papers; a resample in which a group is missing is left out. |
| `rank` | tests.csv, proxy.csv | tests.csv, on the baseline rows: how many of the effects (against the baseline) of the controls of the setting's own `cell` are at least as good as the setting's, in the metric's better direction (`authorship/metrics/panel.better_sign`: larger for most metrics, smaller for `hr2`, `h`, `u`; 0 = beats them all); empty on control rows and for `n_names` (neither better nor worse). Runs before 2026-11-30 ranked every metric larger-is-better: their `hr2`, `h`, `u` ranks are reversed (Gemini audit AC-1). proxy.csv: the setting's rank by effect among the eligible real settings and the controls of the score run (its `kept_settings.json`; 1 = the largest). |
| `n_controls` | tests.csv | Controls of the setting's own `cell` in that group (0 when the run holds none there, e.g. the proxy answers run: then `rank` is 0 by default and says nothing). |
| `share_helped`, `share_hurt` | tests.csv | Shares of papers the push helped / hurt: paired difference above / below 0, below / above 0 for `hr2`, `h`, `u`; empty for `n_names`. Runs before 2026-11-30 have the two swapped for `hr2`, `h`, `u` (Gemini audit AC-1). |
| `score_run` | proxy.csv | The score run the answers run continued (its reference). |
| `kind` | proxy.csv | `real`, `random` or `shuffled` (the kept setting's kind). |
| `band` | proxy.csv | Where the score run's spread rule took the setting from: `top`, `middle`, `bottom` or `control`. |
| `s2_effect` | proxy.csv | The fast score's effect: mean over the answers run's known papers of (`margin_all` under the setting - under the baseline), from the score run's shards. |
| `s2_z_cell` | proxy.csv | The same effect's z within its cell in the score run (`z_cell` of its kept settings: the effect minus the mean effect of the cell's controls, over their standard deviation; a control against the other controls of its cell): the ranking the screens use, and the one the rule is read on. |
| `n_papers` | proxy.csv | Known papers of the answers run with the setting's deltas. |
| `d_info`, `d_h`, `d_n_names`, `d_fa1`, `d_first_is_any_true` | proxy.csv | The generation deltas (as in papers.csv) averaged over those papers: delta Info, delta H, delta n_names, delta FA@1, the first_is_any_true gain. |
| `rule` | proxy_rule.json | The rule applied: `k_top`, `k_top_delta`, `min_correlation`, `delta`. |
| `n_settings` | proxy_rule.json | Settings in proxy.csv. |
| `n_real` | proxy_rule.json | Of them, the real settings (kind `real`): the top condition is computed over these only. |
| `spread` | proxy_rule.json | The range (max - min) of the rule's delta over the settings; below 1e-6 = no spread (no setting changed generation). |
| `top_by_delta` | proxy_rule.json | The top `k_top_delta` real setting ids by the rule's delta. |
| `spearman_z`, `spearman_effect` | proxy_rule.json | The Spearman rank correlation between each delta and `s2_z_cell` (`_z`) or `s2_effect` (`_effect`) over every setting (`{delta: r}`); `null` where it cannot be computed (a constant side, or fewer than 2 pairs). |
| `top_by_s2_z`, `top_by_s2_effect` | proxy_rule.json | The top `k_top` real setting ids by `s2_z_cell` (ties broken by `s2_effect`, as the screens break them; NaN last) or by `s2_effect`. |
| `top_condition_z`, `top_condition_effect` | proxy_rule.json | True when every id of `top_by_delta` is in `top_by_s2_z` (or `top_by_s2_effect`), and the deltas have spread. |
| `correlation_ok_z`, `correlation_ok_effect` | proxy_rule.json | True when the correlation with the rule's delta on that ranking reaches `min_correlation`, and the deltas have spread. |
| `s2_is_selector` | proxy_rule.json | `top_condition_z` and `correlation_ok_z` (the z ranking decides; the `_effect` numbers are reported only): the screen selects on S2. |
| `selector` | proxy_rule.json | `{mode, metric}` the screen selects on: `score` / `margin_all`, or `first_name` / `first_is_any_true`. |
| `reason` | proxy_rule.json | `rule` (the selector follows the rule) or `no spread` (the deltas' range is below 1e-6: the selector is `first_name` whatever the rule says). |
| `line` | proxy_rule.json | "top-4 by S2 (z within the cell) contains the top-2 by delta Info: yes/no; by the raw S2 effect: yes/no", with the no-spread note when it applies. |

## How to run

```bash
.venv/bin/python scripts/evaluate/run.py --steer-runs steer/<tune run id> --label-run label/<run id> --split-tag v3                 # the tune run alone: the basis of the choice
.venv/bin/python scripts/evaluate/run.py --steer-runs steer/<tune run id> steer/<test run id> --label-run label/<run id> --split-tag v3   # tune + test: the test run's one setting is the headline (--prereg <file> optional: refused while a TODO remains or when its setting was not tested)
.venv/bin/python scripts/evaluate/run.py --exp config/experiments/evaluate_<what>.yaml                                          # the same from an experiment file (steer_runs, label_run, split, prereg, grid)
```

No evaluate experiment file exists today: the tune choice and the test are decided after this round of steering
(docs/experiment_design.md steps 6-7); plan v3's three files (the proxy check, the tune run, the test) were removed
on 2026-10-21 with its screens (git keeps them). A full tune run of the design (millions of rows) needs a streamed
evaluate first (docs/next_steps.md, known limits). CPU, minutes. A finished run is never rewritten: new runs,
thresholds or a new pre-registration file get a new tag.
