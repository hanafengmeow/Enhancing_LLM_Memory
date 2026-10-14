# evaluate (Step 4; plan v3 step 9, CPU) -- the statistics of the tune and test steer runs

## What it does

Reads steer runs made with full answers (mode `answers`), joins every answer with the paper's labels
(group, recall level, multiple-choice outcome, citation bin), its part in the split and whether it
shares an author key with a build paper, adds the chance-corrected M, and writes, per condition (a
setting of the run: the real vector, -v, the baseline, the random and shuffled controls) and group:

| Table | What |
|---|---|
| `groups.csv` | the metric panel means per condition x group x variant (every paper = `all`; `target`, `guard`, `control`; targets also by outcome `target:strong` / `target:pass` and by recall level `target:R0` / `target:R1`) |
| `bins.csv` | the same per citation bin (the curves over citations; groups without the `:` subgroups) |
| `papers.csv` | one row per paper and condition: the panel, the chance-corrected M, the labels, and the effect `d_<metric>` against the baseline of the same paper |
| `tests.csv` | for every real setting, group, variant and metric: the paired permutation test against the baseline (statistic = the mean paired difference; p from random sign flips of the per-paper differences, the observed statistic counted so p is never 0; a percentile bootstrap interval), the rank of its effect among the controls' effects, the shares of papers helped and hurt; and the same paired test against each control |

**Variants:** `all` = every paper; `no_leak` = without the papers that share surname + first initial
(any field; `authorship/names.author_key`) with a build paper of the split (plan v3 section 3, the
leakage check). **Chance-corrected M** (`chance.py`): each answer is also scored against `n_null_teams`
author lists of other papers of the same field and citation bin (drawn with the seed and the paper id);
`m_chance` = M minus the mean M against those teams, so a gain made of common names shows no gain.

Worked example: the test run holds the chosen setting v, -v, the baseline and 10 controls on 1,600 test
papers. For the 600 targets, `info` under v minus `info` under the baseline averages +0.05 (statistic),
10,000 sign flips give p = 0.002, the bootstrap interval is [+0.02, +0.08], 55% of targets are helped
and 20% hurt, and v's +0.05 beats the effects of all 10 controls (rank 0). The same row for the guard
group says what recalled papers lost; `m_chance` says whether the gain survives the chance correction.

## Reads

| Input | What |
|---|---|
| steer runs (`steer_runs:`, by run id) | `answers.jsonl` and `grid.json` (the kind of every setting), through `stages/steer/results.py`. |
| `data/runs/label/<run id>/paper_labels.csv` (`label_run:`) | `group`, `recall_level`, `mc_team_outcome`, `citation_bin`, through `stages/label/results.py`. |
| `data/splits/<name>/split.csv` (`split:`) | `part` of every paper and the build papers (leakage), through `stages/split/results.py`. |
| `data/prepared/papers_9108.csv` | Authors (the leakage keys and the null teams), field and bin. |
| `prereg:` (docs/discussions/caa/prereg.md) | The pre-registration file whose sha256 goes into `run.json`. |
| `config/base.yaml -> evaluate`, `seed` | `n_permutations`, `n_bootstrap`, `n_null_teams`. |

The label run and every steer run are checked first (exist, complete).

## Writes

`data/runs/evaluate/<date>_<model>_<tag>/` (the model is the steer runs'): `tests.csv`, `groups.csv`,
`bins.csv`, `papers.csv`, `run.json` (settings, upstream runs, `prereg` file and sha256), `README.md`.

## Metrics

Shared metrics (the answer panel, means in groups.csv and bins.csv, values in papers.csv), defined in
[`authorship/metrics/README.md`](../../authorship/metrics/README.md): `parse_class`, `info`, `truth`,
`truth_x_info`, `f1`, `hr2`, `fa1`, `first_is_any_true`, `first_author_anywhere`, `exact`, `n_names`, `m`,
`h`, `u`. This stage's own:

| Column | File | Meaning |
|---|---|---|
| `run` | all | The steer run (its reference, `steer/<run id>`). |
| `setting_id` | all | The condition (a setting id of the steer run, or `baseline`). |
| `kind` | groups, bins, papers | `real`, `random`, `shuffled` or `baseline` (from the run's grid). |
| `group` | all | `all`, `target`, `guard`, `control`, `target:<outcome>`, `target:<recall level>` (the paper's label-run group). |
| `variant` | all | `all` papers, or `no_leak` (without the papers that share an author key with a build paper). |
| `n` | tests, groups, bins | Papers behind the row (tests: the paired differences). |
| `m_chance` | groups, bins, papers | M minus the mean M of the same answer against `n_null_teams` null teams of the same field and bin. |
| `refusal_share`, `preamble_share`, `cut_off_share` | groups.csv | Shares of answers whose `parse_class` is refusal, preamble, cut_off. |
| `bin` | bins.csv | Citation bin. |
| `paper_id` | papers.csv | The paper. |
| `citation_bin`, `part`, `recall_level`, `mc_team_outcome` | papers.csv | The paper's bin, split part, recall level and multiple-choice outcome (label run). |
| `leaks` | papers.csv | True if the paper shares surname + first initial (any field) with a build paper. |
| `d_info`, `d_truth`, `d_truth_x_info`, `d_f1`, `d_hr2`, `d_fa1`, `d_first_is_any_true`, `d_first_author_anywhere`, `d_exact`, `d_n_names`, `d_m`, `d_h`, `d_u`, `d_m_chance` | papers.csv | The metric under the condition minus under the baseline for the same paper (empty on baseline rows). |
| `metric` | tests.csv | The metric tested (one of the panel metrics or `m_chance`). |
| `comparison` | tests.csv | `baseline`, or the setting id of the control the real setting is compared with. |
| `statistic` | tests.csv | The mean over papers of (metric under the setting - under the comparison), paired. |
| `p` | tests.csv | Two-sided permutation p of the statistic (random sign flips; `(hits + 1) / (n_permutations + 1)`). |
| `ci_low`, `ci_high` | tests.csv | 95% percentile bootstrap interval of the statistic. |
| `rank` | tests.csv | On the baseline rows: how many controls' effects (against the baseline) reach the setting's (0 = beats them all); empty on control rows. |
| `n_controls` | tests.csv | Controls of the run in that group. |
| `share_helped`, `share_hurt` | tests.csv | Shares of papers whose paired difference is above / below 0. |

## How to run

```bash
.venv/bin/python scripts/evaluate/run.py --exp config/experiments/evaluate_v3_test.yaml
.venv/bin/python scripts/evaluate/run.py --steer-runs steer/<tune run id> --label-run label/<run id> --split-tag v2 --prereg docs/discussions/caa/prereg.md
```

CPU, minutes. A finished run is never rewritten: new runs, thresholds or a new pre-registration file get a new tag.
