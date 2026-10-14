# label (plan v3 step 2, CPU) -- one label per paper: recall level, multiple-choice outcome, group

## What it does

Applies the rules of [plan_v3.md](../../../../docs/discussions/caa/plan_v3.md) sections 1.3-1.5 to
one filter run (the open answers and the team-kind multiple choice, 4 orders per paper) and, when
given, one gap run (the log p of 20 candidate lists per paper). No model is asked; a changed rule is
a new run in minutes.

| Step | Rule | Column |
|---|---|---|
| recall level | R0: m = 0; R1: m >= 1 and HR2 > 0.5; R2: HR2 <= 0.5 (`recall_failure_threshold`) | `recall_level` |
| orders won | a = orders in which the true letter has the highest probability AND the order's letter mass >= `letter_mass_min` | `mc_team_a` |
| outcome | strong a = 4; pass a >= 3; uncertain a = 2; fail a <= 1 | `mc_team_outcome` |
| floor check | if the pass rate of the floor bin (`0-2`, papers almost never recalled) is above `floor_max_pass_rate`, every paper is relabelled with the tightened rule: a pass needs a = 4 and p_true >= 0.5 (then a = 2 or 3 is uncertain) | `run.json -> checks.floor`, `rules.yaml -> rule_applied` |
| group | guard = R2; target = R0 or R1 and a pass; control = R0 or R1 and fail; excluded = uncertain | `group` |
| known-positive check | the share of guard papers that pass must reach `known_positive_min_pass_rate`; a lower share is reported with a warning (the question or the letter reading is suspect), the run still completes | `run.json -> checks.known_positive` |

Worked example, thresholds as in base.yaml. A paper whose open answer names 1 of 5 authors
(m = 1, HR2 = 0.8) is R1. Its four orders give the true letter probabilities 0.7, 0.6, 0.4, 0.8 with
the best false option at 0.2, 0.3, 0.5, 0.1 and letter mass 0.95 each: a = 3 (the third order is
lost), p_true = 0.625, p_min = 0.4, margin = 0.35, outcome pass, group **target**. If the 0-2 bin
had a pass rate of 14%, the tightened rule would apply and this paper (a = 3) would become
uncertain and excluded.

Margins (only with a gap run; plan_v3.md section 5): at list position k, the true author's log p
minus the mean over the 19 real teams of their k-th author's log p. `margin_pos1` is position 1,
`margin_all` the mean over positions, `margin_any_first` the best single true author written alone
as the first name (rows of kind `author_first`), `own_margin` the true first author minus the
model's own first name (candidate -1).

## Reads

| Input | What |
|---|---|
| `data/runs/filter/<run id>/open_results.jsonl` | One row per paper: `m`, `h`, `u`, `hr2`, `fa1`, `parse_class`, `names`, `hallucinated`, `own_first_name` (plan_v3_code.md section 3), read by `results.load_open_rows`. |
| `data/runs/filter/<run id>/mc_results.jsonl` | One row per paper and order of kind `team`: `order` (stored option shown as A-D; 0 = the true list), `correct_label`, `probs` (A-D), `mass`, `chosen`; `results.load_mc_rows`. |
| `data/runs/gap/<run id>/candidate_logp.jsonl` (optional) | One row per paper and candidate: `candidate_index` (0 the true list, 1-19 real teams, -1 the own first name), `per_name_logp`, optional `kind` (`author_first`); `results.load_candidate_logp`. |
| `data/prepared/papers_9108.csv` | `citation_bin` and `field` of every paper. |
| `config/base.yaml -> label` | The thresholds (defaults in `rules.DEFAULT_RULES` until the section exists). |

Both runs are checked first (exist, complete; the gap run made with the filter run's model). A paper
is labelled only if it has an open answer and at least one team order.

## Writes

`data/runs/label/<date>_<model>_<tag>/` (the model is the filter run's; tag `full` by default):

| File | One line / row is |
|---|---|
| `paper_labels.csv` | one paper |
| `bin_table.csv` | one citation bin (counts per level, outcome and group; the floor and guard pass rates; last row `all`) |
| `rules.yaml` | the thresholds used and `rule_applied` (plain or tightened) |
| `run.json`, `README.md` | the run card (upstream run ids, `checks`: floor and known-positive) and the generated description |

## Metrics

| Column | File | Meaning |
|---|---|---|
| `paper_id`, `citation_bin`, `field` | paper_labels.csv | The paper. |
| `recall_level` | paper_labels.csv | `R0`, `R1` or `R2` (table above). |
| `m`, `h`, `u`, `hr2`, `fa1` | paper_labels.csv | The open answer's scores, copied from the filter run (shared metrics; `fa1` = the first name written is the first true author). |
| `first_is_any_true` | paper_labels.csv | 1 if the first name written matches any true author (from the filter row, else from `names` and `hallucinated`; empty if neither is stored). |
| `mc_team_a` | paper_labels.csv | Orders won (0-4) with enough letter mass. |
| `mc_team_p_true` | paper_labels.csv | Mean probability of the true letter over the orders. |
| `mc_team_p_min` | paper_labels.csv | Lowest probability of the true letter over the orders. |
| `mc_team_margin` | paper_labels.csv | Mean over orders of (true letter's probability - the best false option's). |
| `mc_team_consistent_wrong` | paper_labels.csv | True if the same false team was chosen in at least 3 orders (the model believes another team). |
| `mc_team_mass_min` | paper_labels.csv | Lowest letter mass (sum of the four letters' probabilities) over the orders. |
| `mc_team_outcome` | paper_labels.csv | `strong`, `pass`, `uncertain` or `fail` (table above). |
| `margin_pos1` | paper_labels.csv | log p(true first author) - mean over the 19 teams of log p(their first author). Empty without a gap run. |
| `margin_all` | paper_labels.csv | The same margin at every position of the true list, averaged (the selector of the screens). |
| `margin_any_first` | paper_labels.csv | max over true authors written alone as the first name, minus the same false mean. Empty without `author_first` rows. |
| `own_margin` | paper_labels.csv | log p(true first author) - log p(the model's own first name). Empty without candidate -1. |
| `group` | paper_labels.csv | `guard`, `target`, `control` or `excluded`. |
| `bin` | bin_table.csv | Citation bin; last row `all`. |
| `n` | bin_table.csv | Papers in the bin. |
| `n_R0`, `n_R1`, `n_R2` | bin_table.csv | Papers per recall level. |
| `n_strong`, `n_pass`, `n_uncertain`, `n_fail` | bin_table.csv | Papers per outcome. |
| `n_guard`, `n_target`, `n_control`, `n_excluded` | bin_table.csv | Papers per group. |
| `pass_rate` | bin_table.csv | Share of papers whose outcome is strong or pass; the floor bin's value is the floor check. |
| `guard_pass_rate` | bin_table.csv | Share of R2 papers that pass (the known-positive check). Empty without R2 papers. |
| `low_mass_share` | bin_table.csv | Share of multiple-choice orders whose letter mass is below `letter_mass_min`. |

## How to run

```bash
.venv/bin/python scripts/label/make.py --filter-run filter/<run id> [--gap-run gap/<run id>] [--tag full]
```

The counts per bin and group are printed (and in `bin_table.csv`) so they can be shown to the user
before the split is made (`scripts/split/make.py --label-run label/<run id>`). A finished run is
never rewritten: new thresholds get a new tag.
