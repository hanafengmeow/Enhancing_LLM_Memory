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
| complete orders | a label needs exactly 4 distinct `order_index` values of kind `team`; fewer (none at all included), more or a duplicate -> `incomplete`: no outcome, counted per bin; an R0/R1 paper is then excluded under both rules, an R2 paper stays a guard (the open answer alone makes a guard; the guard group needs no multiple choice) | `mc_team_outcome = incomplete`, `n_incomplete`, `run.json -> checks.incomplete` |
| outcome (plain rule) | strong a = 4; pass a >= 3; uncertain a = 2; fail a <= 1 | `mc_team_outcome` |
| outcome (tightened rule) | a pass needs a = 4 and p_true >= 0.5 (`tightened`). `uncertain` covers a = 2, a = 3, and a = 4 with p_true < 0.5: a paper that wins every order with a low probability for the true letter is kept as uncertain (excluded from every group), not turned into a fail (a control paper must not hold the knowledge, and such a paper may), and not kept as a pass (the win is too weak to build a vector from). Fail stays a <= 1. Always written next to the plain one; nothing is relabelled | `mc_team_outcome_tight` |
| floor check | the pass rate of the floor bin (`0-2`, papers almost never recalled) is recorded under both rules; `exceeded` says whether the plain rate is above `floor_max_pass_rate`: then (plan v3 1.4 and 9b) the known-positive and letter-mass checks are read first, and if both pass the `_tight` labels are the ones the vectors are built from, both labels reported | `run.json -> checks.floor` |
| group | guard = R2 (whatever the multiple choice says, incomplete included); target = R0 or R1 and a pass; control = R0 or R1 and fail; excluded = R0 or R1 and uncertain or incomplete; once per rule | `group`, `group_tight` |
| known-positive check | the share of complete guard papers that pass (plain rule) must reach `known_positive_min_pass_rate`; a lower share is reported with a warning (the question or the letter reading is suspect), the run still completes | `run.json -> checks.known_positive` |
| letter-mass check | the share of orders whose letter mass is below `letter_mass_min` must stay at or below `low_mass_max_share`; a higher share means the model does not answer with a letter | `run.json -> checks.letter_mass` |
| letter mass of the other kinds | the same share for the `team_b` orders (second draw) and the `coauthor` orders, each with `over_max` (above `low_mass_max_share`); reported only, `checks_passed` stays the team kind's: a high share makes the second-draw agreement and `knows_full_list` suspect, not the groups | `run.json -> checks.letter_mass_other_kinds` |
| gap coverage | with a gap run: the labelled papers with candidate rows and without (their margins stay empty, with a warning); a gap run that covers none of them stops the run | `run.json -> checks.gap_coverage` |
| checks passed | true only when the known-positive and the letter-mass checks both passed (a check that could not run, e.g. without guard papers, is not a pass); the split stage refuses a label run whose value is false unless `--allow-failed-checks` is given | `run.json -> checks_passed` |
| second draw | for the sampled papers that also have `team_b` orders (plan_v3.md 1.4 (iii): three other false lists, same rule, same 4 orders): the plain outcome under them; `pass_agree` = both / one / neither (pass under both draws, under one, under neither; only where both outcomes are complete); `strong_both` = a = 4 under both; `group_both` = the plain group when the draws agree on the pass, guard for a recalled paper, excluded when they disagree. The group of a paper stays the first draw's. Per bin and overall: the agreement rate, Cohen's kappa of the pass label and the share strong under both; reported, no threshold | `mc_team_b_a`, `mc_team_b_p_true`, `mc_team_b_outcome`, `pass_agree`, `strong_both`, `group_both`, `n_second_draw`, `pass_agree_rate`, `pass_kappa`, `strong_both_share`, `run.json -> checks.second_draw` |

Worked example, thresholds as in base.yaml. A paper whose open answer names 1 of 5 authors
(m = 1, HR2 = 0.8) is R1. Its four orders give the true letter probabilities 0.7, 0.6, 0.4, 0.8 with
the best false option at 0.2, 0.3, 0.5, 0.1 and letter mass 0.95 each: a = 3 (the third order is
lost), p_true = 0.625, p_min = 0.4, margin = 0.35, outcome pass, group **target**; under the tightened
rule (a = 3 is not enough) `mc_team_outcome_tight` = uncertain and `group_tight` = excluded. Both are
written; if the 0-2 bin had a pass rate of 14%, `checks.floor.exceeded` would be true and the `_tight`
columns would be the labels to use. A paper whose filter run holds only 3 of its 4 orders gets
`incomplete` and, unless it is R2 (then it is a guard), excluded under both rules. If the same paper is one of
the 500 with a second draw and wins only 1 of its 4 `team_b` orders, `mc_team_b_outcome` = fail,
`pass_agree` = one, `strong_both` = False, `group_both` = excluded (its `group` stays target): a pass
that depends on which three teams were drawn. A model that prefers one of the four teams for reasons
unrelated to the truth passes both draws with probability about 1/16, so `pass_kappa` per bin says
how much of the pass label such preferences explain.

Margins (only with a gap run; plan_v3.md section 5): at list position k, the true author's log p
minus the mean over the 19 real teams of their k-th author's log p. `margin_pos1` is position 1,
`margin_all` the mean over positions, `margin_any_first` the best single true author written alone
as the first name (rows of kind `author_first`), `own_margin` the true first author minus the
model's own first name (candidate -1).

## Reads

| Input | What |
|---|---|
| `data/runs/filter/<run id>/open_results.jsonl` | One row per paper: `m`, `h`, `u`, `hr2`, `fa1`, `parse_class`, `names`, `hallucinated`, `own_first_name` (plan_v3_code.md section 3), read by `results.load_open_rows`. |
| `data/runs/filter/<run id>/mc_results.jsonl` | One row per paper and order of kind `team`: `kind`, `order_index` (0-3), `order` (stored option shown as A-D; 0 = the true list), `correct_label`, `probs` (A-D), `mass`, `chosen`; `results.load_mc_rows`. The rows of kind `team_b` (the second draw, the sampled papers only) are read the same way for the agreement columns; a run without them leaves those columns empty. Every row must carry `kind`: a run whose rows carry `mode` instead (the 10/5 runs) is old-format multiple choice, not usable for labels, and a row without either is refused; nothing is taken as `team` by default. |
| `data/runs/gap/<run id>/candidate_logp.jsonl` (optional) | One row per paper and candidate: `candidate_index` (0 the true list, 1-19 real teams, -1 the own first name), `per_name_logp` (the first 8 positions are read, `names.scored_names`, the gap stage's and the steer score's rule), optional `kind` (`author_first`); through `stages/gap/results.load_candidate_logp` (re-exported by `results.py` here). |
| `data/prepared/papers_9108.csv` | `citation_bin` and `field` of every paper. |
| `config/base.yaml -> label` | The thresholds (every key of `rules.RULE_KEYS`; a missing section or key stops the run, there is no default). |

Both runs are checked first (exist, complete; the gap run made with the filter run's model and from
the same filter run: its `run.json -> settings.filter_run`, the run whose own first names it scored,
must be the label's filter run, else `own_margin` would mix two runs; a gap run that records none is
refused too). A paper
is labelled if it has an open answer; without exactly 4 distinct team orders its outcome is `incomplete`.

## Writes

`data/runs/label/<date>_<model>_<tag>/` (the model is the filter run's; tag `full` by default):

| File | One line / row is |
|---|---|
| `paper_labels.csv` | one paper (the outcome and group under the plain rule and, `_tight`, under the tightened rule; the second draw's outcome and the agreement columns for the sampled papers) |
| `bin_table.csv` | one citation bin (counts per level, outcome and group under both rules; the floor and guard pass rates; the second draw's agreement; last row `all`) |
| `rules.yaml` | the thresholds used |
| `run.json`, `README.md` | the run card (upstream run ids; `checks`: floor, known-positive, letter mass, incomplete, letter mass of the other kinds, second draw, coauthor (with its own floor-bin pass rates), gap coverage; `checks_passed`) and the generated description |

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
| `mc_team_outcome` | paper_labels.csv | `strong`, `pass`, `uncertain` or `fail` under the plain rule; `incomplete` without exactly 4 distinct team orders (table above). |
| `margin_pos1` | paper_labels.csv | log p(true first author) - mean over the 19 teams of log p(their first author). Empty without a gap run. |
| `margin_all` | paper_labels.csv | The same margin at every position of the true list, averaged (the selector of the screens). |
| `margin_any_first` | paper_labels.csv | max over true authors written alone as the first name, minus the same false mean. Empty without `author_first` rows. |
| `own_margin` | paper_labels.csv | log p(true first author) - log p(the model's own first name, capped at 6 words by the gap stage so this is not a length comparison). Empty without candidate -1. |
| `group` | paper_labels.csv | `guard`, `target`, `control` or `excluded` under the plain rule. |
| `mc_team_outcome_tight` | paper_labels.csv | The outcome under the tightened rule (a pass needs a = 4 and p_true >= `tightened.min_p_true`; a = 2, a = 3, and a = 4 with a lower p_true are uncertain); `incomplete` is the same under both rules. |
| `group_tight` | paper_labels.csv | The group under the tightened rule (from `mc_team_outcome_tight`). |
| `bin` | bin_table.csv | Citation bin; last row `all`. |
| `n` | bin_table.csv | Papers in the bin. |
| `n_R0`, `n_R1`, `n_R2` | bin_table.csv | Papers per recall level. |
| `n_strong`, `n_pass`, `n_uncertain`, `n_fail`, `n_incomplete` | bin_table.csv | Papers per outcome under the plain rule (`incomplete`: not exactly 4 distinct team orders). |
| `n_guard`, `n_target`, `n_control`, `n_excluded` | bin_table.csv | Papers per group under the plain rule. |
| `pass_rate` | bin_table.csv | Share of complete papers whose outcome is strong or pass (incomplete papers are left out of every rate); the floor bin's value is the floor check. |
| `guard_pass_rate` | bin_table.csv | Share of complete R2 papers that pass (the known-positive check). Empty without such papers. |
| `low_mass_share` | bin_table.csv | Share of multiple-choice orders whose letter mass is below `letter_mass_min` (the `all` row is the letter-mass check). |
| `n_strong_tight`, `n_pass_tight`, `n_uncertain_tight`, `n_fail_tight` | bin_table.csv | Papers per outcome under the tightened rule. |
| `n_guard_tight`, `n_target_tight`, `n_control_tight`, `n_excluded_tight` | bin_table.csv | Papers per group under the tightened rule (guard is the same under both). |
| `pass_rate_tight`, `guard_pass_rate_tight` | bin_table.csv | The two rates under the tightened rule. |
| `mc_team_b_a` | paper_labels.csv | Orders won (0-4, with enough letter mass) under the second draw of the false lists (kind `team_b`; the sampled papers only). Empty without a second draw. |
| `mc_team_b_p_true` | paper_labels.csv | Mean probability of the true letter over the second draw's orders. Empty without a second draw. |
| `mc_team_b_outcome` | paper_labels.csv | `strong`, `pass`, `uncertain` or `fail` by the plain rule on the second draw; `incomplete` without exactly 4 distinct `team_b` orders; empty without a second draw. |
| `pass_agree` | paper_labels.csv | `both`: the paper passes (strong or pass) under both draws; `one`: under one of them; `neither`: under neither. Empty unless both outcomes are complete. |
| `strong_both` | paper_labels.csv | True if a = 4 under both draws (strong under both). Empty like `pass_agree`. |
| `group_both` | paper_labels.csv | The plain `group` when the draws agree on the pass (`both` or `neither`); `guard` for a recalled paper (R2) whatever the draws say; `excluded` when the draws disagree (`one`); empty without a comparison. The group of a paper stays the first draw's `group`. |
| `mc_coauthor_a` | paper_labels.csv | Orders won (0-4, with enough letter mass) of the coauthor multiple choice (data/prepared/mc_coauthor.jsonl: the true list against three lists that each replace the same author, never the first, by a real co-author of the first author). Empty without a coauthor item (no co-author list, a single author, or fewer than 3 co-authors who can stand in). |
| `mc_coauthor_p_true` | paper_labels.csv | Mean probability of the true letter over the coauthor orders. Empty without an item. |
| `mc_coauthor_outcome` | paper_labels.csv | `strong`, `pass`, `uncertain` or `fail` by the plain rule on the coauthor orders; `incomplete` without exactly 4 distinct orders; empty without an item. |
| `knows_full_list` | paper_labels.csv | True for a target paper that also passes the coauthor question (the model tells the true list from lists that differ in one real colleague); False for a target paper whose complete coauthor outcome does not pass; empty for every other paper. It never changes `group`. Example: a target paper winning 3 of its 4 coauthor orders is True; one winning 1 of 4 is False. |
| `mc_coauthor_outcome_tight` | paper_labels.csv | The coauthor outcome under the tightened rule (a = 4 and the mean probability of the true letter >= 0.5), like `mc_team_outcome_tight`. |
| `knows_full_list_tight` | paper_labels.csv | `knows_full_list` for the targets of `group_tight`, with `mc_coauthor_outcome_tight`. |
| `n_second_draw` | bin_table.csv | Papers of the bin with a second draw (`team_b` orders). |
| `pass_agree_rate` | bin_table.csv | Share of the compared papers (both outcomes complete) whose pass label is the same under both draws (`pass_agree` = `both` or `neither`). Empty without compared papers. |
| `pass_kappa` | bin_table.csv | Cohen's kappa of the pass label between the two draws over the compared papers: (observed agreement - chance agreement) / (1 - chance agreement), the chance agreement from each draw's own pass rate. Empty when both labels are constant. |
| `strong_both_share` | bin_table.csv | Share of the compared papers that are strong (a = 4) under both draws. |
| `n_coauthor_items` | bin_table.csv | Papers of the bin with coauthor orders. |
| `coauthor_pass_rate` | bin_table.csv | Share of the bin's complete coauthor outcomes that pass (strong or pass); empty without any. |
| `n_knows_full_list` | bin_table.csv | Target papers of the bin marked `knows_full_list`. |
| `knows_full_list_share` | bin_table.csv | `n_knows_full_list` over the bin's target papers with a complete coauthor outcome; empty without any. |
| `coauthor_pass_rate_tight` | bin_table.csv | `coauthor_pass_rate` under the tightened rule. |
| `n_knows_full_list_tight` | bin_table.csv | Targets of `group_tight` marked `knows_full_list_tight`. |

## How to run

```bash
.venv/bin/python scripts/label/make.py --filter-run filter/<run id> [--gap-run gap/<run id>] [--tag full]
```

The counts per bin and group are printed (and in `bin_table.csv`) so they can be shown to the user
before the split is made (`scripts/split/make.py --label-run label/<run id>`; refused while
`checks_passed` is false unless `--allow-failed-checks`). A finished run is never rewritten: new
thresholds get a new tag.
