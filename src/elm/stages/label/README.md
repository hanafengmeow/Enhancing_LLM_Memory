# label (docs/experiment_design.md step 2, CPU) -- one label per paper: recall level, multiple-choice outcome, group

## What it does

Applies the rules of the table below (the groups of docs/experiment_design.md step 2; first written in plan_v3.md
sections 1.3-1.5) to one filter run (the open answers and the team-kind multiple choice, 4 orders per paper) and, when
given, one gap run (the log p of 20 candidate lists per paper). No model is asked; a changed rule is
a new run in minutes. The team kind's rules and checks are `rules.py`, the second draw `second_draw.py`,
the coauthor kind `coauthor.py`, the margins `margins.py` (the formula is `authorship/metrics/margins`),
the input checks `inputs.py`.

The four groups (user, 2026-10-18; the names before were guard / target / control / excluded, docs/decisions.md):
**recalled** says the authors (R2); **known** cannot say them but passes the multiple choice; **unknown** cannot
say them and fails it (a <= 1); **notsure** cannot say them and is uncertain or incomplete. A run made before
2026-10-18 stores the old names; `results.load_labels` and `results.load_bin_table` return today's
(`OLD_GROUP_NAMES`, the one mapping every loader uses), so its files are never edited.

| Step | Rule | Column |
|---|---|---|
| recall level | R0: m = 0 (or no m); R1: m >= 1 and HR2 > 0.5; R2: HR2 <= 0.5 (`recall_failure_threshold`). An answer that names true authors (m >= 1) without a finite HR2 stops the run, naming the paper (a broken row; comparing NaN with 0.5 used to make it R2) | `recall_level` |
| orders won | a = orders in which the true letter's probability is above every false letter's AND the order's letter mass >= `letter_mass_min`. Nothing is taken on trust: an order without four finite probabilities (or without a true letter) is no answer, and a missing or NaN letter mass never counts as enough (the order is not won and counts as a low-mass order) | `mc_team_a` |
| ties | an order whose highest letter probability is shared by two letters (bf16 probabilities can be exactly equal) is no choice: the true letter tied with a false one is not won, and a tie of two false letters names no false team for `consistent_wrong` (the stored `chosen` takes the first letter, a letter-order bias); counted per paper | `mc_team_n_ties` |
| complete orders | a label needs exactly 4 distinct, finite `order_index` values of kind `team`; fewer (none at all included), more, or a missing or NaN index -> `incomplete`: no outcome, counted per bin; an R0/R1 paper is then notsure under both rules, an R2 paper stays recalled (the open answer alone makes a recalled paper; the recalled group needs no multiple choice). An order written twice (same paper, kind and order index) is refused before any label by the filter stage's loader (`filter/results.load_measure_mc`): neither row can be preferred | `mc_team_outcome = incomplete`, `mc_n_orders`, `mc_orders_complete`, `run.json -> checks.incomplete` |
| outcome (plain rule) | strong a = 4; pass a >= 3; uncertain a = 2; fail a <= 1 | `mc_team_outcome` |
| outcome (tightened rule) | a pass needs a = 4 and p_true >= 0.5 (`tightened`). `uncertain` covers a = 2, a = 3, and a = 4 with p_true < 0.5: a paper that wins every order with a low probability for the true letter is kept as uncertain (group notsure), not turned into a fail (an unknown paper must not hold the knowledge, and such a paper may), and not kept as a pass (the win is too weak to build a vector from). Fail stays a <= 1. Always written next to the plain one; nothing is relabelled | `mc_team_outcome_tight` |
| floor check | the pass rate of the floor bin (`0-2`, papers almost never recalled; `floor_bin` must be a bin of `prepare.bins`, else the run stops) under both rules; `exceeded` and `exceeded_tight` say whether each rate is above `floor_max_pass_rate` (None without complete floor papers). The split reads them (plan v3 1.4 and 9b): with `exceeded` it refuses `--group-column group`, with `exceeded_tight` also `group_tight`, unless `--allow-failed-floor-check`. The same rates over the floor bin's R0/R1 papers only (`pass_rate_not_recalled`) are reported: a recalled R2 paper passes for a reason, so it only inflates the bound | `run.json -> checks.floor` |
| group | recalled = R2 (whatever the multiple choice says, incomplete included); known = R0 or R1 and a pass; unknown = R0 or R1 and fail; notsure = R0 or R1 and uncertain or incomplete; once per rule | `group`, `group_tight` |
| recalled-pass check | the share of complete recalled papers that pass (plain rule) must reach `recalled_min_pass_rate`; a lower share is reported with a warning (the question or the letter reading is suspect), the run still completes | `run.json -> checks.recalled_pass` |
| letter-mass check | the share of orders whose letter mass is below `letter_mass_min` (or unknown) must stay at or below `low_mass_max_share`; a higher share means the model does not answer with a letter | `run.json -> checks.letter_mass` |
| letter mass of the other kinds | the same share for the `team_b` orders (second draw) and the `coauthor` orders, each with `over_max` (above `low_mass_max_share`); reported only, `checks_passed` stays the team kind's: a high share makes the second-draw agreement and `knows_full_list` suspect, not the groups | `run.json -> checks.letter_mass_other_kinds` |
| open answers | a paper is labelled only with an open answer; the papers of papers_9108.csv without one are counted | `run.json -> checks.open_answers` |
| inputs | the filter run (and the gap run) must record the sha256 of today's papers_9108.csv; with a gap run, its candidates.jsonl and the filter run's mc_team.jsonl must be the files of data/prepared/ (by sha256), and in them candidates 0-3 of every paper must be its team item's options (the true list and the three false lists the question showed), so the margins' first three false teams are the question's (`inputs.check_inputs`); otherwise the run stops before anything is written. The three hashes are recorded in `settings` | `run.json -> checks.candidate_lists`, `settings.papers_sha256`, `mc_team_sha256`, `candidates_sha256` |
| gap coverage | with a gap run: the labelled papers with candidate rows and without (their margins stay empty, with a warning); a gap run that covers none of them stops the run | `run.json -> checks.gap_coverage` |
| checks passed | true only when the recalled-pass and the letter-mass checks both passed (a check that could not run, e.g. without recalled papers, is not a pass); the split stage refuses a label run whose value is false unless `--allow-failed-checks` is given | `run.json -> checks_passed` |
| second draw | for the sampled papers that also have `team_b` orders (plan_v3.md 1.4 (iii): three other false lists, same rule, same 4 orders): the plain outcome under them; `pass_agree` = both / one / neither (pass under both draws, under one, under neither; only where both outcomes are complete); `strong_both` = a = 4 under both; `group_both` = the same verdict under both draws (symmetric, user 2026-10-14): known when both pass, unknown when both fail (a <= 1), recalled for a recalled paper, notsure otherwise. The group of a paper stays the first draw's. Per bin and overall: the agreement rate, Cohen's kappa of the pass label and the share strong under both; reported, no threshold | `mc_team_b_a`, `mc_team_b_p_true`, `mc_team_b_outcome`, `pass_agree`, `strong_both`, `group_both`, `n_second_draw`, `pass_agree_rate`, `pass_kappa`, `strong_both_share`, `run.json -> checks.second_draw` |
| coauthor kind | for the papers with coauthor orders (data/prepared/mc_coauthor.jsonl: the true list against three lists that each replace the same author, never the first, by a real co-author of the first author): the outcome under both rules, and `knows_full_list` for the known papers (the model tells the true list from lists that differ in one real colleague). Reported only: the mark never changes a group | `mc_coauthor_*`, `knows_full_list`, `run.json -> checks.coauthor` |

Worked example, thresholds as in base.yaml. A paper whose open answer names 1 of 5 authors
(m = 1, HR2 = 0.8) is R1. Its four orders give the true letter probabilities 0.7, 0.6, 0.4, 0.8 with
the best false option at 0.2, 0.3, 0.5, 0.1 and letter mass 0.95 each: a = 3 (the third order is
lost), p_true = 0.625, p_min = 0.4, margin = 0.35, outcome pass, group **known**; under the tightened
rule (a = 3 is not enough) `mc_team_outcome_tight` = uncertain and `group_tight` = notsure. Both are
written; if the 0-2 bin had a pass rate of 14%, `checks.floor.exceeded` would be true and the split
would take the `_tight` columns (`--group-column group_tight`). A paper whose filter run holds only 3 of
its 4 orders gets `incomplete` and, unless it is R2 (then it is recalled), notsure under both rules. If
the same paper is one of the 500 with a second draw and wins only 1 of its 4 `team_b` orders,
`mc_team_b_outcome` = fail, `pass_agree` = one, `strong_both` = False, `group_both` = notsure (its
`group` stays known): a pass that depends on which three teams were drawn. An unknown paper (a = 1)
that is uncertain under the second draw (a = 2) is notsure by `group_both` too: a stable unknown paper
fails under both. A model that prefers one of the four teams for reasons unrelated to the truth passes
both draws with probability about 1/16, so `pass_kappa` per bin says how much of the pass label such
preferences explain. If the paper has a coauthor item and wins 3 of its 4 coauthor orders, it is
`knows_full_list` = True; with 1 of 4, False.

Margins (only with a gap run; plan_v3.md section 5; one formula, `authorship/metrics/margins.margins`): at
list position k, the true author's log p minus the mean over the real teams of their k-th author's log p
(`n_false_lists` of them, 19 unless the paper's pool was short). `margin_pos1` is position 1,
`margin_all` the mean over positions, `margin_any_first` the best single true author written alone
as the first name (rows of kind `author_first`), `own_margin` the true first author minus the
model's own first name (candidate -1).

## Reads

| Input | What |
|---|---|
| `data/runs/filter/<run id>/open_results.jsonl` | One row per paper: `m`, `h`, `u`, `hr2`, `fa1`, `first_is_any_true`, `parse_class`, `own_first_name` (plan_v3_code.md section 3), read by `results.load_open_rows` (the filter stage's loader). |
| `data/runs/filter/<run id>/mc_results.jsonl` | One row per paper, kind and order: `kind`, `order_index` (0-3), `order` (stored option shown as A-D; 0 = the true list), `correct_label`, `probs` (A-D), `mass`; `results.load_mc_rows`, once per kind: `team` (every label), `team_b` (the second draw, the sampled papers only; the agreement columns) and `coauthor` (the papers with a coauthor item; the `knows_full_list` mark). A run without the rows of a kind leaves its columns empty. Every row must carry `kind`: a run whose rows carry `mode` instead (the 10/5 runs) is old-format multiple choice, not usable for labels; a row without either and an order written twice are refused; nothing is taken as `team` by default. |
| `data/runs/gap/<run id>/candidate_logp.jsonl` (optional) | One row per paper and candidate: `kind`, `candidate_index` (0 the true list, 1-19 real teams, -1 the own first name), `per_name_logp` (the first 8 positions are read, `names.scored_names`, the gap stage's and the steer score's rule); through the gap stage's loader `stages/gap/results.load_candidate_logp`. |
| `data/prepared/papers_9108.csv` | `citation_bin` and `field` of every paper, through `authorship/papers.load_candidate_papers`. |
| `data/prepared/mc_team.jsonl`, `candidates.jsonl` | With a gap run: their sha256 against the runs' and the first candidate lists against the team options (`inputs.check_inputs`), through `stages/prepare/results.py`. |
| `config/base.yaml -> label` | The thresholds (every key of `rules.RULE_KEYS`; a missing section or key, an unknown key or a `floor_bin` outside `prepare.bins` stops the run, there is no default). |

Both runs are checked first (exist, complete; the gap run made with the filter run's model and from
the same filter run: its `run.json -> settings.filter_run`, the run whose own first names it scored,
must be the label's filter run, else `own_margin` would mix two runs; a gap run that records none is
refused too), then the prepared files (the inputs row above). A paper is labelled if it has an open
answer; without exactly 4 distinct team orders its outcome is `incomplete`.

## Writes

`data/runs/label/<date>_<model>_<tag>/` (the model is the filter run's; tag `full` by default):

| File | One line / row is |
|---|---|
| `paper_labels.csv` | one paper (the outcome and group under the plain rule and, `_tight`, under the tightened rule; the second draw's outcome and the agreement columns for the sampled papers) |
| `bin_table.csv` | one citation bin (counts per level, outcome and group under both rules; the floor and recalled pass rates; the second draw's agreement; last row `all`) |
| `rules.yaml` | the thresholds used |
| `run.json`, `README.md` | the run card (upstream run ids; `settings`: the runs, the rules and the sha256 of papers_9108.csv, mc_team.jsonl and candidates.jsonl; `checks`: floor, recalled-pass, letter mass, incomplete, letter mass of the other kinds, open answers, candidate lists, second draw, coauthor (with its own floor-bin pass rates), gap coverage; `checks_passed`) and the generated description |

## Metrics

| Column | File | Meaning |
|---|---|---|
| `paper_id`, `citation_bin`, `field` | paper_labels.csv | The paper. |
| `recall_level` | paper_labels.csv | `R0`, `R1` or `R2` (table above). |
| `m`, `h`, `u`, `hr2`, `fa1` | paper_labels.csv | The open answer's scores, copied from the filter run (shared metrics; `fa1` = the first name written is the first true author). |
| `first_is_any_true` | paper_labels.csv | 1 if the first name written matches any true author (copied from the filter row; empty if it is not stored). |
| `mc_team_a` | paper_labels.csv | Orders won (0-4) with enough letter mass. |
| `mc_team_p_true` | paper_labels.csv | Mean probability of the true letter over the orders. |
| `mc_team_p_min` | paper_labels.csv | Lowest probability of the true letter over the orders. |
| `mc_team_margin` | paper_labels.csv | Mean over orders of (true letter's probability - the best false option's). |
| `mc_team_consistent_wrong` | paper_labels.csv | True if the same false team was chosen in at least 3 orders (the model believes another team). |
| `mc_team_mass_min` | paper_labels.csv | Lowest letter mass (sum of the four letters' probabilities) over the orders. A missing or NaN mass is left out (and never counts as enough). |
| `mc_team_n_ties` | paper_labels.csv | Orders whose highest letter probability is shared by two letters: no choice (not won; no false team chosen). |
| `mc_n_orders` | paper_labels.csv | Team orders read for the paper (4 when complete). |
| `mc_n_low_mass` | paper_labels.csv | Of them, the orders whose letter mass is below `letter_mass_min` or unknown (not won). |
| `mc_orders_complete` | paper_labels.csv | True with exactly 4 distinct, finite order indexes (else the outcome is `incomplete`). |
| `mc_team_outcome` | paper_labels.csv | `strong`, `pass`, `uncertain` or `fail` under the plain rule; `incomplete` without exactly 4 distinct team orders (table above). |
| `margin_pos1` | paper_labels.csv | log p(true first author) - mean over the 19 teams of log p(their first author). Empty without a gap run. |
| `margin_all` | paper_labels.csv | The same margin at every position of the true list, averaged (the selector of the screens). |
| `margin_any_first` | paper_labels.csv | max over true authors written alone as the first name, minus the same false mean. Empty without `author_first` rows. |
| `own_margin` | paper_labels.csv | log p(true first author) - log p(the model's own first name, capped at 6 words by the gap stage so this is not a length comparison). Empty without candidate -1. |
| `n_false_lists` | paper_labels.csv | The real teams (candidates 1-19 with at least one scored name) the margins average over: 19 unless the paper's pool was short; 0 when the gap run has no row of the paper; empty without a gap run. |
| `group` | paper_labels.csv | `recalled`, `known`, `unknown` or `notsure` under the plain rule (a run before 2026-10-18: `guard`, `target`, `control`, `excluded`, mapped by the loaders). |
| `mc_team_outcome_tight` | paper_labels.csv | The outcome under the tightened rule (a pass needs a = 4 and p_true >= `tightened.min_p_true`; a = 2, a = 3, and a = 4 with a lower p_true are uncertain); `incomplete` is the same under both rules. |
| `group_tight` | paper_labels.csv | The group under the tightened rule (from `mc_team_outcome_tight`). |
| `bin` | bin_table.csv | Citation bin; last row `all`. |
| `n` | bin_table.csv | Papers in the bin. |
| `n_R0`, `n_R1`, `n_R2` | bin_table.csv | Papers per recall level. |
| `n_strong`, `n_pass`, `n_uncertain`, `n_fail`, `n_incomplete` | bin_table.csv | Papers per outcome under the plain rule (`incomplete`: not exactly 4 distinct team orders). |
| `n_recalled`, `n_known`, `n_unknown`, `n_notsure` | bin_table.csv | Papers per group under the plain rule. |
| `pass_rate` | bin_table.csv | Share of complete papers whose outcome is strong or pass (incomplete papers are left out of every rate); the floor bin's value is the floor check. |
| `recalled_pass_rate` | bin_table.csv | Share of complete R2 papers that pass (the recalled-pass check). Empty without such papers. |
| `low_mass_share` | bin_table.csv | Share of multiple-choice orders whose letter mass is below `letter_mass_min` (the `all` row is the letter-mass check). |
| `n_strong_tight`, `n_pass_tight`, `n_uncertain_tight`, `n_fail_tight` | bin_table.csv | Papers per outcome under the tightened rule. |
| `n_recalled_tight`, `n_known_tight`, `n_unknown_tight`, `n_notsure_tight` | bin_table.csv | Papers per group under the tightened rule (recalled is the same under both). |
| `pass_rate_tight`, `recalled_pass_rate_tight` | bin_table.csv | The two rates under the tightened rule. |
| `mc_team_b_a` | paper_labels.csv | Orders won (0-4, with enough letter mass) under the second draw of the false lists (kind `team_b`; the sampled papers only). Empty without a second draw. |
| `mc_team_b_p_true` | paper_labels.csv | Mean probability of the true letter over the second draw's orders. Empty without a second draw. |
| `mc_team_b_outcome` | paper_labels.csv | `strong`, `pass`, `uncertain` or `fail` by the plain rule on the second draw; `incomplete` without exactly 4 distinct `team_b` orders; empty without a second draw. |
| `pass_agree` | paper_labels.csv | `both`: the paper passes (strong or pass) under both draws; `one`: under one of them; `neither`: under neither. Empty unless both outcomes are complete. |
| `strong_both` | paper_labels.csv | True if a = 4 under both draws (strong under both). Empty like `pass_agree`. |
| `group_both` | paper_labels.csv | The same verdict under both draws: `known` when both outcomes pass, `unknown` when both fail (a <= 1), `recalled` for a recalled paper (R2) whatever the draws say, `notsure` otherwise (a disagreement, or uncertain under either draw); empty without a comparison. The group of a paper stays the first draw's `group`. |
| `mc_coauthor_a` | paper_labels.csv | Orders won (0-4, with enough letter mass) of the coauthor multiple choice (data/prepared/mc_coauthor.jsonl: the true list against three lists that each replace the same author, never the first, by a real co-author of the first author). Empty without a coauthor item (no co-author list, a single author, or fewer than 3 co-authors who can stand in). |
| `mc_coauthor_p_true` | paper_labels.csv | Mean probability of the true letter over the coauthor orders. Empty without an item. |
| `mc_coauthor_outcome` | paper_labels.csv | `strong`, `pass`, `uncertain` or `fail` by the plain rule on the coauthor orders; `incomplete` without exactly 4 distinct orders; empty without an item. |
| `knows_full_list` | paper_labels.csv | True for a known paper that also passes the coauthor question (the model tells the true list from lists that differ in one real colleague); False for a known paper whose complete coauthor outcome does not pass; empty for every other paper. It never changes `group`. Example: a known paper winning 3 of its 4 coauthor orders is True; one winning 1 of 4 is False. |
| `mc_coauthor_outcome_tight` | paper_labels.csv | The coauthor outcome under the tightened rule (a = 4 and the mean probability of the true letter >= 0.5), like `mc_team_outcome_tight`. |
| `knows_full_list_tight` | paper_labels.csv | `knows_full_list` for the known papers of `group_tight`, with `mc_coauthor_outcome_tight`. |
| `n_second_draw` | bin_table.csv | Papers of the bin with a second draw (`team_b` orders). |
| `pass_agree_rate` | bin_table.csv | Share of the compared papers (both outcomes complete) whose pass label is the same under both draws (`pass_agree` = `both` or `neither`). Empty without compared papers. |
| `pass_kappa` | bin_table.csv | Cohen's kappa of the pass label between the two draws over the compared papers: (observed agreement - chance agreement) / (1 - chance agreement), the chance agreement from each draw's own pass rate. Empty when both labels are constant. |
| `strong_both_share` | bin_table.csv | Share of the compared papers that are strong (a = 4) under both draws. |
| `n_coauthor_items` | bin_table.csv | Papers of the bin with coauthor orders. |
| `coauthor_pass_rate` | bin_table.csv | Share of the bin's complete coauthor outcomes that pass (strong or pass); empty without any. |
| `n_knows_full_list` | bin_table.csv | Known papers of the bin marked `knows_full_list`. |
| `knows_full_list_share` | bin_table.csv | `n_knows_full_list` over the bin's known papers with a complete coauthor outcome; empty without any. |
| `coauthor_pass_rate_tight` | bin_table.csv | `coauthor_pass_rate` under the tightened rule. |
| `n_knows_full_list_tight` | bin_table.csv | Known papers of `group_tight` marked `knows_full_list_tight`. |

## How to run

```bash
.venv/bin/python scripts/label/make.py --filter-run filter/<run id> [--gap-run gap/<run id>] [--tag full]
```

The counts per bin and group are printed (and in `bin_table.csv`) so they can be shown to the user
before the split is made (`scripts/split/make.py --label-run label/<run id>`; refused while
`checks_passed` is false unless `--allow-failed-checks`, and with `--group-column group` while
`checks.floor.exceeded` is true (`group_tight`: `exceeded_tight`) unless `--allow-failed-floor-check`). A
finished run is never rewritten: new thresholds get a new tag.
