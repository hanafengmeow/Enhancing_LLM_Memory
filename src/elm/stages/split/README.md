# split -- the papers we steer, split once into build / tune / test

## What it does

Chooses, once, the papers every later stage uses, and writes them to `data/splits/<name>/`. A split
is **frozen** once a run has used it; new settings get a new name (data.md). Only
`scripts/split/make.py` creates splits. Two ways to make one:

**From a label run** (`--label-run label/<run id>`; docs/experiment_design.md step 3, the way splits v2-pilot and v3
were made): the labelled papers of every group that
`split.group_fractions` lists, in the citation bins of `split.label_bins` (`all`). The groups come from the label column
`--group-column` names: `group` (the plain rule, the default) or `group_tight` (the tightened rule, a = 4
and p_true >= 0.5: plan_v3.md 1.4 and 9b, when the floor check failed and the other two checks passed); the
card records it (`group_column`). Before anything is split, the label run is checked (`checks.py`):

| Check | Read from the label run | If it fails |
|---|---|---|
| its checks | `run.json -> checks_passed` (the recalled-pass and letter-mass checks) | refused unless `--allow-failed-checks` (card: `allow_failed_checks`) |
| the floor check of the chosen column | `checks.floor.exceeded` for `group`, `checks.floor.exceeded_tight` for `group_tight` (the floor bin's pass rate above `label.floor_max_pass_rate`); a check that could not run or is not recorded is no pass | refused unless `--allow-failed-floor-check` (card: `allow_failed_floor_check`; the card copies `checks.floor` as `floor_check` either way) |
| the papers file | `settings.papers_sha256` must be the sha256 of today's papers_9108.csv, whose authors give the blocks | refused, no override (card: `papers_sha256`) |

Worked example: the floor bin passes 14% under the plain rule and 6% under the tightened one (maximum 10%):
`--group-column group` is refused, `--group-column group_tight` is accepted; with 12% under the tightened
rule as well, both are refused, and the decision goes to the user (plan 9b). After the split, the number of
known test papers under every group column is printed and recorded (`test_known`, computed with the same
seed and blocks for the other column), with a note (`test_known_note`, printed as NOTE) when one is under
`split.min_test_known` (about 350, plan 9b: compute the smallest detectable effect and decide with the
user before the split is used); never a refusal (user, 2026-10-14).

Each group's parts and shares come from `split.group_fractions` (checked: groups of `label/results.GROUPS`,
parts of build / tune / test, shares >= 0 that sum to 1; `fractions.check_group_fractions`); a group it does not list
gets no part and is not in `split.csv` (the card counts it in `n_no_part`). Today's values (docs/experiment_design.md
step 3; user, 2026-10-18):

| Group (from the label run) | Parts, per citation bin | Used for |
|---|---|---|
| `known` (cannot say the authors, passes the multiple choice) | `build` 50% / `tune` 10% / `test` 40% | a vector source (build); the papers steering must help (tune, test) |
| `notsure` (cannot say them, a = 2; under `group_tight` also a = 3, or a = 4 with p_true < 0.5) | `build` 50% / `tune` 10% / `test` 40% | a vector source (build); reported as its own group (tune, test) |
| `recalled` (says the authors) | `build` 50% / `tune` 25% / `test` 25% | a vector source (build); the price: steering must not break it (tune, test) |
| `unknown` (cannot say them, a <= 1) | `tune` 50% / `test` 50% (never build) | the artefact check: steering must not make it "recall" |

A block may hold papers of several groups; it goes only to a part every one of them allows (a known and an unknown
paper together: tune or test).

Split v2-pilot (2026-10-15) was made with the fractions of that day (known 50 / 10 / 40, recalled and unknown 50 / 50,
notsure none; its card records them). A split made before 2026-10-18 (v2-pilot) stores the old names `target`, `guard`, `control`; `results.load_split`
and `papers_of` return today's (`label/results.OLD_GROUP_NAMES`), so the frozen file is never edited.

**Blocks** (decided 2026-10-14): two papers whose authors share a key stay in one part, so the same
person is never in build and in test. Key = surname + first initial + field (`wang_y|biology`;
`blocks.py`, with the project's one identity key, `authorship/names.author_keys`: surname + first initial
of the shown "initial. surname" form, the matcher's rule; so
"Wang, Yan", "Y. Wang" and "Yan Wang" in biology are one person, "Yan Wang" in chemistry another. A
paper with several authors links all of them; the blocks are the connected components. Every (bin,
group) cell first gets integer quotas from its size and its group's fractions (`parts.quotas`, largest
remainders: each part gets floor(size x fraction), the papers left over go one each to the parts with
the largest fractional parts; then, when the cell has at least as many papers as parts, every part
gets at least one paper, taken from the largest part -- so a cell of 4 known papers gets build 2 / tune 1 /
test 1, not tune 0). Whole blocks are placed largest first (equal sizes in a seeded random order); a
block goes only to a part allowed for every group in it (a known and a recalled paper together: tune or
test), and among those to the part whose deficit -- quota minus assigned, summed over the cells the
block touches -- is largest (`parts.py`). Single papers therefore meet the quotas exactly, while a
block spanning two bins keeps all its papers in one part; the card records the shares that came out
as `fractions_achieved`. The card records two leakage shares over the test
papers: `leakage_share`, those whose authors share surname + first initial (any field) with an author
of a build paper's true list -- after the blocks, only across fields; and `leakage_share_negatives`,
those whose authors share a key with a name in the *false* lists of a build paper's team item as the
question showed them (`data/prepared/mc_team.jsonl`; the first 8 names of each, `names.scored_names`, since
a longer list is shown with "et al."; `null` while that file is not built), because the vectors see those
names as wrong answers. The test results are also reported without the leaking papers.

Worked example: known papers t1 (bin 0-2, biology, authors "Y. Wang; K. Lee") and t2 (bin 257-512,
biology, "Yan Wang; J. Park") share `wang_y|biology`, so they form one block and both land in the
same part, say build. A recalled paper g1 (biology, "K. Lee; M. Costa") shares `lee_k|biology` with t1,
so the block is {t1, t2, g1} and can only go to tune or test (a recalled paper never builds).

**From a filter run** (no `--label-run`; base.yaml -> `split`; how split `v1` was made):
`knows_but_cant_say` papers (strict rule, column `group_strict`) in the chosen citation bins are cut
per bin into `build` 50% / `tune` 10% / `test` 40% (sorted ids, seeded shuffle, cut in that order);
`knows_and_says` papers are the `already_right` set; a seeded sample of `does_not_know` papers (300,
`n_unknown`) is the `unknown` set (a v1 part, not the `unknown` group). Split `v1` (2026-10-07): source run
`filter/2026-10-05_qwen3-32b_full`, bins 257-512 to 2049-4096, seed 42 -> build 472, tune 94,
test 377, already_right 148, unknown 300. `tests/stages/split/test_pipeline.py` rebuilds it byte for
byte from its card.

## Reads

| Input | What |
|---|---|
| `data/runs/label/<run id>/paper_labels.csv`, `run.json` | With `--label-run`: `citation_bin`, `field` and the group column of every paper, through `stages/label/results.py`; `checks_passed`, `checks.floor` and `settings.papers_sha256` of the run card (the table above). |
| `data/prepared/papers_9108.csv` | With `--label-run`: the authors for the block keys, through `authorship/papers.load_candidate_papers`; its sha256. |
| `data/prepared/mc_team.jsonl` (optional) | With `--label-run`: the build papers' shown false lists for `leakage_share_negatives`, through `stages/prepare/results.py`. |
| `data/runs/filter/<run id>/paper_groups.csv` | Without it: the groups of the filter run named in `config/base.yaml -> split.source_run`, through `stages/filter/results.py`. |
| `config/base.yaml -> split`, `seed` | for a label run `label_bins`, `group_fractions` (every group's parts and shares), `min_test_known`; for the filter-run path `fractions`, `source_run`, `bins`, `group`, `n_unknown`. Every key is read and checked: a missing or unknown key stops the run. |

The upstream run is checked first (exists, complete; from a label run also the checks of the table above).

## Writes

`data/splits/<name>/`:

| File | Content |
|---|---|
| `split.csv` | One row per chosen paper. From a label run: `paper_id`, `citation_bin`, `group`, `block_id`, `part`. From a filter run: `paper_id`, `bin`, `split`. |
| `card.json` | How the split was made and what it holds: `name`, `created`, `source_run` (the label run, or the filter run), `fractions`, `seed`, `group_rule` (the rule of each group in words), `counts` (papers per part), `split_sha256`; from a label run also `label_run`, `group_column` (`group` or `group_tight`), `bins` (`split.label_bins`), `block_key`, `min_test_known`, `papers_sha256`, `allow_failed_checks`, `allow_failed_floor_check`, `floor_check` (the label run's `checks.floor`), `test_known` (known test papers under each group column), `n_test_known` (under the chosen one), `test_known_note` (`null`, or the plan-9b note), `sizes` (per bin x group x part), `fractions_achieved` (per bin x group: the share of each part of the group's fractions, 0.0 when none), `largest_block` (`block_id`, `size`, `n_blocks`), `leakage_share`, `leakage_share_negatives` (`null` without `mc_team.jsonl`), `n_no_part` (`{group: papers}` of the groups without fractions; a split before 2026-10-18 has instead `min_test_targets`, `test_targets`, `n_test_targets`, `test_targets_note`, `n_excluded`, and the old group names in `fractions`, `group_rule` and `sizes`); from a filter run `bins`, `group`, `n_unknown`. |

## Metrics

No metrics of its own (it asks no model). The columns of `split.csv`:

| Column | File | Meaning |
|---|---|---|
| `paper_id` | split.csv | Paper id (as in `data/prepared/papers_9108.csv`). |
| `citation_bin` | split.csv (from a label run) | Citation bin. |
| `group` | split.csv (from a label run) | `known`, `notsure`, `recalled` or `unknown` (the label run's group; a group without fractions is left out; a split before 2026-10-18 stores `target`, `guard`, `control`, read as today's names, and has no notsure papers). |
| `block_id` | split.csv (from a label run) | The paper's block (0 = the largest); every paper of a block has the same `part`. |
| `part` | split.csv (from a label run) | `build`, `tune` or `test`. |
| `bin` | split.csv (from a filter run) | Citation bin. |
| `split` | split.csv (from a filter run) | `build`, `tune`, `test`, `already_right` or `unknown`. |

`results.load_split(name, splits=[...], groups=[...])` reads either format; `part_column(df)` says
which column holds the part.

## How to run

```bash
.venv/bin/python scripts/split/make.py --name v3 --label-run label/<run id> [--group-column group_tight] [--allow-failed-checks] [--allow-failed-floor-check]   # docs/experiment_design.md step 3 (split v3: docs/runs/full_design.md 3)
.venv/bin/python scripts/split/make.py --name v1b                                # the v1 way, from base.yaml -> split
```

It refuses to overwrite an existing split. No other stage makes a split: the later stages choose
one with `--split-tag NAME` or `split:` in an experiment file (no default: a run that names no split is refused), and
stop if it does not exist or if its source run was made with another model.
