# split -- the papers we steer, split once into build / tune / test

## What it does

Chooses, once, the papers every later stage uses, and writes them to `data/splits/<name>/`. A split
is **frozen** once a run has used it; new settings get a new name (data.md). Only
`scripts/split/make.py` creates splits. Two ways to make one:

**From a label run** (`--label-run label/<run id>`, plan v3): every labelled paper except the
`excluded` ones, in every citation bin. The groups come from the label column `--group-column` names:
`group` (the plain rule, the default) or `group_tight` (the tightened rule, a = 4 and p_true >= 0.5:
plan_v3.md 1.4 and 9b, when the floor check failed and the other two checks passed); the card records it
(`group_column`). The label run must say `checks_passed: true` in its run.json (the known-positive and
letter-mass checks); otherwise the split is refused unless `--allow-failed-checks` is given, and the card
records that flag (`allow_failed_checks`).

| Group (from the label run) | Parts, per citation bin | Used for |
|---|---|---|
| `target` | `build` 50% / `tune` 10% / `test` 40% (`split.fractions`) | vectors are built from build; layer and strength chosen on tune; reported on test |
| `guard`, `control` | `tune` 50% / `test` 50% (`split.other_fractions`; never build) | the price (guard) and the artefact check (control) |
| `excluded` | none (not in `split.csv`) | -- |

**Blocks** (decided 2026-10-14): two papers whose authors share a key stay in one part, so the same
person is never in build and in test. Key = surname + first initial + field (`wang_y|biology`;
`blocks.py`, with the project's one author key, `authorship/names.author_key`, the matcher's rule: so
"Wang, Yan", "Y. Wang" and "Yan Wang" in biology are one person, "Yan Wang" in chemistry another. A
paper with several authors links all of them; the blocks are the connected components. Every (bin,
group) cell first gets integer quotas from its size and its group's fractions (`parts.quotas`, largest
remainders: each part gets floor(size x fraction), the papers left over go one each to the parts with
the largest fractional parts; then, when the cell has at least as many papers as parts, every part
gets at least one paper, taken from the largest part -- so a cell of 4 targets gets build 2 / tune 1 /
test 1, not tune 0). Whole blocks are placed largest first (equal sizes in a seeded random order); a
block goes only to a part allowed for every group in it (a target and a guard together: tune or
test), and among those to the part whose deficit -- quota minus assigned, summed over the cells the
block touches -- is largest (`parts.py`). Single papers therefore meet the quotas exactly, while a
block spanning two bins keeps all its papers in one part; the card records the shares that came out
as `fractions_achieved`. The card records two leakage shares over the test
papers: `leakage_share`, those whose authors share surname + first initial (any field) with an author
of a build paper's true list -- after the blocks, only across fields; and `leakage_share_negatives`,
those whose authors share a key with a name in the *false* lists of a build paper's team item
(`data/prepared/mc_team.jsonl`; `null` while that file is not built), because the vectors see those
names as wrong answers. The test results are also reported without the leaking papers.

Worked example: targets t1 (bin 0-2, biology, authors "Y. Wang; K. Lee") and t2 (bin 257-512,
biology, "Yan Wang; J. Park") share `wang_y|biology`, so they form one block and both land in the
same part, say build. A guard paper g1 (biology, "K. Lee; M. Costa") shares `lee_k|biology` with t1,
so the block is {t1, t2, g1} and can only go to tune or test (a guard never builds).

**From a filter run** (no `--label-run`; base.yaml -> `split`; how split `v1` was made):
`knows_but_cant_say` papers (strict rule, column `group_strict`) in the chosen citation bins are cut
per bin into `build` 50% / `tune` 10% / `test` 40% (sorted ids, seeded shuffle, cut in that order);
`knows_and_says` papers are the `already_right` set; a seeded sample of `does_not_know` papers (300,
`n_unknown`) is the `unknown` set. Split `v1` (2026-10-07): source run
`filter/2026-10-05_qwen3-32b_full`, bins 257-512 to 2049-4096, seed 42 -> build 472, tune 94,
test 377, already_right 148, unknown 300. `tests/stages/split/test_pipeline.py` rebuilds it byte for
byte from its card.

## Reads

| Input | What |
|---|---|
| `data/runs/label/<run id>/paper_labels.csv`, `run.json` | With `--label-run`: `citation_bin`, `field` and `group` of every paper, through `stages/label/results.py`; `checks_passed` of the run card. |
| `data/prepared/papers_9108.csv` | With `--label-run`: `authors_json` for the block keys. |
| `data/prepared/mc_team.jsonl` (optional) | With `--label-run`: the build papers' false lists for `leakage_share_negatives`, through `stages/prepare/results.py`. |
| `data/runs/filter/<run id>/paper_groups.csv` | Without it: the groups of the filter run named in `config/base.yaml -> split.source_run`, through `stages/filter/results.py`. |
| `config/base.yaml -> split`, `seed` | `fractions` (targets, or the v1 papers), `other_fractions` (guard and control; a missing key stops the run), and for the filter-run path `source_run`, `bins`, `group`, `n_unknown`. |

The upstream run is checked first (exists, complete; from a label run also `checks_passed`).

## Writes

`data/splits/<name>/`:

| File | Content |
|---|---|
| `split.csv` | One row per chosen paper. From a label run: `paper_id`, `citation_bin`, `group`, `block_id`, `part`. From a filter run: `paper_id`, `bin`, `split`. |
| `card.json` | How the split was made and what it holds: `name`, `created`, `source_run` (the label run, or the filter run), `fractions`, `seed`, `group_rule` (the rule of each group in words), `counts` (papers per part), `split_sha256`; from a label run also `label_run`, `group_column` (`group` or `group_tight`), `bins`, `block_key`, `allow_failed_checks`, `sizes` (per bin x group x part), `fractions_achieved` (per bin x group: the share of each part of the group's fractions, 0.0 when none), `largest_block` (`block_id`, `size`, `n_blocks`), `leakage_share`, `leakage_share_negatives` (`null` without `mc_team.jsonl`), `n_excluded`; from a filter run `bins`, `group`, `n_unknown`. |

## Metrics

No metrics of its own (it asks no model). The columns of `split.csv`:

| Column | File | Meaning |
|---|---|---|
| `paper_id` | split.csv | Paper id (as in `data/prepared/papers_9108.csv`). |
| `citation_bin` | split.csv (from a label run) | Citation bin. |
| `group` | split.csv (from a label run) | `target`, `guard` or `control` (the label run's group; excluded papers are left out). |
| `block_id` | split.csv (from a label run) | The paper's block (0 = the largest); every paper of a block has the same `part`. |
| `part` | split.csv (from a label run) | `build`, `tune` or `test`. |
| `bin` | split.csv (from a filter run) | Citation bin. |
| `split` | split.csv (from a filter run) | `build`, `tune`, `test`, `already_right` or `unknown`. |

`results.load_split(name, splits=[...], groups=[...])` reads either format; `part_column(df)` says
which column holds the part.

## How to run

```bash
.venv/bin/python scripts/split/make.py --name v2 --label-run label/<run id> [--group-column group_tight] [--allow-failed-checks]   # plan v3
.venv/bin/python scripts/split/make.py --name v1b                                # the v1 way, from base.yaml -> split
```

It refuses to overwrite an existing split. No other stage makes a split: the later stages choose
one with `--split-tag NAME` (default `v1`) or `split:` in an experiment file, and stop if it does not
exist or if its source run was made with another model.
