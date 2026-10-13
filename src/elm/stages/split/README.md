# split -- the papers we steer, split once into build / tune / test

## What it does

Takes the paper groups of one filter run and chooses, once, the papers every later stage uses:

| Split group | Papers | Used for |
|---|---|---|
| `build` | `knows_but_cant_say` papers (strict rule, column `group_strict`) in the chosen citation bins, 50% per bin | building the steering vectors (vectors stage) |
| `tune` | the same, 10% per bin | choosing layer and strength (steer stage) |
| `test` | the same, 40% per bin | the reported result (steer stage) |
| `already_right` | `knows_and_says` papers (plain rule) in the same bins | steering must not break what already works |
| `unknown` | a seeded sample of `does_not_know` papers (plain rule) in the same bins, 300 by default (`n_unknown`) | only the old-style baseline vector |

Inside every bin the paper ids are sorted, shuffled with the seed and cut into build / tune / test
in that order, so the same inputs always give the same split. A split is **frozen** once a run has
used it; new settings get a new name (data.md). Only `scripts/split/make.py` creates splits.

Worked example, split `v1` (2026-10-07): source run `filter/2026-10-05_qwen3-32b_full`, bins
257-512 to 2049-4096, seed 42 -> build 472, tune 94, test 377, already_right 148, unknown 300
(the last two were called sanity and negative until 2026-10-08; same papers).

## Reads

| Input | What |
|---|---|
| `data/runs/filter/<run id>/paper_groups.csv` | The groups of the filter run named in `config/base.yaml -> split.source_run` (a run id such as `filter/2026-10-05_qwen3-32b_full`), read through `stages/filter/results.py`. |
| `config/base.yaml -> split`, `seed` | `bins`, `group`, `fractions`, `n_unknown`. |

## Writes

`data/splits/<name>/`:

| File | Content |
|---|---|
| `split.csv` | One row per chosen paper: `paper_id`, `bin`, `split`. |
| `card.json` | How the split was made: `name`, `created`, `source_run`, `bins`, `group`, `fractions`, `seed`, `n_unknown`, `group_rule` (the rule of each split group in words), `counts` (papers per split group), `split_sha256` (and `changes`, if any). |

## Metrics

No metrics of its own (it asks no model). The columns of `split.csv`:

| Column | File | Meaning |
|---|---|---|
| `paper_id` | split.csv | Paper id (as in `data/prepared/papers_9108.csv`). |
| `bin` | split.csv | Citation bin. |
| `split` | split.csv | `build`, `tune`, `test`, `already_right` or `unknown` (table above). |

## How to run

```bash
.venv/bin/python scripts/split/make.py --name v2
```

It refuses to overwrite an existing split. No other stage makes a split: the later stages choose
one with `--split-tag NAME` (default `v1`) or `split:` in an experiment file, and stop if it does not
exist or if its source run was made with another model.
