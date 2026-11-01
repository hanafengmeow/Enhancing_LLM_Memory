# choose (Step 3b): the model chooses among ALL its own candidates (GPU)

## What it does

For every paper of a complete Step 2 run, the model sees all its own deduplicated candidates, numbered, and answers by
generation only (the advisor's two selection variants; user, 2026-10-31/11-01). One question type per file in
`questions/`, one line each in `questions/__init__.py`:

| Question | Options | The model | Asked when | Pick |
|---|---|---|---|---|
| `lists` | the paper's distinct lists, shown by `shown_text` as written; `options: all` = every list in list_id order (`rule: null`), or an integer k = the top k of `rule` | chooses ONE number | 2 or more lists (1 list: it is the pick; none: no pick) | the list chosen by more than half of the orders, else none (`no_majority`) |
| `names` | the paper's distinct people, shown by `name` (first spelling), in person order; `options: all`, `rule: null` only | chooses EVERY author's number, or "none" | 1 or more people | the people chosen by more than half of the orders (maybe none) |

- Labels: numbers, "1: <text>" one per line (`numbered.py`): more than 26 options occur.
- Orders: the base order rotated by the shifts (j * n) // n_orders, j = 0 .. n_orders - 1, distinct shifts only, so
  every option stands early, in the middle and late (n = 30, 3 orders: shifts 0, 10, 20; n = 2: 2 orders; n = 1: 1).
- Parse (`questions/<question>.parse`): lists, the first integer in 1..n, else null; names, "none" as the first word
  is the empty set, else every integer in 1..n (deduplicated, in order), else null. Integers outside 1..n are kept
  apart in `out_of_range`.
- Votes (`numbered.tally`): per option, the orders whose answer chose it; an unparsed order votes for nothing but
  counts among the orders asked. The votes are stored, so Step 4 can use another threshold.
- Prompts: `gen_select/config/prompts/mc_choose_lists.txt` (mc_select.txt with numbers instead of letters) and
  `mc_choose_names.txt` (the same frame: choose every author, numbers separated by commas, or "none"; its examples'
  correct names are neither the first numbers nor consecutive). Neither states the number of options or that one is
  correct.

Nothing is scored here: the picks are scored and compared in Step 4.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/choose_<what>.yaml`) | every key required: `description`, `step` (choose), `model`, `tag`, `group_run` (`group/<run id>`), `question` (lists, names), `options` (all, or k for lists), `rule` (null with all), `papers` (a file of `data/inputs/`), `n_orders`, `batch_size`, `max_new_tokens` |
| the Step 2 run | `group.results.iter_groups`; checked by `../common/group_run.py` (fetched from Hugging Face when not here; complete, the same model, `rule` among its rankings when named, its sample run made from `papers`) |
| `papers` | each paper's title and year |

## Writes

`gen_select/data/runs/choose/<date>_<model>_<tag>/`: `choices.jsonl.gz` (one row per paper and order asked),
`picks.jsonl.gz` (one row per paper of the Step 2 run), compressed once the run is complete; `run.json`, `README.md`.
The data files go to Hugging Face, not git (`core/scripts/backup.py --experiment gen_select`).

## Columns

Defined once in `results.py` (`CHOICE_COLUMNS`, `PICK_COLUMNS`); every run's README prints them, and every row written
or read is checked against them (`../common/rows.py`).

## Resume

The orders are planned from the Step 2 run alone (papers in its order, each asked paper's orders 0, 1, ...), cut into
batches of `batch_size`; a stopped run continues at the first batch not complete (`../common/batches.py`). The run is
complete only when the rows written equal the orders planned (a plan with no question is refused).

## How to run

    python gen_select/scripts/choose/run.py --exp choose_<what>.yaml
