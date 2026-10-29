# select (Step 3): the model's own top lists as a multiple-choice question (GPU)

## What it does

For every paper of a complete Step 2 run, the top `n_options` lists of one ranking rule (`rule`, rule A
`count_then_names` in the design) become the options of one multiple-choice question (`question.py`):

- Options: shown as the model wrote them (Step 2's `shown_text`), not reformatted. A paper with fewer lists has fewer
  options; with one list, no question (that list is its pick); with none, no question and no pick.
- Prompt: `gen_select/config/prompts/mc_select.txt`, one file for any number of options: the prior work's recognition
  prompt without the number of options, without "Exactly one is correct", with the task "choose one author list, the
  one most likely to be correct"; its two examples unchanged; options listed `A: <text>`, one per line.
- Orders: `m` options are asked in `m` orders (rotations: each option once at each letter).
- Per order, two readouts: the probability of each option letter as the next token (one forward pass,
  `shared_core.llm.scoring.letter_readout_batch`) and a greedy answer of at most `max_new_tokens` tokens
  (`shared_core.llm.generation.generate_batch`) with the letter read from it (`question.parse_letter`).
- Picks (`picks.py`): by probability, the option with the highest mean letter probability over the orders; by
  generation, the option chosen in most orders; a tie goes to the option higher in the rule's order.

Nothing is scored here: the picks are scored and compared in Step 4.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/select_<what>.yaml`) | every key required: `description`, `step` (select), `model`, `tag`, `group_run` (`group/<run id>`), `rule`, `papers` (a file of `data/inputs/`), `n_options` (2 to 8), `batch_size`, `max_new_tokens`, `top_tokens` (next tokens kept per order) |
| the Step 2 run | `group.results.iter_groups`; its file fetched from Hugging Face when it is not here (`../common/fetch.py`); checked: complete, the same model, `rule` among its rules, its sample run made from `papers` |
| `papers` | each paper's title and year |

## Writes

`gen_select/data/runs/select/<date>_<model>_<tag>/`: `choices.jsonl.gz` (one row per paper and order asked),
`picks.jsonl.gz` (one row per paper), compressed once the run is complete; `run.json`, `README.md`. The data files go
to Hugging Face, not git (`core/scripts/backup.py --experiment gen_select`).

## Columns

Defined once in `results.py` (`CHOICE_COLUMNS`, `PICK_COLUMNS`); every run's README prints them, and every row written
or read is checked against them (`../common/rows.py`).

## Resume

The orders are planned from the Step 2 run alone (papers in its order, each paper's orders 0..m-1), cut into batches
of `batch_size`; a stopped run continues at the first batch not complete (`../common/batches.py`).

## How to run

    python gen_select/scripts/select/run.py --exp select_<what>.yaml
