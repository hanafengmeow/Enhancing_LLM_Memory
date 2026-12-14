# choose (Step 3b): the model chooses among ALL its own candidates (GPU)

## What it does

For every paper of a complete Step 2 run, the model sees all its own deduplicated candidates, numbered, and answers by
generation only (the advisor's two selection variants; user, 2026-10-31). Every answer is recorded as written, with
the order it was asked in and the option ids at its numbers; nothing is parsed, voted or picked here (user,
2026-10-31: "record each answer, which order it was, and what that order maps to"): reading the answers is Step 4's.
One question type per file in `questions/`, one line each in `questions/__init__.py`:

| Question | Options | The prompt asks the model to | Asked when |
|---|---|---|---|
| `lists` | the paper's distinct lists, shown on one line as its names joined by ", " (questions/lists.list_text, which calls the core's `shared_core.authorship.lists.option_text`; user, 2026-11-01); `options: all` = every list (`rule: null`), or an integer k = the top k of `rule` | choose ONE number | 2 or more lists; a paper with 1 list or none is not asked and gets no row |
| `names` | the paper's distinct people, each shown once by `name` (first spelling) on one line with single spaces (user, 2026-11-01); `options: all` = every person (`rule: null`), or an integer k = the top k people of the people's rule `rule` (user, 2026-11-11; a paper with fewer people shows them all) | choose EVERY author's number, or "none" | 1 or more people; a paper with none is not asked and gets no row |

- Labels: numbers, "1: <text>" one per line (the core's `shared_core/authorship/questions/numbered.py`): more than 26
  options occur (up to 30 lists and 329 people a paper in group/2026-10-28_qwen3-32b_t07-p08-k20-first30).
- Base order: a seeded random permutation of each paper's options, the options sorted by sha256("<seed>|<paper
  id>|<option id>") (`numbered.shuffled`; setting `seed`). Why: in the order first written the most frequent list
  stood first in 21.4% of the 3,297 papers with one most frequent list (chance 6.5%; seed 42: 6.9%; code-review P2,
  recounted on t07-p08-k20-first30), so position and frequency were confounded.
- Orders: the base order rotated by the shifts (j * n) // n_orders, j = 0 .. n_orders - 1, distinct shifts only (n =
  30, 3 orders: shifts 0, 10, 20; n = 2: 2 orders; n = 1: 1). Each option stands once in each third of the numbers,
  but within a third the options keep their base order, so a position preference is spread, not averaged out.
- Batches: the planned questions sorted by prompt token length, longest first (`pipeline.by_length`), then cut into
  batches of `batch_size`, so a batch holds prompts of about one length (little padding) and the largest batch
  comes first. With `batch_order: bins` the sorted questions are then taken paper by paper in turns over the citation
  bins (`pipeline.by_bins`): every bin is in the first turn, and a run stopped at a time limit holds the same number
  of papers of every bin until the smallest bin runs out (then each bin until it runs out).
- `max_new_tokens` lets the longest possible answer through (names: every number of the paper with the most people;
  the derivation is in the config); `finish_reason` records any answer cut anyway.
- Prompts: `gen_select/config/prompts/mc_choose_lists.txt` (mc_select.txt with numbers instead of letters) and
  `mc_choose_names.txt` (the same frame: choose every author, numbers separated by commas, or "none"; its examples'
  correct names are neither the first numbers nor consecutive). Neither states the number of options or that one is
  correct. The experiment file names its prompt (`prompt`, one of the question's PROMPTS); `mc_choose_lists_v2.txt`
  (user, 2026-11-25) keeps the two examples with the true list at 3 and 4, says "a number from 1 to {n}" ({n} = the
  options shown) and that the order is random.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/choose_<what>.yaml`) | every key required: `description`, `step` (choose), `model`, `tag`, `group_run` (`group/<run id>`), `question` (lists, names), `prompt` (a file of `config/prompts/` among the question's PROMPTS: lists `mc_choose_lists.txt` or `mc_choose_lists_v2.txt`, names `mc_choose_names.txt`), `options` (all, or k = the top k of `rule`), `rule` (null with all; with k a rule of the lists for `lists`, of the people for `names`), `papers` (a file of `data/inputs/`), `paper_fraction` (null = every paper; f in (0, 1] = the same share f of every citation bin, `pipeline.bin_share`), `seed` (integer >= 0; also orders the papers of `bin_share`), `n_orders`, `batch_order` (length, or bins: then paper by paper in turns over the citation bins, `pipeline.by_bins`), `batch_size`, `max_new_tokens` |
| the Step 2 run | `group.results.iter_groups`; checked by `../common/group_run.py` (fetched from Hugging Face when not here; complete, the same model, `rule` among its `rankings` (lists) or `people_rankings` (names) when named, its sample run made from `papers`) |
| `papers` | each paper's title and year |

## Writes

`gen_select/data/runs/choose/<date>_<model>_<tag>/`: `choices.jsonl.gz` (one row per paper and order asked),
compressed once the run is complete; `run.json`, `README.md`. The data file goes to Hugging Face, not git
(`core/scripts/backup.py --experiment gen_select`).

## Columns

Defined once in `results.py` (`CHOICE_COLUMNS`); every run's README prints them, and every row written or read is
checked against them (`shared_core.common.answer_runs.rows`). `shown[x - 1]` is the option id behind number x of an answer.
`results.option_names(question, line, option_id)` gives back the names the prompt showed for an option id (the
same question code that built the prompt; `line` is the paper's line of the Step 2 run), and
`results.option_ids(question, line, options, rule)` the ids the question selects for a paper before the shuffle (also
for a paper that was not asked), for readers outside gen-select.

## Resume

The questions are planned from the Step 2 run and the settings alone (papers in its order, each asked paper's orders
0, 1, ...), sorted by prompt length with the run's tokenizer (ties in plan order), with `batch_order: bins` then taken
in turns over the citation bins (`pipeline.by_bins`, which depends only on that order and the papers file), and cut
into batches of `batch_size`; a stopped run builds the same batches and continues at the first batch not complete
(`shared_core.common.answer_runs.batches`). The run is complete only when the rows written equal the questions planned (a plan with no
question is refused).

## How to run

    python gen_select/scripts/choose/run.py --exp choose_<what>.yaml
    python gen_select/scripts/choose/run.py --exp choose_<a>.yaml --exp choose_<b>.yaml

With `--exp` given several times (`pipeline.run_choose_many`) the runs are made one after another in one process,
the model loaded once, by the first run that is not complete; each is its own run (folder, settings, resume), a
complete one is passed over. The files must name one model and each its own tag, and `--tag` goes with one file
only: this and every file's keys and values are checked before the first run starts; a file's Step 2 run, its plan and
its settings are checked when its turn comes, so a later file that does not fit stops the process there, the earlier
runs complete.
