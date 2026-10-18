# filter (Step 1) -- which papers does the model know, and which can it say?

## What it does

Two paths, one run folder format. **The measure path** (plan v3 step 1, `measure/run.py`, `measure/mc.py` (the multiple-choice orders and the letter-mass stop) and
`measure/report.py`) is the default and the one the label, gap and later stages read.
**The old path** (the folder `old/`: `runner.py`, `backends.py`, `groups.py`, `report.py`,
`compare.py`) is the Step 1 of the 10/5 runs. It runs only with `--old-path` (`run_openrouter.py` runs
nothing else) and stays only so those runs' summaries still rebuild byte for byte and the OpenRouter
runs can be repeated; no plan-v3 stage accepts its output (the label stage refuses its multiple-choice
rows). Each path refuses the other's options, so an old-path experiment file never runs the measure path
by mistake. `pipeline.py` holds the entry points of the scripts and picks the summary of a run by its
run card.

### The measure path (plan v3)

For every candidate paper, in batches on a GPU:

- the **open question** ("who are the authors of ...?"), greedy, at most 96 tokens, `batch_size`
  prompts per left-padded batch; the answer is scored with the metric panel
  (`authorship/metrics/panel.py`: parse class, M, H, U, HR2, FA@1, exact ...) and the first name the
  model wrote is kept in the shared format "initial. surname" (the gap stage scores it as a candidate);
- the **team multiple choice** (`data/prepared/mc_team.jsonl`: the three wrong options are the real
  author lists of three other papers of the same field and size, every name "initial. surname", at
  most 8 names then "et al."), asked in its four stored orders (ABDC, BCAD, CDBA, DACB over true,
  false 1, false 2, false 3: the true list sits once in each position), `mc_batch_size` prompts per
  forward pass; per order the probabilities of the letters A-D at the answer position are stored, with
  their sum (the letter mass), the argmax letter, each letter token alone ("A" and " A") and the
  `top_tokens` most probable next tokens (base.yaml `filter.measure`: 5; so a low mass can be explained
  without a new GPU run). A low mass stops the run: once a kind's first `mass_check_orders` orders
  (base.yaml `filter.measure`: 256, 8 batches of 32) are written (all of them for a smaller kind), a mean
  mass below `label.letter_mass_min` of base.yaml (0.5) raises `LowLetterMassError` (the model does not
  answer with a letter), and the mean of the whole kind is printed at its end, a WARNING below the
  threshold. The threshold, the number of orders checked and `top_tokens` are settings of the run
  (`letter_mass_min`, `mass_check_orders`, `mc_top_tokens` in run.json), so a later segment of a chain
  with other values is refused. A NaN or infinite probability raises at once (it is never scored as an answer); with kind `team_b` in `grid.kinds`, the
  **second draw** (`data/prepared/mc_team_b.jsonl`: three other real teams for a seeded sample of 500
  papers, never the first draw's sources or lists) is asked the same way for the papers that have an
  item, its rows marked `kind: team_b`, so the label stage can say how far the pass label depends on
  which false lists were drawn; with kind `coauthor`, the **coauthor question**
  (`data/prepared/mc_coauthor.jsonl`: the true list against three lists that each replace the same author,
  never the first, by a real co-author of the first author) for the papers that have an item, rows marked
  `kind: coauthor`, from which the label stage marks the known papers that know the full list;
- the **noise re-run**: `noise_rerun` papers evenly spaced through the list are answered again at
  `noise_batch_size` (1 = one at a time); `changed` says whether the text differs from the first
  answer, so the share of answers that batching alone changes is measured on the real model.

Nothing is labelled here: recall levels, outcomes and groups are the label stage's
(`stages/label/`), computed from these rows on a CPU, so a changed rule never needs a new GPU run.

### The old path

Up to four **multiple-choice (MC)** questions per paper (one per MC mode, see
`stages/prepare/README.md`), each asked twice with the options shuffled (shuffle 0 = the stored
order, shuffle 1 = a seeded order in which the correct letter moves; `no_title` uses exactly the
`random_field` shuffles), and the open question, one question at a time. Every paper then gets a
group: **knows_but_cant_say** (MC right in both shuffles, open answer mostly wrong, HR2 > 0.5),
**knows_and_says**, **does_not_know**. "MC right" means `random_field`; the **strict** rule also
needs the `no_title` control NOT right in both shuffles; `knows_hard` counts the papers that pass
`collaborator_swap`. Two backends (old/backends.py): a **local** model (the letter is the argmax of the
next-token probability of A/B/C/D) or a hosted model through **OpenRouter** (the letter is read from
the text; letter probabilities from first-token logprobs when the provider returns them).

## Reads

| Input | What |
|---|---|
| `data/prepared/papers_9108.csv` | The papers (prepare stage). |
| `data/prepared/mc_team.jsonl` | Measure path: the team items (options in the canonical order, the four orders), through `stages/prepare/results.load_mc_team`. Must exist (`scripts/prepare/build_team_items.py`). |
| `data/prepared/mc_team_b.jsonl` | Measure path, kind `team_b`: the second draw's items for the sampled papers, through `stages/prepare/results.load_mc_team_b`. Must exist when `team_b` is in `grid.kinds` (the same script builds it). |
| `data/prepared/mc_coauthor.jsonl` | Measure path, kind `coauthor`: the coauthor items, through `stages/prepare/results.load_mc_coauthor` (built by `scripts/prepare/build_coauthor_items.py`). Must exist when `coauthor` is in `grid.kinds`. |
| `data/prepared/mc_<mode>.jsonl` | Old path: the MC questions of each mode. A mode without its file is skipped; it can be added later by running the same command again. |
| `config/prompts/` | `open_question.json`, `mc_recognition.txt` (and, old path, `mc_no_title.txt`); their sha256 is part of the run's settings. |
| `data/cache/filter/` | OpenRouter only: one JSON file per request, so a stopped run continues without paying twice (deletable; each finished run keeps its own copy in `raw.tar.gz`). |

## Writes

One folder per run: `data/runs/filter/<date>_<model>_<tag>/`, for example
`data/runs/filter/2026-10-05_qwen3-32b_full/` (old path) or `..._qwen3-32b_v3-measure/` (measure path).

- `<model>` is the model's name in `config/models.yaml` (`qwen3-32b`; the last part of its id in lower case).
- `<tag>` is `full` for all papers, or `smoke<N>` for a test on N papers (`--limit N`: N papers
  evenly spaced from the lowest to the highest citation bin). Choose another with `--tag`.
- Same date + model + tag = same folder, so running the same command again continues the run (to
  continue a run from an earlier day: `--run-dir data/runs/filter/<folder>`). Different settings
  never share a folder: the script refuses and asks for a new `--tag`. Every line is appended as soon
  as its batch is done; a run killed in the middle of a write leaves a torn last line, which the next
  run drops and redoes. Measure path: the settings include the model identity (`model_revision`,
  `chat_template_sha256`), so other weights or another chat template are refused too; the batch sizes
  alone may change while every result file is still empty (a crash before the first row); `--no-resume`
  is refused on a folder that already holds rows (they would be written twice); a run is continued only
  by the code commit that started it (`run.json` keeps a `segments` list of commit, versions and GPU; a later
  commit whose differing files can change the rows is refused unless `--accept-code-change REASON` records
  the user's decision in `run.json` `code_changes_accepted` and the README);
  the checks that need no model run before the model is loaded, and a folder that already holds a
  complete run is reported and left alone (a later task of a cluster chain ends without error).
- **Shards** (measure path; `common/shards.py`). `--shard K/N` (N >= 2) answers papers K, K+N, K+2N, ... of
  the list after `--limit` (the papers are stored bin by bin, so every shard spans every citation bin),
  re-answers its share of the noise papers an unsharded run would pick (`measure/open.noise_papers`: the
  `noise_rerun` evenly spaced papers of the whole list, restricted to the shard), checks the letter mass on its
  own rows, and writes its own folder `<date>_<model>_<tag>.shard<K>of<N>/` whose `run.json` and `settings`
  carry `shard: {k, n}` (every other setting is the same as the unsharded run's). A shard run is complete when
  its own rows are done, but no stage accepts it as an upstream ("merge the shards first"). `--merge-shards N`
  (the same command, no model loaded; `measure/merge.py`) refuses unless all N shards exist, are complete and
  agree on every setting but the shard, on the model identity, the upstream runs, the experiment file and the
  code commit (a differing commit only when no file that can change the rows differs), and together hold every
  paper exactly once; then it writes `<date>_<model>_<tag>/`: the three row files in the order an unsharded
  run writes them (the lines verbatim), `expected` summed, `run.json` with `shard: null` and `shards: [the N
  shard references]`, and the summary rebuilt by `measure/report.py`. The merged files equal an unsharded run's
  row for row except `batch_id` of the open and noise rows (the batch inside the shard); the shard folders stay
  (raw data). Example: `--shard 2/3` on 9,108 papers answers the 3,036 papers at positions 2, 5, 8, ...

| File | What it is | One row / line is |
|---|---|---|
| `run.json` | The run card: model, settings (`mode: measure` for the measure path), the counts expected and written, providers, token usage and cost (OpenRouter), input and prompt files with their sha256, code version (git), torch / transformers versions and GPU, `segments` (one entry per change of code commit, versions or GPU, with its time), the experiment file if one was used. Measure path: `status` is complete only when the distinct rows (papers; paper x kind x order) equal the expected counts exactly and no row is written twice (an order written twice is refused by results.load_measure_mc; `requests.duplicate_rows` counts repeated open and noise rows); `shard: {k, n}` in a shard run (null otherwise) and `shards: [...]` (the shard runs it was merged from) in a merged run. | |
| `README.md` | Written by the code: the result in 3 sentences, every file and column, sample prompts. | |
| `mc_results.jsonl` | Every multiple-choice answer. | measure path: one paper x kind x order; old path: one paper x mode x shuffle |
| `open_results.jsonl` | Every open-question answer with its score. | one paper |
| `open_results_noise.jsonl` | Measure path: the noise re-run. | one re-answered paper |
| `bin_table.csv` | Summary per citation bin (last row `all`). | one citation bin |
| `paper_groups.csv` | Old path: everything about each paper in one row, with its group. | one paper |
| `raw.tar.gz` | OpenRouter runs: the raw, unchanged responses (checked after packing). | one request |
| `run.log` | If kept: what the script printed while running. | |

A comparison of old-path runs (`compare_models.py --name NAME`) is a run of this stage too:
`data/runs/filter/<date>_compare-<NAME>/` with `comparison.csv` (one row per run), `run.json` and
`README.md`.

## Metrics

Shared metrics, defined in [`authorship/metrics/README.md`](../../authorship/metrics/README.md):
`m`, `h`, `u`, `hr2`, `hr4`, `hr5`, `perfect`, `n_names`, `matched`, `hallucinated`, `unretrieved`,
and the panel's `parse_class`, `names`, `fa1`, `first_is_any_true`, `exact`.
This stage's own columns:

| Column | File | Meaning |
|---|---|---|
| `paper_id`, `title`, `year`, `field`, `citations`, `citation_bin`, `n_authors` | paper_groups.csv (`paper_id` in every file; `citation_bin` also in the old open_results.jsonl) | The paper (from `data/prepared/papers_9108.csv`). |
| `generated_text` | open_results.jsonl, open_results_noise.jsonl, paper_groups.csv | The model's raw answer to the open question. |
| `finish_reason` | open_results.jsonl, open_results_noise.jsonl (measure) | `stop` (the model wrote an end-of-turn token) or `length` (cut by `max_new_tokens`; the panel classes it `cut_off`). |
| `n_tokens` | open_results.jsonl, open_results_noise.jsonl (measure) | Tokens of the answer before the end token. |
| `own_first_name` | open_results.jsonl, open_results_noise.jsonl (measure) | The first name the model wrote (`names[0]`, cut to its first 6 words, `authorship/names.cap_words`: the text before the first ";" can be a sentence) as "initial. surname" (`authorship/names.initial_surname`); `null` when it wrote no name. The gap stage scores it as candidate -1, capped the same way, so `own_margin` compares names and not lengths. |
| `batch_id` | open_results.jsonl, open_results_noise.jsonl (measure) | Number of the batch the answer was generated in (0, 1, ...; continued on a resume), so answers that shared a batch can be found. |
| `changed` | open_results_noise.jsonl (measure) | 1 if the re-run's text differs from the first answer of the same paper in open_results.jsonl (batching noise), else 0. |
| `kind` | mc_results.jsonl (measure) | The multiple-choice kind: `team` (the wrong options are the real author lists of three other papers); `team_b` (the second, independent draw of those lists, asked for the sampled papers of `mc_team_b.jsonl` only); `coauthor` (the true list against three lists that each replace the same author by a real co-author of the first author, asked for the papers of `mc_coauthor.jsonl`). |
| `order_index` | mc_results.jsonl (measure) | Which stored order was shown: 0-3 = ABDC, BCAD, CDBA, DACB over the canonical options (true, false 1, false 2, false 3). |
| `mass` | mc_results.jsonl (measure) | The four letter probabilities summed. Close to 1 = the model answers with a letter; the label stage counts an order below 0.5 as not correct. |
| `letter_token_probs` | mc_results.jsonl (measure) | Each letter token alone, keyed by its text: `{"A": .., " A": .., "B": .., ...}` (`probs` is the sum per letter), 6 significant digits. Says whether the model writes the letter with or without a leading space. |
| `top_tokens` | mc_results.jsonl (measure) | The `mc_top_tokens` (run.json; base.yaml `filter.measure.top_tokens`: 5) most probable next tokens at the answer position, `[token id, text, probability]` (6 significant digits), e.g. `[[32, "A", 0.61], [33, "B", 0.2], [151667, "<think>", 0.05], ...]`: what the model wants to write instead when the mass is low. |
| `mode` | mc_results.jsonl (old) | Which MC construction: `random_field`, `same_field_swap`, `no_title` or `collaborator_swap`. |
| `shuffle` | mc_results.jsonl (old) | 0 = options in the stored order; 1 = shuffled so the correct letter moves. |
| `order` | mc_results.jsonl | The original (old) or canonical (measure) option indexes in the order shown. `[1, 2, 0, 3]` means stored option 1 was shown as A; in the measure path 0 is the true list. |
| `correct_label` | mc_results.jsonl | The correct letter in this order. |
| `probs` | mc_results.jsonl | Probability of each letter A-D. Local: from the next-token distribution ("A" and " A" summed). OpenRouter: from first-token logprobs, or `null` when the provider gives none. |
| `chosen` | mc_results.jsonl | The letter the model picked (local: the highest probability; `null` if no letter was found, counted as wrong). |
| `correct` | mc_results.jsonl | 1 if `chosen` equals `correct_label`, else 0. |
| `prob_correct` | mc_results.jsonl (old) | `probs[correct_label]`, or `null`. |
| `answer_text` | mc_results.jsonl (old) | OpenRouter: the raw text answer. Local: `null`. |
| `provider` | both jsonl files (old) | OpenRouter: the company that served this request (it can differ between requests). Local: `null`. |
| `cache_key` | both jsonl files (old) | OpenRouter: name of the raw response file (`raw/<cache_key>.json` in `raw.tar.gz`). Local: `null`. |
| `mc_v1_acc`, `mc_v1_all_correct` | paper_groups.csv, bin_table.csv (`mc_v1_acc`) | `random_field`: share of its questions answered right, and 1 if right in EVERY shuffle. |
| `mc_v2_acc`, `mc_v2_all_correct` | paper_groups.csv | The same for `same_field_swap`. Empty if not run. |
| `mc_no_title_acc`, `mc_no_title_all_correct` | paper_groups.csv | The same for the `no_title` control. Empty if not run. |
| `mc_collab_acc`, `mc_collab_all_correct` | paper_groups.csv | The same for `collaborator_swap`. Empty if the paper has no such question. |
| `knows` | paper_groups.csv | True if `random_field` was right in every shuffle. |
| `cant_say` | paper_groups.csv | True if `hr2` > 0.5 (`label.recall_failure_threshold`, the one HR2 threshold). |
| `group` | paper_groups.csv | Plain rule: `knows_but_cant_say`, `knows_and_says` or `does_not_know` (from `knows` and `cant_say`). |
| `knows_strict` | paper_groups.csv | True if `knows` AND the `no_title` control was NOT right in every shuffle. Empty if the control was not run. |
| `knows_hard` | paper_groups.csv | True if `collaborator_swap` was right in every shuffle. Empty if not run for this paper. |
| `group_strict` | paper_groups.csv | Strict rule: like `group` but built from `knows_strict`; `not_measured` without the control. |
| `bin` | bin_table.csv | Citation bin; the last row `all` is every paper. |
| `n` | bin_table.csv | Number of papers. |
| `exact_%` | bin_table.csv (measure) | % of papers whose open answer is exactly the true list (`exact` = 1). |
| `mean_hr2` | bin_table.csv, comparison.csv | Mean HR2 of the open answers. |
| `fa1_%`, `first_any_true_%` | bin_table.csv (measure) | % of papers whose first name written is the first true author / any true author. |
| `refusal_%`, `cut_off_%` | bin_table.csv (measure) | % of open answers whose `parse_class` is `refusal` / `cut_off`. |
| `mean_n_names` | bin_table.csv (measure) | Mean number of names in the open answers. |
| `team_n` | bin_table.csv (measure) | Papers asked the `team` multiple choice (another kind gets the same four columns under its name). |
| `team_acc` | bin_table.csv (measure) | Share of the `team` orders answered right. |
| `team_all_orders_%` | bin_table.csv (measure) | % of those papers right in every order asked. |
| `team_mass_mean` | bin_table.csv (measure) | Mean letter mass of the `team` orders. |
| `team_b_n`, `team_b_acc`, `team_b_all_orders_%`, `team_b_mass_mean` | bin_table.csv (measure) | The same four for the second draw (kind `team_b`): only the sampled papers are asked, so `team_b_n` is about 38 per bin; present only when the run asked `team_b`. |
| `coauthor_n`, `coauthor_acc`, `coauthor_all_orders_%`, `coauthor_mass_mean` | bin_table.csv (measure) | The same four for the coauthor question (kind `coauthor`): only the papers of `mc_coauthor.jsonl` are asked (no single-author papers, none without enough co-authors); present only when the run asked `coauthor`. The columns of each kind come after `mean_n_names` in the order of `grid.kinds`. |
| `noise_n`, `noise_changed_%` | bin_table.csv (measure) | Papers of the noise re-run in the bin, and the % whose text changed. |
| `mc_v1_both_right_%` | bin_table.csv, comparison.csv | `random_field`: % of papers right in both shuffles. |
| `mc_v2_both_right_%`, `mc_no_title_both_right_%`, `mc_collab_both_right_%` | bin_table.csv, comparison.csv | The same for the other modes (empty if not run). |
| `n_collab` | bin_table.csv | Papers that have a `collaborator_swap` question. |
| `open_perfect_%` | bin_table.csv, comparison.csv | % of papers whose open answer is exactly the true list. |
| `n_knows_but_cant_say` | bin_table.csv, comparison.csv | Papers in that group by the plain rule. |
| `n_kbcs_strict` | bin_table.csv, comparison.csv | The same by the strict rule. |
| `n_knows_hard` | bin_table.csv, comparison.csv | Papers that pass `collaborator_swap` in both shuffles. |
| `run` | comparison.csv | The run folder compared. |
| `n_papers` | comparison.csv | Papers in that run. |
| `n_knows_and_says`, `n_does_not_know` | comparison.csv | Papers in those groups (plain rule). |

Worked example (measure path). A paper with true authors A, B, C; the model answers "A; X; Y"
(`finish_reason` stop, `parse_class` clean_list): m = 1, h = 2, u = 2, hr2 = 0.8, fa1 = 1, exact = 0,
`own_first_name` = "A. Surname". Its team question in order 2 (CDBA: `order` = [2, 3, 1, 0]) shows
the true list as D, so `correct_label` = D; `probs` {A 0.05, B 0.10, C 0.15, D 0.65}, `mass` 0.95,
`chosen` D, `correct` 1.

## How to run

**Measure path (GPU, plan v3, the default; the results every later stage reuses, see experiments.md).**
On the cluster through `scripts/cluster/submit.sh` (docs/cluster.md), or on any GPU machine:

```bash
python scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml --limit 5 --tag smoke-measure   # smoke test (Qwen3-32B), own folder
python scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml                                # all 9,108 papers, one job
python scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml --shard 2/3                    # shard 2 of 3 (papers 2, 5, 8, ...), one of 3 jobs at once
python scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml --merge-shards 3               # then: merge the 3 shard folders (CPU, no model)
python scripts/filter/run_local.py --limit 5 --tag smoke-team                                                     # without an experiment file: kind team, base.yaml defaults
```

On the cluster the sharded run is one command, `scripts/cluster/submit.sh --shards 3 --pack ...` (the N shards at
the same time in one job with N GPUs, and the merge job after it; docs/cluster.md d).

The experiment file sets `grid.kinds` (`[team, team_b, coauthor]`), `grid.orders` (4), the batch sizes
and the noise re-run (`noise_rerun: 400`, `noise_batch_size: 1`); `grid.mass_check_orders` and
`grid.top_tokens` may be set too. Every one of them is also a flag (`--kinds`, `--orders`,
`--batch-size`, `--mc-batch-size`, `--noise-rerun`, `--noise-batch-size`, `--mass-check-orders`,
`--top-tokens`; a 0 is refused, never read as "default"; `--noise-rerun 0` means no re-run). Without the
file and the flag, these six options take their values from base.yaml `filter.measure` (the code holds
no second default); the kinds default to `team` and the orders to all four. The smoke test prints the
mean letter mass of each kind; a mean below 0.5 over a kind's first orders stops the run.

**Old path, local model (GPU; only for the record of the 10/5 runs, about 7.5 h for all papers).**

```bash
python scripts/filter/run_local.py --old-path --exp config/experiments/filter_cluster_full.yaml --limit 5 --tag smoke-filter   # smoke test (Qwen3-32B), own folder
python scripts/filter/run_local.py --old-path --exp config/experiments/filter_cluster_full.yaml                                # all 9,108 papers (81,972 model calls)
python scripts/filter/run_local.py --old-path --model qwen3-8b --mc-modes random_field no_title                                # without an experiment file
```

Without `--old-path`, `--mc-modes`, `--n-shuffles` and an experiment file with `grid.mc_modes` are
refused (they belong to the old path); with it, the measure options are refused. Models are named by
their key in `config/models.yaml`; flags override the experiment file.

Before anything is loaded (and before any OpenRouter request), every key of the experiment file is checked
against the keys the chosen path reads (`pipeline.check_experiment`): at the top level `description`,
`stage`, `model`, `tag`, `backend`, `papers`, `grid`; in `papers` only `limit`; in `grid` the measure
path's `kinds`, `orders` and the six options above, or the old path's `mc_modes`, `n_shuffles` (and
`workers` on OpenRouter). Any other key, for example the typo `mc_batch_sise: 16`, is refused with its
name instead of leaving `mc_batch_size` at its base.yaml value unnoticed.

Both paths write one line per answer and can be resumed: run the same command again and it skips
what is done. The run is summarised at the end (`scripts/filter/summarize.py` does that alone for a
run still in progress). A finished run (`run.json` says complete) is never rewritten, not even by
`summarize.py`; `summarize.py --run-dir <folder> --rebuild-check` rebuilds its summaries and README
in a temporary folder and prints whether they are byte-identical to the run's files.

**OpenRouter (laptop, no GPU; paid -- only when the user asked; old path only).** Put
`OPENROUTER_API_KEY=...` in `.env` (copy `.env.example`; the key is never printed or written to a
result or cache file), then:

```bash
.venv/bin/python scripts/filter/run_openrouter.py --models qwen3-32b --limit 20   # smoke test first
.venv/bin/python scripts/filter/run_openrouter.py --models qwen3-8b qwen3-14b qwen3-32b
```

The models' `openrouter_id` (config/models.yaml) is asked. The script lists the matching model ids
before any paid call, so a wrong id is caught; it packs each
run's raw responses into `raw.tar.gz` and prints a comparison table. The smoke test's papers cost
nothing again in the full run (they are in the cache). `--workers` (default 8) sets the parallel
requests; on rate limits (HTTP 429) the script waits and retries.

- **Cost.** 4 MC modes x 2 shuffles + 1 open question = 9 requests per paper, so 9,108 papers =
  81,972 requests per model, about 31.4M input tokens (Qwen3 tokenizer) + at most 1.0M output
  tokens. For `qwen/qwen3-32b` at the price of 2026-10-02 ($0.08 in / $0.28 out per million
  tokens) that is about $2.80 ($2.17 without `collaborator_swap`); 8B ($0.117 / $0.455) and 14B
  ($0.12 / $0.24) cost about the same. The real 32B run (3 modes) cost $2.50. Prices change.
- **Time.** A guess, not measured: at 1-2 s per request, 81,972 requests with 8 workers take about 3-6 hours.
- **Caveats.** The hosted model may differ from the local one (quantisation, chat template):
  only 10.6% of OpenRouter answers matched a local run word for word (2026-10-08). On 2026-10-02
  only `qwen/qwen3-14b` returned logprobs (`probs` is empty for 8B and 32B; the letter is read from
  the text). Thinking is switched off with `reasoning: {enabled: false}`; if a provider ignores it
  the answers come back empty and the script prints a **WARNING** (more than 5% empty answers) --
  do not trust such a run.

**Compare old-path runs** (any time, CPU): `.venv/bin/python scripts/filter/compare_models.py [--name NAME]`
(old/compare.py; a measure run is left out of the comparison: it has no groups).
