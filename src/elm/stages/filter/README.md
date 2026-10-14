# filter (Step 1) -- which papers does the model know, and which can it say?

## What it does

For every candidate paper the model is asked

- up to four **multiple-choice (MC)** questions ("which of these four author lists is the right
  one?", one per MC mode, see `stages/prepare/README.md`), each asked twice with the options
  shuffled (shuffle 0 = the stored order, shuffle 1 = a seeded order in which the correct letter
  moves; `no_title` uses exactly the `random_field` shuffles), and
- one **open question** ("who are the authors of ...?"), answered with greedy decoding and scored
  against the true authors with the shared scorer (`authorship/metrics/`).

Every paper then gets a group:

- **knows_but_cant_say** -- MC right in both shuffles, open answer mostly wrong (HR2 > 0.5). *These are the papers we steer.*
- **knows_and_says** -- MC right in both shuffles, open answer mostly right.
- **does_not_know** -- MC wrong at least once.

"MC right" means `random_field` (the plain rule, kept for comparison with earlier runs). The
**strict** rule also needs the `no_title` control NOT to be right in both shuffles (so the title
was really needed); `knows_hard` counts the papers that pass the hard `collaborator_swap` mode.
There is no automatic "enough / not enough" verdict: compare the models with
`scripts/filter/compare_models.py`.

Two ways to ask (backends.py): a **local** model (the original weights on a GPU: the letter is the
argmax of the next-token probability of A/B/C/D) or a hosted model through **OpenRouter** (the
letter is read from the text; letter probabilities from first-token logprobs when the provider
returns them).

## Reads

| Input | What |
|---|---|
| `data/prepared/papers_9108.csv`, `data/prepared/mc_<mode>.jsonl` | The papers and their MC questions (prepare stage). A mode without its file is skipped; it can be added later by running the same command again. |
| `config/prompts/` | `open_question.json`, `mc_recognition.txt`, `mc_no_title.txt` (their sha256 is part of the run's settings). |
| `data/cache/filter/` | OpenRouter only: one JSON file per request, so a stopped run continues without paying twice (deletable; each finished run keeps its own copy in `raw.tar.gz`). |

## Writes

One folder per run: `data/runs/filter/<date>_<model>_<tag>/`, for example
`data/runs/filter/2026-10-05_qwen3-32b_full/`.

- `<model>` is the model's name in `config/models.yaml` (`qwen3-32b`; the last part of its id in lower case).
- `<tag>` is `full` for all papers, or `smoke<N>` for a test on N papers (`--limit N`: N papers
  evenly spaced from the lowest to the highest citation bin). Choose another with `--tag`.
- Same date + model + tag = same folder, so running the same command again continues the run (to
  continue a run from an earlier day: `--run-dir data/runs/filter/<folder>`). Different settings
  never share a folder: the script refuses and asks for a new `--tag`.

| File | What it is | One row / line is |
|---|---|---|
| `run.json` | The run card: model, settings, providers, token usage and cost, input and prompt files with their sha256, code version (git), torch / transformers versions and GPU, the experiment file if one was used. | |
| `README.md` | Written by the code: the result in 3 sentences, every file and column, sample prompts. | |
| `mc_results.jsonl` | Every multiple-choice answer. | one question asked once (paper x mode x shuffle) |
| `open_results.jsonl` | Every open-question answer with its score. | one paper |
| `paper_groups.csv` | Everything about each paper in one row, with its group. | one paper |
| `bin_table.csv` | Summary per citation bin (last row `all`). | one citation bin |
| `raw.tar.gz` | OpenRouter runs: the raw, unchanged responses (checked after packing). | one request |
| `run.log` | If kept: what the script printed while running. | |

A comparison of runs (`compare_models.py --name NAME`) is a run of this stage too:
`data/runs/filter/<date>_compare-<NAME>/` with `comparison.csv` (one row per run), `run.json` and
`README.md`.

## Metrics

Shared metrics, defined in [`authorship/metrics/README.md`](../../authorship/metrics/README.md):
`m`, `h`, `u`, `hr2`, `hr4`, `hr5`, `perfect`, `n_names`, `matched`, `hallucinated`, `unretrieved`.
This stage's own columns:

| Column | File | Meaning |
|---|---|---|
| `paper_id`, `title`, `year`, `field`, `citations`, `citation_bin`, `n_authors` | paper_groups.csv (`paper_id`, `citation_bin` also in the jsonl files) | The paper (from `data/prepared/papers_9108.csv`). |
| `mode` | mc_results.jsonl | Which MC construction: `random_field`, `same_field_swap`, `no_title` or `collaborator_swap`. |
| `shuffle` | mc_results.jsonl | 0 = options in the stored order; 1 = shuffled so the correct letter moves. |
| `order` | mc_results.jsonl | The original option indexes in the order shown. `[2,0,3,1]` means stored option 2 was shown as A. |
| `correct_label` | mc_results.jsonl | The correct letter after the shuffle. |
| `probs` | mc_results.jsonl | Probability of each letter A-D. Local: from the next-token distribution. OpenRouter: from first-token logprobs, or `null` when the provider gives none. |
| `chosen` | mc_results.jsonl | The letter the model picked (`null` if no letter was found; counted as wrong). |
| `correct` | mc_results.jsonl | 1 if `chosen` equals `correct_label`, else 0. |
| `prob_correct` | mc_results.jsonl | `probs[correct_label]`, or `null`. |
| `answer_text` | mc_results.jsonl | OpenRouter: the raw text answer. Local: `null`. |
| `provider` | both jsonl files | OpenRouter: the company that served this request (it can differ between requests). Local: `null`. |
| `cache_key` | both jsonl files | OpenRouter: name of the raw response file (`raw/<cache_key>.json` in `raw.tar.gz`). Local: `null`. |
| `generated_text` | open_results.jsonl, paper_groups.csv | The model's raw answer to the open question. |
| `mc_v1_acc`, `mc_v1_all_correct` | paper_groups.csv, bin_table.csv (`mc_v1_acc`) | `random_field`: share of its questions answered right, and 1 if right in EVERY shuffle. |
| `mc_v2_acc`, `mc_v2_all_correct` | paper_groups.csv | The same for `same_field_swap`. Empty if not run. |
| `mc_no_title_acc`, `mc_no_title_all_correct` | paper_groups.csv | The same for the `no_title` control. Empty if not run. |
| `mc_collab_acc`, `mc_collab_all_correct` | paper_groups.csv | The same for `collaborator_swap`. Empty if the paper has no such question. |
| `knows` | paper_groups.csv | True if `random_field` was right in every shuffle. |
| `cant_say` | paper_groups.csv | True if `hr2` > 0.5 (`evaluation.recall_failure_threshold`). |
| `group` | paper_groups.csv | Plain rule: `knows_but_cant_say`, `knows_and_says` or `does_not_know` (from `knows` and `cant_say`). |
| `knows_strict` | paper_groups.csv | True if `knows` AND the `no_title` control was NOT right in every shuffle. Empty if the control was not run. |
| `knows_hard` | paper_groups.csv | True if `collaborator_swap` was right in every shuffle. Empty if not run for this paper. |
| `group_strict` | paper_groups.csv | Strict rule: like `group` but built from `knows_strict`; `not_measured` without the control. |
| `bin` | bin_table.csv | Citation bin; the last row `all` is every paper. |
| `n` | bin_table.csv | Number of papers. |
| `mc_v1_both_right_%` | bin_table.csv, comparison.csv | `random_field`: % of papers right in both shuffles. |
| `mc_v2_both_right_%`, `mc_no_title_both_right_%`, `mc_collab_both_right_%` | bin_table.csv, comparison.csv | The same for the other modes (empty if not run). |
| `n_collab` | bin_table.csv | Papers that have a `collaborator_swap` question. |
| `open_perfect_%` | bin_table.csv, comparison.csv | % of papers whose open answer is exactly the true list. |
| `mean_hr2` | bin_table.csv, comparison.csv | Mean HR2 of the open answers. |
| `n_knows_but_cant_say` | bin_table.csv, comparison.csv | Papers in that group by the plain rule. |
| `n_kbcs_strict` | bin_table.csv, comparison.csv | The same by the strict rule. |
| `n_knows_hard` | bin_table.csv, comparison.csv | Papers that pass `collaborator_swap` in both shuffles. |
| `run` | comparison.csv | The run folder compared. |
| `n_papers` | comparison.csv | Papers in that run. |
| `n_knows_and_says`, `n_does_not_know` | comparison.csv | Papers in those groups (plain rule). |

## How to run

**Local model (GPU; the results later stages reuse must come from here, see experiments.md).**
On the cluster through `scripts/cluster/submit.sh` (docs/cluster.md), or on any GPU machine:

```bash
python scripts/filter/run_local.py --exp config/experiments/filter_cluster_full.yaml --model qwen3-0.6b --limit 5   # smoke test, own folder ..._smoke5
python scripts/filter/run_local.py --exp config/experiments/filter_cluster_full.yaml                                # all 9,108 papers (81,972 model calls)
python scripts/filter/run_local.py --model qwen3-8b --mc-modes random_field no_title                                # without an experiment file
```

Models are named by their key in `config/models.yaml`; flags override the experiment file.

The run writes one line per answer and can be resumed: run the same command again and it skips
what is done. It summarises the run at the end (`scripts/filter/summarize.py` does that alone for a
run still in progress). A finished run (`run.json` says complete) is never rewritten, not even by
`summarize.py`; `summarize.py --run-dir <folder> --rebuild-check` rebuilds its summaries and README
in a temporary folder and prints whether they are byte-identical to the run's files.

**OpenRouter (laptop, no GPU; paid -- only when the user asked).** Put `OPENROUTER_API_KEY=...` in
`.env` (copy `.env.example`; the key is never printed or written to a result or cache file), then:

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

**Compare runs** (any time, CPU): `.venv/bin/python scripts/filter/compare_models.py [--name NAME]`.
