# gap (Step 1.5) -- how likely are the true authors, unsteered?

## What it does

For every paper of `data/prepared/candidates.jsonl` (no split is needed; docs/experiment_design.md step 3.5, `candidates.py`),
each candidate author list is written as the answer to the open question (same chat template and prompt as
the filter stage, thinking off) and scored by teacher forcing: `log p(token_i | prompt, tokens_<i)` for every
token of the candidate, no end-of-turn token appended. The prompt up to the assistant turn is run once and its
key/value cache is shared by all the candidates of the paper (`llm/scoring.candidate_logprobs`). The
candidates of one paper:

| Rows | `kind` | `candidate_index` | Text |
|---|---|---|---|
| the true list | `list` | 0 | "initial. surname" names joined by "; ", at most 8 then "et al." (`authorship/names.format_list`); only the 8 names are scored (`names.scored_names`), "et al." is no name (`truncated` = 1) |
| up to 19 real teams of other papers (same field, size, bin window) | `list` | 1-19 | the same format and rule |
| the first name the model itself wrote (from the filter run's `own_first_name`) | `list` | -1 | the name (at most 6 words, `names.cap_words`), followed by ";" when the true list has more than one name |
| each true author alone as the first name | `author_first` | its position in the true list (0 = first) | the same rule |

A single name is written as the first name of a list of the true list's length (with the ";" that
follows a first name), so the true first author alone scores exactly what position 1 of the true
list scores, and the label stage's `margin_any_first` and `own_margin` compare like with like. The own
first name is capped at 6 words (the first thing the model wrote before a ";" can be a sentence), so
`own_margin` compares names, not lengths. The per-name log p is the sum over the name's tokens: the
";" after a name belongs to that name, the space before a name to that name ("S. Wu;" + " J. Park");
the first 8 names of a list get a span and a long list's "et al." gets none (its tokens stay in
`token_ids` and `per_token_logp`), the one rule shared with the label margins and the steer score. A
candidate whose join to the prompt changes the prompt's own tokens is tokenised apart
(`fallback_join` = 1; counted in the summary). The margins of plan_v3.md section 5 (`margin_pos1`,
`margin_all`, `margin_any_first`, `own_margin`) are computed by the label stage from these rows, so a
changed margin rule never needs a new GPU run; this stage's summary only reports descriptive means.

Every check that needs no model runs before the model is loaded (`pipeline.run_gap`): the keys of the
experiment file (`check_experiment`: `description`, `stage`, `model`, `tag`, `filter_run`, `papers.limit`,
`grid.batch_size`; any other key, a misspelt one or one of the old path such as `split`, is refused), the
filter run, the prepared files, and the run folder (its settings without the model identity, its code commit
and its upstream runs). A folder that already holds the complete run with the same settings is left as it is
(a later task of a cluster chain: nothing to do); with other settings it is refused.

The old path of this stage (the true list against the model's own answer on split v1, `logprobs.jsonl`, the
`wmean` weights of the old vectors code) was deleted on 2026-10-14 (audit STR-S2; the history keeps it):
nothing read its output, and run without `--filter-run` it would have run Qwen3-32B on split v1.

## Reads

| Input | What |
|---|---|
| `data/prepared/candidates.jsonl` | The 20 lists and the `author_first` lists of every paper, through `stages/prepare/results.load_candidates`. Must exist (`scripts/prepare/build_team_items.py`). Its sha256 is a setting (`candidates_sha256`). |
| the filter run's `open_results.jsonl` | The model's own first names (`own_first_name` of a measure run, `--filter-run filter/<run id>`), through `stages/filter/results.load_own_first_names`. |
| `data/prepared/papers_9108.csv` | Titles, years and citation bins, through `authorship/papers.load_candidate_papers`. Its sha256 is a setting (`papers_sha256`). |

Before the model is loaded, the filter run is checked: it exists, is complete and was made with the same
model (a smoke test with `--limit` only warns about another model).

## Writes

`data/runs/gap/<date>_<model>_<tag>/` (tag `full`, or `smoke<N>` with `--limit N`; the design's run is
tagged `v3-candidates` by its experiment file: gap/2026-10-18_qwen3-32b_v3-candidates, docs/runs/full_design.md 1):

| File | One line / row is |
|---|---|
| `candidate_logp.jsonl` | one candidate of one paper (appended paper by paper; a run killed mid-write leaves a torn last line, which the next run drops and redoes). Over 100 MB in a full run: listed in not_in_git.txt, its copy in the Hugging Face backup (docs/offsite_data.md) |
| `bin_table.csv` | one citation bin (last row `all`): descriptive means of the candidate log p |
| `run.json`, `README.md` | the run card and the generated description (every column explained). `settings`: `mode: candidates`, `limit`, `shard` (`{k, n}` in a shard run, else null), `filter_run` (the reference of the filter run whose own first names were scored; the label stage checks it), `candidates_sha256` and `papers_sha256` (the two prepared files; a run continued after either was rebuilt is refused, and the label stage checks them against the filter run's items), `batch_size`, `format`, `list_cap`, `prompt_sha256`, `model_revision` and `chat_template_sha256` (`llm/loading.model_identity`); the counts expected and written: `status: complete` only when the papers and rows written equal the expected ones exactly; `shard: {k, n}` in a shard run and `shards: [...]` (the shard runs it was merged from) in a merged run |

**Shards** (`common/shards.py`): `--shard K/N` (N >= 2) scores papers K, K+N, K+2N, ... of the list after
`--limit` (every shard spans every citation bin) into its own folder `<date>_<model>_<tag>.shard<K>of<N>/`; a
shard run is complete when its rows are done, but the label stage refuses it as an upstream ("merge the shards
first"). `--merge-shards N` (the same command, no model loaded; `merge.py`) refuses unless all N shards exist,
are complete and agree on every setting but the shard (the model identity, the filter run and the input hashes
among them), on the upstream runs, the experiment file and the code commit, and together hold every paper with
candidate lists exactly once; then it writes `<date>_<model>_<tag>/` with `candidate_logp.jsonl` in paper
order (the lines verbatim: a gap row names no batch, so the file equals an unsharded run's byte for byte),
`expected` summed, `run.json` with `shards: [...]`, and the summary rebuilt by `report.py`. The shard folders
stay (raw data).

## Metrics

Shared metric: `n_names` ([`authorship/metrics/README.md`](../../authorship/metrics/README.md)); here
it counts the scored list positions of a candidate (at most 8, `names.scored_names`). This stage's own columns:

| Column | File | Meaning |
|---|---|---|
| `paper_id` | candidate_logp.jsonl | The paper. |
| `kind` | candidate_logp.jsonl | `list` (a candidate author list) or `author_first` (one true author alone as the first name); table above. |
| `candidate_index` | candidate_logp.jsonl | `list`: 0 = the true list, 1-19 = the real teams, -1 = the model's own first name; `author_first`: the author's position in the true list (0 = first). |
| `text` | candidate_logp.jsonl | The candidate as written after the prompt (table above). |
| `truncated` | candidate_logp.jsonl | 1 if the list had more than 8 names, so it was written with "et al." and only its first 8 names got a span (`n_names` = 8); else 0. |
| `token_ids` | candidate_logp.jsonl | The candidate's tokens (after the prompt's; the prompt's own tokens are unchanged unless `fallback_join`). |
| `per_token_logp` | candidate_logp.jsonl | log p of each token given the prompt and the tokens before it (one number per token). |
| `token_offsets` | candidate_logp.jsonl | `[start, end)` into `token_ids` for each list position: the ";" after a name belongs to it, the space before a name to that name; a final ";" alone (a single name) belongs to the name before it. Decoding `token_ids[start:end]` gives the name back. |
| `per_name_logp` | candidate_logp.jsonl | `per_token_logp` summed over each span of `token_offsets` (one number per list position). |
| `fallback_join` | candidate_logp.jsonl | 1 if the candidate had to be tokenised apart from the prompt (joining them changed the prompt's tokens), else 0. |
| `bin` | bin_table.csv | Citation bin; last row `all`. |
| `n` | bin_table.csv | Papers in the bin. |
| `n_lists` | bin_table.csv | Mean number of `list` candidates per paper (20 when every real team was found; the own first name is not counted). |
| `true_pos1_logp`, `false_pos1_logp` | bin_table.csv | Mean over papers of log p of the first name of the true list, and of the mean over the real teams of their first name's log p. Their difference is the label stage's `margin_pos1`. |
| `true_all_logp`, `false_all_logp` | bin_table.csv | The same averaged over every list position (per list, then over the real teams). |
| `true_best_%` | bin_table.csv | % of papers whose true list has the highest total log p of all its `list` candidates (0-19). |
| `own_pos1_logp` | bin_table.csv | Mean log p of the model's own first name (papers that wrote one). |
| `n_fallback` | bin_table.csv | Candidates tokenised apart from the prompt (`fallback_join` = 1). |

Worked example. True authors S. Wu and J. Park; the model's own first name "T. Lee".
The true list "S. Wu; J. Park" has tokens `S`, `.`, ` Wu`, `;`, ` J`, `.`, ` Park`, so `token_offsets`
= [[0, 4], [4, 7]] and `per_name_logp` = [log p of "S. Wu;", log p of " J. Park"]. The `author_first`
row 0 is "S. Wu;" (offsets [[0, 4]], the same first number), row 1 is "J. Park;"; the own row (-1) is
"T. Lee;". A real-team candidate "A. One; B. Two" gives the two numbers the label stage subtracts.

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster_explorer.md). Smoke test first on Qwen3-32B with `--limit 5`
and its own tag (experiments.md; the 0.6B model is no longer kept on the cluster):

```bash
python scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml --limit 5 --tag smoke-gap   # smoke test (Qwen3-32B)
python scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml                              # all papers with candidates, one job
python scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml --shard 1/3                  # shard 1 of 3, one of 3 jobs at once
python scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml --merge-shards 3             # then: merge the 3 shard folders (CPU)
```

On the cluster the sharded run is one command, `scripts/cluster/submit.sh --shards 3 ...` (docs/cluster_explorer.md d).

`filter_run` in the experiment file (or `--filter-run filter/<run id>`) names the measure run whose
open answers give the own first names; fill it in before the run. `--batch-size` (`grid.batch_size`)
is the number of candidates per forward pass. Resumable: the same command continues the run (on a
later day add `--run-dir <folder>`); a paper with any row missing is scored again and only its
missing rows are written. A later segment must have the same settings (model, weights revision, chat
template, batch size, `--limit`, `--filter-run`, prompt, the candidates and papers files): another value is
refused (use a new `--tag`), and the run's recorded `upstream_runs` are never replaced. The stage reads no
split: `--split-tag` is refused.
