# gap (Step 1.5) -- how likely are the true authors, unsteered?

## What it does

Two paths. **The candidates path** (plan v3 step 1.5, `candidates.py`; chosen by `--filter-run` or
`filter_run` in the experiment file) is the one the label stage reads. **The old path** (true list
vs the model's own answer on a split) stays for the `wmean` weights of the old vectors code; it is
not part of plan v3.

### The candidates path (plan v3)

For every paper of `data/prepared/candidates.jsonl` (no split is needed), each candidate author list
is written as the answer to the open question (same chat template and prompt as the filter stage,
thinking off) and scored by teacher forcing: `log p(token_i | prompt, tokens_<i)` for every token of
the candidate, no end-of-turn token appended. The prompt up to the assistant turn is run once and its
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

### The old path

For every paper of the chosen split groups (default build, tune, test, already_right): the
log-probability of the **true author list** (`Name; Name; Name`, full names as stored) and of the
model's **own answer** from the filter run (`generated_text`), by teacher forcing (full passes, no
cache). `margin = logp_true_total - logp_own_total` says how far the true list is from what the model
actually said (greedy decoding picks likely tokens, so the margin is usually <= 0); the vectors stage
uses `exp(margin)` as the weight of each paper in the `wmean` vectors.

## Reads

| Input | What |
|---|---|
| `data/prepared/candidates.jsonl` | Candidates path: the 20 lists and the `author_first` lists of every paper, through `stages/prepare/results.load_candidates`. Must exist (`scripts/prepare/build_team_items.py`). |
| the filter run's `open_results.jsonl` | Candidates path: the model's own first names (`own_first_name` of a measure run, `--filter-run filter/<run id>`), through `stages/filter/results.load_own_first_names`. Old path: the model's own answers (`--answers-run`, default the split's source run), through `load_open_answers`. |
| `data/splits/<name>/split.csv` | Old path only: which papers (`--split-tag`, default `v1`), through `stages/split/results.py`. |
| `data/prepared/papers_9108.csv` | Titles, years, citation bins (and, old path, the true authors). |

Before the model is loaded, the upstream run (the filter run; old path: the split and its source run)
is checked: it exists, is complete and was made with the same model (a smoke test with `--limit` only
warns about another model).

## Writes

`data/runs/gap/<date>_<model>_<tag>/` (tag `full`, or `smoke<N>` with `--limit N`; the candidates run of
plan v3 is tagged `v3-candidates` by its experiment file):

| File | One line / row is |
|---|---|
| `candidate_logp.jsonl` | candidates path: one candidate of one paper (appended paper by paper; a run killed mid-write leaves a torn last line, which the next run drops and redoes) |
| `logprobs.jsonl` | old path: one paper |
| `bin_table.csv` | one citation bin (last row `all`): the candidates path's descriptive means, or the old path's means of `logprobs.jsonl` plus `frac_true_more_likely` |
| `run.json`, `README.md` | the run card (`settings.mode: candidates` for the candidates path, with `limit`, `filter_run` (the reference of the filter run whose own first names were scored; the label stage checks it), `model_revision` and `chat_template_sha256` (`llm/loading.model_identity`); the counts expected and written: `status: complete` only when the papers and rows written equal the expected ones exactly) and the generated description (every column explained) |

## Metrics

Shared metric: `n_names` ([`authorship/metrics/README.md`](../../authorship/metrics/README.md)); here
it counts the scored list positions of a candidate (at most 8, `names.scored_names`). This stage's own columns:

| Column | File | Meaning |
|---|---|---|
| `paper_id` | both jsonl files | The paper. |
| `kind` | candidate_logp.jsonl | `list` (a candidate author list) or `author_first` (one true author alone as the first name); table above. |
| `candidate_index` | candidate_logp.jsonl | `list`: 0 = the true list, 1-19 = the real teams, -1 = the model's own first name; `author_first`: the author's position in the true list (0 = first). |
| `text` | candidate_logp.jsonl | The candidate as written after the prompt (table above). |
| `truncated` | candidate_logp.jsonl | 1 if the list had more than 8 names, so it was written with "et al." and only its first 8 names got a span (`n_names` = 8); else 0. |
| `token_ids` | candidate_logp.jsonl | The candidate's tokens (after the prompt's; the prompt's own tokens are unchanged unless `fallback_join`). |
| `per_token_logp` | candidate_logp.jsonl | log p of each token given the prompt and the tokens before it (one number per token). |
| `token_offsets` | candidate_logp.jsonl | `[start, end)` into `token_ids` for each list position: the ";" after a name belongs to it, the space before a name to that name; a final ";" alone (a single name) belongs to the name before it. Decoding `token_ids[start:end]` gives the name back. |
| `per_name_logp` | candidate_logp.jsonl | `per_token_logp` summed over each span of `token_offsets` (one number per list position). |
| `fallback_join` | candidate_logp.jsonl | 1 if the candidate had to be tokenised apart from the prompt (joining them changed the prompt's tokens), else 0. |
| `citation_bin` | logprobs.jsonl (old) | The paper's bin. |
| `bin` | bin_table.csv | Citation bin; last row `all`. |
| `n` | bin_table.csv | Papers in the bin. |
| `n_lists` | bin_table.csv (candidates) | Mean number of `list` candidates per paper (20 when every real team was found; the own first name is not counted). |
| `true_pos1_logp`, `false_pos1_logp` | bin_table.csv (candidates) | Mean over papers of log p of the first name of the true list, and of the mean over the real teams of their first name's log p. Their difference is the label stage's `margin_pos1`. |
| `true_all_logp`, `false_all_logp` | bin_table.csv (candidates) | The same averaged over every list position (per list, then over the real teams). |
| `true_best_%` | bin_table.csv (candidates) | % of papers whose true list has the highest total log p of all its `list` candidates (0-19). |
| `own_pos1_logp` | bin_table.csv (candidates) | Mean log p of the model's own first name (papers that wrote one). |
| `n_fallback` | bin_table.csv (candidates) | Candidates tokenised apart from the prompt (`fallback_join` = 1). |
| `logp_true_total` | logprobs.jsonl, bin_table.csv (old) | Sum of log p(token) over the tokens of the TRUE author list as the answer to the open question. Higher (closer to 0) = more likely. |
| `logp_true_mean` | logprobs.jsonl, bin_table.csv (old) | The same divided by the number of tokens. |
| `n_tokens_true` | logprobs.jsonl (old) | Number of tokens of the true list. |
| `logp_own_total`, `logp_own_mean`, `n_tokens_own` | logprobs.jsonl (totals and means also in bin_table.csv) (old) | The same for the model's own filter-stage answer. Empty if no answer was stored. |
| `margin` | logprobs.jsonl, bin_table.csv (old) | `logp_true_total - logp_own_total` (the gap). |
| `frac_true_more_likely` | bin_table.csv (old) | Share of papers with margin > 0. |

Worked example (candidates path). True authors S. Wu and J. Park; the model's own first name "T. Lee".
The true list "S. Wu; J. Park" has tokens `S`, `.`, ` Wu`, `;`, ` J`, `.`, ` Park`, so `token_offsets`
= [[0, 4], [4, 7]] and `per_name_logp` = [log p of "S. Wu;", log p of " J. Park"]. The `author_first`
row 0 is "S. Wu;" (offsets [[0, 4]], the same first number), row 1 is "J. Park;"; the own row (-1) is
"T. Lee;". A real-team candidate "A. One; B. Two" gives the two numbers the label stage subtracts.

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster.md). Smoke test with the small model first:

```bash
python scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml --limit 5 --tag smoke-gap   # candidates path, smoke test (Qwen3-32B)
python scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml                                # all papers with candidates
python scripts/gap/run.py --limit 5 --tag smoke                                                          # old path (split v1)
```

`filter_run` in the experiment file (or `--filter-run filter/<run id>`) names the measure run whose
open answers give the own first names; fill it in before the run. `--batch-size` (`grid.batch_size`)
is the number of candidates per forward pass. Resumable: the same command continues the run (on a
later day add `--run-dir <folder>`); a paper with any row missing is scored again and only its
missing rows are written. A later segment must have the same settings (model, weights revision, chat
template, batch size, `--limit`, `--filter-run`, prompt): another value is refused (use a new `--tag`),
and the run's recorded `upstream_runs` are never replaced.
