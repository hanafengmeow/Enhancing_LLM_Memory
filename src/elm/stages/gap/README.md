# gap (Step 1.5) -- how far is each paper from being said?

## What it does

For every paper of the chosen split groups (default build, tune, test, already_right) it computes the
log-probability of two continuations of the open-question prompt (same chat template and prompt as
the filter stage, thinking off), by teacher forcing:

- the **true author list**, written as the prompt asks (`Name; Name; Name`), as the model's answer;
- the model's **own answer** from the filter run (`generated_text`), for comparison.

The score of a continuation is the sum (and the mean) of `log p(token_i | prompt, tokens_<i)`
over its tokens only; the prompt and continuation are tokenised as one string, and no end-of-turn
token is appended. `margin = logp_true_total - logp_own_total` says how far the true list is from
what the model actually said: greedy decoding picks likely tokens, so the margin is usually <= 0,
and close to 0 means the true list was almost said. The vectors stage uses `exp(margin)` as the
weight of each paper in the `wmean` vectors.

## Reads

| Input | What |
|---|---|
| `data/splits/<name>/split.csv` | Which papers (`--split-tag`, default `v1`), through `stages/split/results.py`. |
| the filter run's `open_results.jsonl` | The model's own answers (`--answers-run`, default the split's source run), through `stages/filter/results.py`. |
| `data/prepared/papers_9108.csv` | Titles, years and true authors. |

Before the model is loaded, the split and the filter run are checked: they exist, are complete
and were made with the same model (a smoke test with `--limit` only warns about another model).

## Writes

`data/runs/gap/<date>_<model>_<tag>/` (tag `full`, or `smoke<N>` with `--limit N`):

| File | One line / row is |
|---|---|
| `logprobs.jsonl` | one paper |
| `bin_table.csv` | one citation bin: means of the columns of `logprobs.jsonl`, plus `n` and `frac_true_more_likely`; last row `all` |
| `run.json`, `README.md` | the run card and the generated description (every column explained) |

## Metrics

| Column | File | Meaning |
|---|---|---|
| `paper_id`, `citation_bin` | logprobs.jsonl | The paper. |
| `bin` | bin_table.csv | Citation bin; last row `all`. |
| `n` | bin_table.csv | Papers in the bin. |
| `logp_true_total` | both | Sum of log p(token) over the tokens of the TRUE author list as the answer to the open question. Higher (closer to 0) = more likely. |
| `logp_true_mean` | both | The same divided by the number of tokens. |
| `n_tokens_true` | logprobs.jsonl | Number of tokens of the true list. |
| `logp_own_total`, `logp_own_mean`, `n_tokens_own` | logprobs.jsonl (totals and means also in bin_table.csv) | The same for the model's own filter-stage answer. Empty if no answer was stored. |
| `margin` | both | `logp_true_total - logp_own_total` (the gap). |
| `frac_true_more_likely` | bin_table.csv | Share of papers with margin > 0. |

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster.md). Smoke test on any machine with the small model first:

```bash
python scripts/gap/run.py --model qwen3-0.6b --limit 5 --tag smoke
python scripts/gap/run.py --model qwen3-32b
```

Resumable: the same command continues the run (on a later day add `--run-dir <folder>`).
