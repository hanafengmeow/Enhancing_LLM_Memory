# steer (Step 3) -- steering the open answer and measuring the effect

## What it does

Adds `alpha * v[L]` to the output of decoder layer `L` while the model answers the open question
(greedy decoding, the filter stage's prompt), for every vector of a vectors run, every layer in
`--layers` and every strength in `--alphas`, plus the alpha-0 baseline (always run once). Each
answer is scored with the shared scorer, and the log-probability of the TRUE author list under the
same steering is computed (the gap method, teacher forcing with the same hook). Positions: `all`
(default; every position, prompt and answer) or `generated_only` (the prompt is left untouched).

By default the vectors are the CAA vectors (`one_swap_*`, `all_swap_*`) and the controls of the vectors
run; `open_names_*` ("contrast B", not CAA) is used only when named with `--vectors`.

**Layer screen (`--score-only`)**: for every (vector, layer, alpha) only the log-probability of the TRUE
list under steering is computed (teacher forcing, one forward pass per paper, nothing generated), so all
64 layers can be screened quickly; the answers are then generated only for the best layers.

Procedure: screen the layers on the **tune** split (`--layers all --score-only`), sweep the best layers
with generated answers on **tune**, pick (vector, layer, alpha), then run that setting on the
**test** split (`--split test --layers L --alphas a`) and on the **already_right** split (steering must
not break papers the model already answers). Controls: the `random<k>` vectors and `old_style`.
The vectors run and the split are checked before the model is loaded (exists, complete, same
model; a smoke test only warns about another model).

## Reads

| Input | What |
|---|---|
| a vectors run (`--vectors-run vectors/caa/<run id>`) | Every `vectors_*.pt` (or the ones named with `--vectors`), through `stages/vectors/results.py`. |
| `data/splits/<name>/split.csv` | The papers of the chosen split group, through `stages/split/results.py`. |
| `data/prepared/papers_9108.csv` | Titles, years and true authors. |

## Writes

`data/runs/steer/<date>_<model>_<tag>/` (tag: the split group, e.g. `tune`, `test`, `already_right`):

| File | One line / row is |
|------|-------------------|
| `steer_results.jsonl` | one paper answered under one setting (vector, layer, alpha) |
| `comparison.csv` | one setting over all papers, with the change against the baseline; sorted by `d_hr2` (most improved first) |
| `comparison_by_bin.csv` | the same per setting x citation bin (without the changes) |
| `steer_scores.jsonl` | (`--score-only`) one paper scored under one setting: log p(true list) only |
| `layer_scores.csv` | (`--score-only`) one setting over all papers: mean change of log p(true list) against the same papers' baseline; sorted by `d_logp_true` (largest gain first) |
| `run.json`, `README.md` | run card (the vectors run is in `upstream_runs`) and generated description |

## Metrics

Shared metrics, defined in [`authorship/metrics/README.md`](../../authorship/metrics/README.md):
`m`, `h`, `u`, `hr2`, `hr4`, `hr5`, `perfect`, `n_names`. This stage's own columns:

| Column | File | Meaning |
|---|---|---|
| `vector` | all | `none` for the baseline, `<variant>_<aggregation>` for a steering vector, `random<k>` for a random control, `old_style` for the old team's construction. |
| `layer` | all | Decoder layer whose output the vector was added to (-1 for the baseline). |
| `alpha` | all | Strength: the vector was multiplied by alpha (0 for the baseline). |
| `paper_id`, `split` | steer_results.jsonl, steer_scores.jsonl | The paper and its split group (tune / test / already_right). |
| `citation_bin` | steer_results.jsonl, steer_scores.jsonl, comparison_by_bin.csv | Citation bin of the paper. |
| `generated_text` | steer_results.jsonl | The model's answer under this setting. |
| `logp_true_total`, `logp_true_mean` | steer_results.jsonl, steer_scores.jsonl | Log-probability of the TRUE list as the answer under the same steering (total, per token). |
| `n` | comparison files, layer_scores.csv | Papers. |
| `open_perfect_%` | comparison files | % of papers with the exact list. |
| `mean_hr2`, `mean_hr4`, `mean_hr5`, `mean_m`, `mean_h`, `mean_n_names` | comparison files | Means of the score columns. |
| `mean_logp_true` | comparison files, layer_scores.csv | Mean `logp_true_total`. |
| `d_perfect_%`, `d_hr2`, `d_logp_true` | comparison.csv, layer_scores.csv (`d_logp_true`) | Change against the baseline (negative `d_hr2` = fewer errors). |
| `share_improved` | layer_scores.csv | Share of papers whose log p(true list) is higher than without steering (paired per paper). |

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster.md). Smoke test with the small model first:

```bash
python scripts/steer/run.py --model qwen3-0.6b --limit 3 --tag smoke --vectors-run vectors/caa/<date>_qwen3-0.6b_smoke --layers 0 8 --alphas 2
python scripts/steer/run.py --model qwen3-32b --vectors-run vectors/caa/<date>_qwen3-32b_full --layers all --score-only --vectors one_swap_mean random0   # layer screen
python scripts/steer/run.py --model qwen3-32b --vectors-run vectors/caa/<date>_qwen3-32b_full --layers <best layers>     # tune sweep with answers
python scripts/steer/run.py --model qwen3-32b --vectors-run vectors/caa/<date>_qwen3-32b_full --split test --vectors <best> --layers <L> --alphas <a>
python scripts/steer/run.py --model qwen3-32b --vectors-run vectors/caa/<date>_qwen3-32b_full --split already_right --vectors <best> --layers <L> --alphas <a>
```

The tune sweep tries every 4th layer x alphas 1, 2, 4, 8 x every vector (with the controls); read
`comparison.csv` of that run, choose `<best>`, `<L>` and `<a>`, then run the test and already_right lines.
Resumable: the same command continues the run.
