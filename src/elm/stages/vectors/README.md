# vectors (Step 2) -- steering vectors from the build papers

## What it does

1. For every **contrast method** chosen (`config/base.yaml -> vectors.variants`), one difference
   vector ("diff") per build paper: the hidden state when the model is in a "knows / recalls"
   state minus the state in a "does not know / makes up" state, at every layer (the output of
   every decoder layer).
2. Four **aggregations** of the diffs per method: `mean`, `wmean` (weight `exp(margin)` from a gap
   run: a true list the model almost said counts more; equal weights without a gap run), `median`
   (element-wise, robust to odd papers), `pca` (first principal component of the centred diffs
   per layer, sign aligned with the mean, scaled to the mean's norm).
3. **Controls**: random vectors with the same norm per layer as the first mean vector (seeds
   42 + k), and the old team's construction (`old_style`): mean state at the last prompt token (P1)
   of the open question for the already_right papers minus the unknown papers -- not a contrast
   pair, it mixes "knowing" with everything else that differs between the two groups.

One file per method in `methods/` (registry in `methods/__init__.py`). **CAA** (contrastive activation
addition) is the 2-option MC contrast: `one_swap` and `all_swap`. They are the default (`base.yaml ->
vectors.variants`). `open_names` ("contrast B") is **not CAA**: it is built only when named, and only
in a run of its own (`--variants open_names --tag open_names`); mixing it with CAA in one run stops
the script, and the steer stage leaves its vectors out unless they are named with `--vectors`.

| Method | File | Texts | Token position | Diff |
|---|---|---|---|---|
| `one_swap` (CAA) | mc_contrast.py (`distractor: same_field_swap`) | 2-option MC question (true list vs the true list with ONE name replaced), chat template, answer letter written: (true,false)+A, (true,false)+B, (false,true)+B, (false,true)+A | the LAST token (the answer letter) | (h1 - h2) + (h3 - h4): right answer minus wrong answer, both option orders |
| `all_swap` (CAA) | mc_contrast.py (`distractor: random_field`) | the same with a list where EVERY name is replaced | the LAST token | same |
| `open_names` ("contrast B", not CAA, off by default) | open_names.py | the model's own filter-stage open answer replayed (teacher forcing) | the FIRST token of each name in the answer | mean over matched names minus mean over hallucinated names (names labelled with the shared scorer); papers need >= 1 of each |
| `random` (control) | random_control.py | -- | -- | Gaussian, same norm per layer as the first mean vector |
| `old_style` (control) | old_style.py | the open-question prompt | the last prompt token (P1) | mean(already_right) - mean(unknown) |

The false list of `one_swap` / `all_swap` is the first wrong option of the prepared MC item.

## Reads

| Input | What |
|---|---|
| `data/splits/<name>/split.csv` | The build papers (and already_right / unknown for `old_style`), through `stages/split/results.py`. |
| the filter run's `open_results.jsonl` | The model's own answers for `open_names` (`--answers-run`, default the split's source run), through `stages/filter/results.py`. |
| `data/prepared/mc_same_field_swap.jsonl`, `mc_random_field.jsonl` | The false lists of `one_swap` and `all_swap`, through `stages/prepare/results.py`. |
| a gap run (optional, `--gap-run gap/<run id>`) | The margins that weight `wmean`, through `stages/gap/results.py`. |

Every upstream run is checked before the model is loaded (exists, complete, same model; a smoke
test only warns about another model).

## Writes

`data/runs/vectors/caa/<date>_<model>_<tag>/` (the CAA methods of one run and the controls built
against them; a run of `open_names` alone goes to `data/runs/vectors/open_names/`, never to `caa/`; tag `full`, or `smoke<N>` with `--limit N`):

| File | Content |
|------|---------|
| `diffs_<variant>.pt` | `paper_ids`, `diffs` = float16 tensor `[n_build_papers, n_layers, d_model]`, `skipped`, `position`. Git-ignored (large). |
| `vectors_<variant>_<agg>.pt` | `vector` = float32 tensor `[n_layers, d_model]`, plus `variant`, `aggregation`, `n_papers`, `position`, `weights`. |
| `vectors_random<k>.pt` | Random control, seed `42 + k`. |
| `vectors_old_style.pt` | The old team's construction (`n_pos`, `n_neg`). |
| `norms.csv` | One row per layer, one column per vector: its L2 norm. |
| `run.json`, `README.md` | Run card (settings, upstream runs, counts) and description. |

## Metrics

| Column | File | Meaning |
|---|---|---|
| `layer` | norms.csv | Decoder layer (0 = the first). |
| `<variant>_<aggregation>`, `random<k>`, `old_style` | norms.csv | One column per vector: its L2 norm at that layer. |

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster.md). Smoke test with the small model first:

```bash
python scripts/vectors/build.py --model qwen3-0.6b --limit 5 --tag smoke --gap-run gap/<date>_qwen3-0.6b_smoke
python scripts/vectors/build.py --model qwen3-32b --gap-run gap/<date>_qwen3-32b_full
```

Resumable: the diffs are saved every 25 papers and the same command continues. Memory: the states
kept are small (no computation graph); 32B in bfloat16 needs about 65 GB on the GPU.
