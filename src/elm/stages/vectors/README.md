# vectors (Step 2; plan v3 step 4) -- one method's steering vectors from the build papers

## What it does

One run builds the vectors of **one method** (plan v3, section 6.1) from the target papers of the
`build` part of a split made from a label run, keeps the contrast states of the tune papers, aggregates
the differences four ways, adds label-shuffled controls, measures the typical hidden-state norm and
runs the CPU checks of section 6.3. Every vector is stored at unit length per layer with its natural
norm recorded, so the steer stage's alpha means the same push for every vector and control.

| Method | File | Texts per paper | State read at | Difference |
|---|---|---|---|---|
| `c1` = CAA | methods/mc_contrast.py | 12: for each of the 3 team-kind false lists of its item, the 2-option question (`config/prompts/mc_2option.txt`, both options "initial. surname" via `names.format_list`) with the letter written: (true=A, "A"), (true=A, "B"), (true=B, "B"), (true=B, "A") | the letter (last token), every layer | per false list (t1 - t2) + (t3 - t4); the paper's difference = the mean over its false lists = `2 * (pos - neg)` |
| `c2` = open answer | methods/open_answer.py | 4: the open question + a list in the shared format + the end-of-turn token; the true list and the same 3 false teams | every `;` of the list and the end token, averaged | `pos - neg` = true text minus the mean of the 3 false texts |
| `open_names` (C3, parked) | methods/open_names.py | the model's own answer replayed | first token of each name | matched minus made-up names; never built by default |

Aggregations (`methods/aggregation.py`, plan v3 section 6.2; float32 accumulation over bf16 differences):
`mean`; `wmean` (weight `exp(margin_all / tau)` from the label run, tau the smallest of `vectors.wmean_taus`
keeping the effective number of papers at or above half; a paper without a margin gets the median);
`median` (per coordinate, the true median for even counts); `pca` (RepE: unit-normalised differences,
random sign flips, first principal component, sign aligned with the mean; its natural norm is the mean
absolute projection of the differences onto it). Shuffled controls: each paper's difference times a
random +1 / -1 (seed k = 1..`n_shuffled`), then the mean (kind `shuffled`).

Worked example (`c1`, one build paper with true list `S. Wu; J. Park` and false list `A. One; B. Two`):
text 1 asks "A: S. Wu; J. Park / B: A. One; B. Two" and writes "A" (right), text 2 the same question with
"B" (wrong), text 3 "A: A. One; B. Two / B: S. Wu; J. Park" with "B" (right), text 4 with "A" (wrong).
The states at the letter give `(h1 - h2) + (h3 - h4)`; the same for the other two false lists, averaged.
With 600 such papers the `mean` vector at layer 28 may have natural norm 3.2 while the typical hidden
state there has norm 40: the relative norm 0.08 is the "push the data suggests" (alpha = 1 x 0.08 in
the steer stage).

## Reads

| Input | What |
|---|---|
| `data/splits/<name>/split.csv` (`--split-tag`, default `v2`) | A split from a label run: the `build` targets (vectors), the `tune` targets and a sample of `tune` controls (states), through `stages/split/results.py`. |
| `data/runs/label/<run id>/paper_labels.csv` (`--label-run`, default the split's label run) | `margin_all` (the wmean weights) and `mc_team_outcome` (the strong subset of the checks), through `stages/label/results.py`. |
| `data/prepared/mc_team.jsonl` | The true list and the 3 team-kind false lists of every paper (options already in the shared format), through `stages/prepare/results.py`. A paper without an item is skipped and counted. |
| `data/prepared/papers_9108.csv` | Titles and years. |
| other vectors runs (`vectors_runs:` / `--compare-runs`, optional) | Their vectors, for the cosines between methods. |
| `config/base.yaml -> vectors`, `model.max_new_tokens`, `seed` | Aggregations, taus, counts, repeats; the answer length of the typical-norm generation. |

The split, the label run and the compared runs are checked first (exist, complete, same model; a smoke
test only warns about another model).

## Writes

`data/runs/vectors/caa/<date>_<model>_<tag>/` for `c1`, `data/runs/vectors/open_answer/...` for `c2`
(decision 2026-10-08; tag `full`, or `smoke<N>` with `--limit N`):

| File | Content |
|---|---|
| `diffs_<method>.pt` | `paper_ids`, `groups`, `skipped`, `n_fallback`, `position`, `diff` = bf16 `[n_build_papers, n_layers, d]`. Resumable (saved every 25 papers). Git-ignored. |
| `states_tune.pt` | The same for the tune papers with `pos` and `neg` (bf16) instead of `diff`, for the separation check. |
| `vectors_<aggregation>.pt` | kind `real`: `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, `method`, `kind`, `aggregation`, `seed` 0, `n_papers`; wmean also `tau`, `n_eff`, `n_missing`; pca `pca_seed`. |
| `vectors_shuffled<k>.pt` | kind `shuffled`, seed k, aggregation `mean`, plus the `signs` used. |
| `manifest.csv` | one row per vector file and layer (below). The steer stage selects vectors by `kind`, `method`, `aggregation`, `seed`. |
| `typical_norm.csv` | one row per layer (below). |
| `checks.csv` | one row per check and layer (below). |
| `run.json`, `README.md` | the run card (settings, label run, compared runs, counts) and the generated description. |

## Metrics

| Column | File | Meaning |
|---|---|---|
| `file` | manifest.csv | The vector file (`vectors_mean.pt`, `vectors_shuffled3.pt`, ...). |
| `method` | manifest.csv, checks.csv | `c1` or `c2`. |
| `aggregation` | manifest.csv, checks.csv | `mean`, `wmean`, `median`, `pca` (a shuffled vector: `mean`). |
| `kind` | manifest.csv, checks.csv | `real` (built from the labels) or `shuffled` (sign-flipped differences). |
| `seed` | manifest.csv, checks.csv | The sign-flip seed of a shuffled vector; 0 for a real one. |
| `n_papers` | manifest.csv | Build papers the vector was aggregated from. |
| `layer` | manifest.csv, typical_norm.csv, checks.csv | Decoder layer (0 = the first); the vector is added to that layer's output. |
| `natural_norm` | manifest.csv | The vector's L2 norm at that layer before scaling to 1 (pca: the mean absolute projection of the differences onto the direction). |
| `typical_norm` | typical_norm.csv | Median L2 norm of the hidden state at the last prompt token and at the generated positions of `n_typical_papers` open prompts, pooled: the unit of the steer stage's alpha (`alpha_abs = alpha x typical_norm`). |
| `last_prompt` | typical_norm.csv | The median over the last prompt tokens alone. |
| `generated` | typical_norm.csv | The median over the generated positions alone (empty when no answer had a token). |
| `n_positions` | typical_norm.csv | Positions behind `typical_norm` (last prompt tokens + generated positions). |
| `check` | checks.csv | `split_half`, `separation`, `cosine_aggregations` or `cosine_methods` (defined in `checks.py`). |
| `subset` | checks.csv | split_half: `all` build papers or `strong` (a = 4) only; separation: `tune_target` or `tune_control`; else empty. |
| `value` | checks.csv | The check's value at that layer: a cosine (split_half, averaged over the repeats; cosines), or a separation rate (share of papers with `(pos - neg) . v > 0`; 0.5 = chance). |
| `n` | checks.csv | Repeats (split_half), papers (separation), build papers (cosines). |
| `other` | checks.csv | The second aggregation (cosine_aggregations), `<run ref>:<aggregation>` (cosine_methods), `strong` for a separation rate of the vector built from the strong build papers only; else empty. |

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster.md). Smoke test with the small model first:

```bash
python scripts/vectors/build.py --exp config/experiments/vectors_v3_caa.yaml --model qwen3-0.6b --limit 5
python scripts/vectors/build.py --exp config/experiments/vectors_v3_caa.yaml                       # c1 -> vectors/caa/
python scripts/vectors/build.py --exp config/experiments/vectors_v3_open_answer.yaml               # c2 -> vectors/open_answer/
```

Resumable: the differences and states are saved every 25 papers and the same command continues. The
aggregations, norms and checks are recomputed at the end of every run.
