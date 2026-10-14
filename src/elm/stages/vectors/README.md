# vectors (Step 2; plan v3 step 4) -- one method's steering vectors from the build papers

## What it does

One run builds the vectors of **one method** (plan v3, section 6.1) from the target papers of the
`build` part of a split made from a label run, keeps the contrast states of the tune papers, aggregates
the differences four ways, adds label-shuffled controls, measures the typical hidden-state norm and
runs the CPU checks of section 6.3. Every vector is stored at unit length per layer with its natural
norm recorded, so the steer stage's alpha means the same push for every vector and control.

| Method | File | Texts per paper | State read at | Difference |
|---|---|---|---|---|
| `c1` = CAA | methods/mc_contrast.py | 12: for each of the paper's 3 false lists (below), the 2-option question (`config/prompts/mc_2option.txt`, both options "initial. surname" via `names.format_list`) with the letter written: (true=A, "A"), (true=A, "B"), (true=B, "B"), (true=B, "A") | the letter (last token), every layer | per false list (t1 - t2) + (t3 - t4); the paper's difference = the mean over its false lists = `2 * (pos - neg)` |
| `c2` = open answer | methods/open_answer.py | 4: the open question + a list in the shared format + the end-of-turn token; the true list and the same 3 false teams | every `;` of the list and the end token, averaged | `pos - neg` = true text minus the mean of the 3 false texts |
| `open_names` (C3, parked) | methods/open_names.py | the model's own answer replayed | first token of each name | matched minus made-up names; never built by default |

**Where a build paper's 3 false lists come from** (`negatives.py`, option `negatives`; user, 2026-10-14):

| `negatives` | The false lists of the build texts | Leak |
|---|---|---|
| `build_pool` (default) | drawn again for every build paper by the real_team rule (same field, same list size, same side of the "et al." cap, bin widened only when needed, closest year, no shared author key, soft reuse cap, never the paper's own list) from a pool of **the split's build-part papers only**; when that pool gives fewer than 3, the missing ones from a second pool of **the split's build + tune papers** (every group, never test; the record says `pool_fallback: dev`); seed = `config/base.yaml -> seed`, the reuse cap counted over the build papers in order, over both pools | no test paper's team enters a build text; a tune paper's team only through the fallback (`n_pool_fallback` counts those papers) |
| `measure_items` | the 3 false lists of the paper's team item (`mc_team.jsonl`, pool = all 9,108 papers): the lists the measure run showed (the behaviour before 2026-10-14) | the teams of tune and test papers sit in the build texts (181 of 472 build papers of split v1 had a false list from a test paper) |

Either way the lists and their sources are written to `build_false_lists.jsonl`, so the texts can be rebuilt
without the model. With `build_pool` a build paper whose build pool gives fewer than 3 lists (on split v1, 432 of
472 build papers get all three from the build pool alone, 5 get none; on a small split most run short) takes the
rest from the dev pool (the split's build + tune papers, never test) with the lists already found excluded, the
same reuse counter and the same per-paper draw; `pool_fallback: dev` marks its record and `n_pool_fallback` in
run.json counts such papers. A paper with no fitting source in either pool is skipped and counted; one with fewer
than 3 keeps the lists found (its difference averages over fewer texts). Only build papers with at least one
false list enter the vectors: `n_papers` (run.json and manifest.csv) is their number and `lists_per_paper` says
how many build papers have 0, 1, 2 and 3 lists; the progress line prints both. The tune papers' states always use
the team items' lists: they build no vector. The run records `leakage_share_build_texts`: the share of the split's tune + test papers whose author
key (`names.author_key`, surname + first initial, any field) appears in any build text, true or false lists.

Aggregations (`methods/aggregation.py`, plan v3 section 6.2; float32 accumulation over bf16 differences):
`mean`; `wmean` (weight `exp(margin_all / tau)` from the label run, tau the smallest of `vectors.wmean_taus`
keeping the effective number of papers at or above half; a paper without a margin gets the median);
`median` (per coordinate, the true median for even counts); `pca` (centred: unit-normalised differences,
their mean subtracted, first principal component, sign aligned with the mean -- the axis along which the
papers' differences differ most after removing their shared mean; it answers whether one dominant axis exists
apart from the mean, not what the shared direction is; no random sign flips, they change nothing in X^T X;
its natural norm is the mean absolute projection of the differences onto it). Shuffled controls: each
paper's difference times a random +1 / -1 (seed k = 1..`n_shuffled`), then the mean (kind `shuffled`).

Worked example (`c1`, one build paper with true list `S. Wu; J. Park` and false list `A. One; B. Two`, the
team of another build paper of the same field, size and bin):
text 1 asks "A: S. Wu; J. Park / B: A. One; B. Two" and writes "A" (right), text 2 the same question with
"B" (wrong), text 3 "A: A. One; B. Two / B: S. Wu; J. Park" with "B" (right), text 4 with "A" (wrong).
The states at the letter give `(h1 - h2) + (h3 - h4)`; the same for the other two false lists, averaged.
With 600 such papers the `mean` vector at layer 28 may have natural norm 3.2 while the typical hidden
state there has norm 40: the relative norm 0.08 is the "push the data suggests" (alpha = 1 x 0.08 in
the steer stage).

## Reads

| Input | What |
|---|---|
| `data/splits/<name>/split.csv` (`--split-tag`, default `v2`) | A split from a label run: the `build` targets (vectors), every `build` paper (the pool of false lists with `negatives: build_pool`) and every `build` + `tune` paper (its fallback pool), the `tune` targets and a sample of `tune` controls (states), every `tune` and `test` paper (the leakage share), through `stages/split/results.py`. |
| `data/runs/label/<run id>/paper_labels.csv` (`--label-run`, default the split's label run) | `margin_all` (the wmean weights) and `mc_team_outcome` (the strong subset of the checks), through `stages/label/results.py`. |
| `data/prepared/mc_team.jsonl` | The true list and the 3 team-kind false lists of every paper (options already in the shared format), through `stages/prepare/results.py`: the tune papers' states always, the build texts only with `negatives: measure_items`. A tune paper without an item is skipped and counted. |
| `data/prepared/papers_9108.csv` | Titles, years, authors (the true lists and the build pool), fields and bins. |
| other vectors runs (`vectors_runs:` / `--compare-runs`, optional) | Their vectors, for the cosines between methods. |
| `config/base.yaml -> vectors`, `prepare.bins`, `model.max_new_tokens`, `seed` | Aggregations, taus, counts, repeats, `negatives` (default `build_pool`); the bin order of the real_team rule; the answer length of the typical-norm generation; the seed of the draw. |

The split, the label run and the compared runs are checked first (exist, complete, same model; a smoke
test only warns about another model).

## Writes

`data/runs/vectors/caa/<date>_<model>_<tag>/` for `c1`, `data/runs/vectors/open_answer/...` for `c2`
(decision 2026-10-08; tag `full`, or `smoke<N>` with `--limit N`):

| File | Content |
|---|---|
| `build_false_lists.jsonl` | one line per build target (below): the false lists of its texts, their source papers and how far the real_team rule had to stretch. Written before the model runs; the texts are rebuilt from it and `papers_9108.csv`. |
| `diffs_<method>.pt` | `paper_ids`, `groups`, `skipped` (build papers without a false list), `n_fallback`, `position`, `diff` = bf16 `[n_build_papers, n_layers, d]`. Resumable (saved every 25 papers). Git-ignored. |
| `states_tune.pt` | The same for the tune papers (on their team items' lists) with `pos` and `neg` (bf16) instead of `diff`, for the separation check. |
| `vectors_<aggregation>.pt` | kind `real`: `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, `method`, `kind`, `aggregation`, `seed` 0, `n_papers`; wmean also `tau`, `n_eff`, `n_missing`; pca `centred` (true). |
| `vectors_shuffled<k>.pt` | kind `shuffled`, seed k, aggregation `mean`, plus the `signs` used. |
| `manifest.csv` | one row per vector file and layer (below). The steer stage selects vectors by `kind`, `method`, `aggregation`, `seed`. |
| `typical_norm.csv` | one row per layer (below). |
| `checks.csv` | one row per check and layer (below). |
| `run.json`, `README.md` | the run card (settings incl. `negatives` and `seed`, label run, compared runs, counts: `n_papers` (build papers with at least one false list, the same number as in manifest.csv), `lists_per_paper`, `n_pool_fallback`, `n_build_short_lists`, `leakage_share_build_texts`, `n_held_out_papers`) and the generated description. |

## Metrics

| Column | File | Meaning |
|---|---|---|
| `file` | manifest.csv | The vector file (`vectors_mean.pt`, `vectors_shuffled3.pt`, ...). |
| `method` | manifest.csv, checks.csv | `c1` or `c2`. |
| `aggregation` | manifest.csv, checks.csv | `mean`, `wmean`, `median`, `pca` (a shuffled vector: `mean`). |
| `kind` | manifest.csv, checks.csv | `real` (built from the labels) or `shuffled` (sign-flipped differences). |
| `seed` | manifest.csv, checks.csv | The sign-flip seed of a shuffled vector; 0 for a real one. |
| `n_papers` | manifest.csv, run.json | Build papers the vector was aggregated from: those with at least one false list (run.json holds the same number, not the number of build targets). |
| `layer` | manifest.csv, typical_norm.csv, checks.csv | Decoder layer (0 = the first); the vector is added to that layer's output. |
| `natural_norm` | manifest.csv | The vector's L2 norm at that layer before scaling to 1 (pca: the mean absolute projection of the differences onto the direction). |
| `typical_norm` | typical_norm.csv | Median L2 norm of the hidden state at the last prompt token and at the generated positions of `n_typical_papers` open prompts, pooled: the unit of the steer stage's alpha (`alpha_abs = alpha x typical_norm`). The model's own answer is joined to the prompt by the gap stage's rule (`llm.scoring.candidate_tokens`: the prompt's token ids must stay unchanged, else the answer is tokenised apart; `norms.joined_ids`), so the last prompt token is the one the model saw. |
| `last_prompt` | typical_norm.csv | The median over the last prompt tokens alone. |
| `generated` | typical_norm.csv | The median over the generated positions alone (empty when no answer had a token). |
| `n_positions` | typical_norm.csv | Positions behind `typical_norm` (last prompt tokens + generated positions). |
| `check` | checks.csv | `split_half`, `separation`, `cosine_aggregations`, `cosine_methods` or `cosine_top_bins` (the mean vector from the build papers of the 4 highest citation bins of `prepare.bins` against the mean vector from all build papers: does the direction come from the well-cited papers alone?); defined in `checks.py`. |
| `subset` | checks.csv | split_half: `all` build papers or `strong` (a = 4) only; separation: `tune_target` or `tune_control`; cosine_top_bins: `top_bins`; else empty. |
| `value` | checks.csv | The check's value at that layer: a cosine (split_half, averaged over the repeats; cosines), or a separation rate (share of papers with `(pos - neg) . v > 0`; 0.5 = chance). |
| `n` | checks.csv | Repeats (split_half), papers (separation), build papers (cosines; cosine_top_bins: the build papers in the top bins). |
| `other` | checks.csv | The second aggregation (cosine_aggregations), `<run ref>:<aggregation>` (cosine_methods), `strong` for a separation rate of the vector built from the strong build papers only, the bins joined with `,` (cosine_top_bins); else empty. |
| `paper_id` | build_false_lists.jsonl | The build target the line belongs to. |
| `lists` | build_false_lists.jsonl | Its false lists (up to 3), each a list of names in the shared "initial. surname" format; `[]` when no pool holds a fitting source (the paper is skipped). |
| `sources` | build_false_lists.jsonl | The papers whose teams the lists are, in the same order (with `negatives: build_pool` build-part papers first, then the dev pool's when `pool_fallback` is `dev`; with `measure_items` the item's `false_sources`). |
| `bin_window` | build_false_lists.jsonl | How far the citation bin was widened to find them: 0 = the same bin, 1 / 2 = that many bins each way, 3 = any bin, `null` = no source at all. With `pool_fallback: dev`: the build draw's window when it found a list, else the dev draw's. |
| `over_cap` | build_false_lists.jsonl | How many of the lists come from a source already used 3 times (the soft reuse cap); summed over the build and the dev draw. |
| `et_al_mismatch` | build_false_lists.jsonl | How many of the lists sit on the other side of the 8-name cap ("et al." shown in some options but not all); summed over the build and the dev draw. |
| `pool_fallback` | build_false_lists.jsonl | `dev` when at least one list came from the dev pool (the split's build + tune papers, never test) because the build pool gave fewer than 3; `null` otherwise (also with `measure_items`). |
| `leakage_share_build_texts` | run.json | The share of the split's tune + test papers (`n_held_out_papers`) with an author key (surname + first initial, any field) among the names of any build text, true or false lists; `null` without tune or test papers. |
| `n_build_short_lists` | run.json | Build targets with 1 or 2 false lists instead of 3 (their difference averages over fewer texts). |
| `n_pool_fallback` | run.json | Build targets whose `pool_fallback` is `dev`. |
| `lists_per_paper` | run.json | `{"0": a, "1": b, "2": c, "3": d}`: how many build targets have 0, 1, 2 and 3 false lists (0 = skipped; the four add up to the build targets). |

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster.md). Smoke test with the small model first:

```bash
python scripts/vectors/build.py --exp config/experiments/vectors_v3_caa.yaml --limit 5 --tag smoke-caa
python scripts/vectors/build.py --exp config/experiments/vectors_v3_caa.yaml                       # c1 -> vectors/caa/
python scripts/vectors/build.py --exp config/experiments/vectors_v3_open_answer.yaml               # c2 -> vectors/open_answer/
```

Resumable: the differences and states are saved every 25 papers and the same command continues. The
aggregations, norms and checks are recomputed at the end of every run. The settings in run.json hold
`model_revision` and `chat_template_sha256` (`llm/loading.model_identity`): a later segment loaded with
other weights or another chat template is refused.
