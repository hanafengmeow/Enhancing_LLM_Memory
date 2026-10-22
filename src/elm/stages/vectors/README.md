# vectors (Step 2; plan v3 step 4) -- one method's steering vectors from the build papers

## What it does

One run builds the vectors of **one method** (plan v3, section 6.1) from the `build` papers of a split made from a
label run (`selection.py`): those of the groups `papers.groups` names (default `[known]`; the paper combinations of
docs/experiment_design.md step 4 are `[known]`, `[known, notsure]` and `[known, notsure, recalled]`), with
`papers.group_column: group_tight` only the known ones that are known under the tightened rule in the split's own
label run too (a subset, a = 4 and p_true >= 0.5 within a >= 3; only with `groups: [known]`), and with
`papers.bins: [...]` only those citation bins (the vector sources a, b, c of the steering pilot, user 2026-10-15); a
named group without build papers is refused. It keeps
the contrast states of the tune papers (only with `checks: true`), aggregates
the differences four ways, adds label-shuffled controls, measures the typical hidden-state norm and
runs the CPU checks of section 6.3. Every vector is stored at unit length per layer with its natural
norm recorded, so the steer stage's alpha means the same push for every vector and control.

| Method | File | Texts per paper | State read at | Difference |
|---|---|---|---|---|
| `c1` = CAA | methods/mc_contrast.py | 12: for each of the paper's 3 false lists (below), the 2-option question (`config/prompts/mc_2option.txt`, both options "initial. surname" via `names.format_list`) with the letter written: (true=A, "A"), (true=A, "B"), (true=B, "B"), (true=B, "A") | the letter (last token), every layer | per false list (t1 - t2) + (t3 - t4); the paper's difference = the mean over its false lists = `2 * (pos - neg)` |
| `c2` = open answer | methods/open_answer.py | 4: the open question + a list in the shared format + the end-of-turn token; the true list and the same 3 false teams | every token of the list that ends with `;` (a name ending with a period gives one `.;` token) and the end token, averaged | `pos - neg` = true text minus the mean of the 3 false texts |

The current design (docs/experiment_design.md step 4) builds `c1` only; `c2` is **not in the current design; the
code stays** (tested; a vectors run of method `c2` goes to `data/runs/vectors/open_answer/`).

**One GPU pass for several combinations** (`reuse.py`, `diffs_run:` / `--diffs-run`): the run of the largest
combination computes every build paper's difference on the GPU; a run of a smaller one names it as `diffs_run` and
reads its rows (in its own build papers' order), its false lists, its typical norm and its model identity, with no
model. Refused: a diffs run that is not complete, differs in model, method, split, negatives, seed or position,
lacks a build paper, itself read another run's differences, or (with `checks: true`) kept other tune states.
Example: `known + notsure + recalled` (about 3,444 papers on the new split) on the GPU, then `known` and
`known + notsure` from it on a CPU node (`submit.sh --gpu none`: the differences are git-ignored and stay in the
clone).

**Without checks** (`grid.checks: false`; the full design, advisor 2026-10-15): no tune states are collected (less
GPU work), no checks.csv is written, and the run is complete after the vectors, the typical norm and the report.

C3 (states before true vs made-up names in the model's own answers) is parked with its topic
(docs/discussions/iti/); its old file could not run under the method contract and was deleted (git keeps it).

**Where a build paper's 3 false lists come from** (`negatives.py`, base.yaml `vectors.negatives`; user, 2026-10-14):

| `negatives` | The false lists of the build texts | Leak |
|---|---|---|
| `build_pool` (base.yaml) | drawn again for every build paper by the real_team rule (same field, same list size, same side of the "et al." cap, bin widened only when needed, closest year, no shared author key, soft reuse cap, never the paper's own list) from a pool of **the split's build-part papers only**; when that pool gives fewer than 3, the missing ones from a second pool of **the split's build + tune papers** (every group, never test; the record says `pool_fallback: dev`); seed = `config/base.yaml -> seed`, the reuse cap counted over the build papers in order, over both pools | no test paper's team enters a build text; a tune paper's team only through the fallback (`n_pool_fallback` counts those papers) |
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
key (`names.author_keys`, surname + first initial, any field) appears in any build text, true or false lists,
and `false_list_bin_distance`: per build paper, how many citation bins each false list's source lies from the
paper's own bin, and the count over all lists (the build pool holds only recognised papers and is small, so the
rule may reach into more cited bins; the rule is revisited only if the distances turn out large; user,
2026-10-14, audit STE-F7). `results.load_build_text_papers` gives every paper whose author list is written in a
build text (the build papers in the vectors and every source, the dev pool's tune papers included).

Aggregations (`aggregation.py`, plan v3 section 6.2; float32 accumulation over bf16 differences):
`mean`; `wmean` (weight `exp(margin_all / tau)` from the label run, tau the first of `vectors.wmean_taus`
keeping the effective number of papers at or above `vectors.wmean_min_share` of them, half; a paper without a
margin gets the median; when no tau keeps that share the run is refused with the share each tau keeps,
`aggregation.WmeanTauError`, never the largest tau taken silently (2026-10-21; the finished runs' tau 8 kept 57%));
`median` (per coordinate, the true median for even counts); `pca` (centred: unit-normalised differences,
their mean subtracted, first principal component, sign aligned with the mean -- the axis along which the
papers' differences differ most after removing their shared mean; it answers whether one dominant axis exists
apart from the mean, not what the shared direction is; no random sign flips, they change nothing in X^T X;
its natural norm is the mean absolute projection of the differences onto it). **Shuffled controls** (plan v3
section 1.6; user, 2026-10-14, audit STE-F1): each paper's difference times a random +1 / -1 (seed k =
1..`n_shuffled`), the mean, then **the component along the real mean vector of the same method and layer is
removed**, and only then is the vector scaled to length 1 (kind `shuffled`). Without the removal a flipped mean
keeps (sum of the signs / n) times the real mean: simulated at a per-paper cosine of 0.45, a shuffled vector
reached a cosine of 0.38 with the real vector and, pushed at full strength, could reach screen B's bar although
the real vector works. Its natural norm is its length after the removal; checks.csv records its cosine with the
real vector before and after (`cosine_shuffled_real`).

Worked example (`c1`, one build paper with true list `S. Wu; J. Park` and false list `A. One; B. Two`, the
team of another build paper of the same field, size and bin):
text 1 asks "A: S. Wu; J. Park / B: A. One; B. Two" and writes "A" (right), text 2 the same question with
"B" (wrong), text 3 "A: A. One; B. Two / B: S. Wu; J. Park" with "B" (right), text 4 with "A" (wrong).
The states at the letter give `(h1 - h2) + (h3 - h4)`; the same for the other two false lists, averaged.
With 600 such papers the `mean` vector at layer 28 may have natural norm 3.2 while the typical hidden
state there has norm 40: the relative norm 0.08 is the "push the data suggests" (alpha = 1 x 0.08 in
the steer stage). If shuffled seed 3 gives a flipped mean whose cosine with that mean vector is 0.20 at layer 28
(`cosine_shuffled_real`, `before`), the stored control is that flipped mean minus its 0.20 share along the mean
vector: cosine 0 (`after`).

## Reads

| Input | What |
|---|---|
| `data/splits/<name>/split.csv` (`--split-tag` or `split:`, no default: refused without one) | A split from a label run: the `build` papers of the `known` group (vectors; with `papers.group_column: group_tight` only those that are `known` in the label run's `group_tight` column, in the bins `papers.bins`, `all` or a list of `prepare.bins`; an unknown bin, a column the label run lacks and an empty selection are refused before the model loads), every `build` paper of every group and bin (the pool of false lists with `negatives: build_pool`: it never shrinks with the selection, so every false list keeps its bin match) and every `build` + `tune` paper (its fallback pool), every `known` `tune` paper and a sample of the `unknown` ones (states; always the split's own `group`; a split before 2026-10-18 names them `target` and `control`, read as today's names by `papers_of`), every `tune` and `test` paper (the leakage share), through `stages/split/results.py` (`papers_of`). |
| `data/runs/label/<run id>/paper_labels.csv` (the split card's label run; `label_run:` / `--label-run` may name it, and another label run is refused) | `margin_all` (the wmean weights), `mc_team_outcome` (the strong subset of the checks) and, with `papers.group_column: group_tight`, the `group_tight` column (which known build papers are kept), through `stages/label/results.py`. |
| `data/prepared/mc_team.jsonl` | The true list and the 3 team-kind false lists of every paper (options already in the shared format), through `stages/prepare/results.py`: the tune papers' states always, the build texts only with `negatives: measure_items`. A tune paper without an item is skipped and counted. |
| `data/prepared/papers_9108.csv` | Titles, years, authors (the true lists and the build pool), fields and bins. |
| other vectors runs (`vectors_runs:` / `--compare-runs`, optional) | Their vectors, for the cosines between methods; each must come from the same split (`split_sha256`), else the run is refused. |
| `config/base.yaml -> vectors`, `prepare.bins`, `model.max_new_tokens`, `seed` | Every setting of the run (`method`, `negatives`, `aggregations`, `wmean_taus`, `wmean_min_share`, `n_shuffled`, `n_typical_papers`, `n_states_unknown` (an experiment file before 2026-10-18: `n_states_controls`, read as this), `split_half_repeats`, `n_top_bins`, `norms_batch_size`, `checks`; the experiment's `grid` may override any of them and nothing else); the bin order of the real_team rule and of the bin distances; the answer length of the typical-norm generation; the seed of the draw. |

Before the model is loaded: the experiment file's keys (top level, `papers`, `grid`) and base.yaml's vectors
section are checked (`common/config.check_keys`: a misspelt key is refused, never replaced by a default); the
split, the label run and the compared runs are checked (exist, complete, same model -- a smoke test only warns
about another model --, the split's own label run, the same split); the run folder is checked (finished, other
settings, other code, another process writing it: `common/runs.check_settings`, the model identity compared once
the model is loaded).

## Writes

`data/runs/vectors/caa/<date>_<model>_<tag>/` for `c1`, `data/runs/vectors/open_answer/...` for `c2`
(decision 2026-10-08; tag `full`, or `smoke<N>` with `--limit N`):

| File | Content |
|---|---|
| `build_false_lists.jsonl` | one line per known build paper (below): the false lists of its texts, their source papers and how far the real_team rule had to stretch. Written before the model runs; the texts are rebuilt from it and `papers_9108.csv`. |
| `diffs_<method>.pt` | `paper_ids`, `groups`, `skipped` (build papers without a false list), `n_fallback`, `position`, `diff` = bf16 `[n_build_papers, n_layers, d]`. Resumable (saved every 25 papers through a hidden temporary file and a rename). Git-ignored: its copy is in the Hugging Face backup (docs/offsite_data.md; `scripts/offsite/fetch.py --runs <this run>`). |
| `states_tune.pt` | The same for the tune papers (on their team items' lists) with `pos` and `neg` (bf16) instead of `diff`, for the separation check. |
| `vectors_<aggregation>.pt` | kind `real`: `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, `method`, `kind`, `aggregation`, `seed` 0, `n_papers`; wmean also `tau`, `n_eff`, `n_missing`; pca `centred` (true). |
| `vectors_shuffled<k>.pt` | kind `shuffled`, seed k, aggregation `mean`, the real mean direction removed, plus the `signs` used (the flipped mean before the removal is rebuilt from them and the differences). |
| `manifest.csv` | one row per vector file and layer (below). The steer stage selects vectors by `kind`, `method`, `aggregation`, `seed`. |
| `typical_norm.csv` | one row per layer (below). |
| `checks.csv` | one row per check and layer (below). |
| `run.json`, `README.md` | the run card (settings: every key of base.yaml vectors as used, `groups`, `group_column` and `bins` (which build papers), `diffs_run` (null, or the vectors run whose differences were read), `seed`, `split_sha256`, the label run, `model_revision`, `chat_template_sha256`; compared runs; counts: `n_papers` (build papers with at least one false list, the same number as in manifest.csv), `lists_per_paper`, `n_pool_fallback`, `n_build_short_lists`, `leakage_share_build_texts`, `n_held_out_papers`, `false_list_bin_distance`) and the generated description. |

## Metrics

| Column | File | Meaning |
|---|---|---|
| `file` | manifest.csv | The vector file (`vectors_mean.pt`, `vectors_shuffled3.pt`, ...). |
| `method` | manifest.csv, checks.csv | `c1` or `c2`. |
| `aggregation` | manifest.csv, checks.csv | `mean`, `wmean`, `median`, `pca` (a shuffled vector: `mean`). |
| `kind` | manifest.csv, checks.csv | `real` (built from the labels) or `shuffled` (sign-flipped differences, the real mean direction removed). |
| `seed` | manifest.csv, checks.csv | The sign-flip seed of a shuffled vector; 0 for a real one. |
| `n_papers` | manifest.csv, run.json | Build papers the vector was aggregated from: those with at least one false list (run.json holds the same number, not the number of known build papers). |
| `groups` | manifest.csv, run.json (settings) | The split groups whose build papers the vector was built from, joined by `+` in the manifest (`known+notsure+recalled`), a list in run.json; a run before 2026-10-18 has none and built from `known`. |
| `group_column` | manifest.csv, run.json (settings) | Which known build papers the vector was built from: `group` (every known build paper of the split) or `group_tight` (only those that are known under the tightened rule in the label run's `group_tight` column, a subset). |
| `bins` | manifest.csv, run.json (settings) | The citation bins the known build papers were taken from: `all`, or the bins joined with `,` in manifest.csv (`0-2,3-4,5-8,9-16,17-32`) and as a list in run.json. The leakage share and `n_papers` count the selected known papers only; the pool of false lists is the whole build part either way. |
| `layer` | manifest.csv, typical_norm.csv, checks.csv | Decoder layer (0 = the first); the vector is added to that layer's output. |
| `natural_norm` | manifest.csv | The vector's L2 norm at that layer before scaling to 1 (pca: the mean absolute projection of the differences onto the direction; shuffled: the length after the real mean direction was removed). |
| `typical_norm` | typical_norm.csv | Median L2 norm of the hidden state at the last prompt token and at the generated positions of `n_typical_papers` open prompts, pooled: the unit of the steer stage's alpha (`alpha_abs = alpha x typical_norm`). The model's own answer is joined to the prompt by the gap stage's rule (`llm.scoring.candidate_tokens`: the prompt's token ids must stay unchanged, else the answer is tokenised apart; `norms.joined_ids`), so the last prompt token is the one the model saw. |
| `last_prompt` | typical_norm.csv | The median over the last prompt tokens alone. |
| `generated` | typical_norm.csv | The median over the generated positions alone (empty when no answer had a token). |
| `n_positions` | typical_norm.csv | Positions behind `typical_norm` (last prompt tokens + generated positions). |
| `check` | checks.csv | `split_half`, `separation`, `cosine_aggregations`, `cosine_methods`, `cosine_top_bins` (the mean vector from the build papers of the `n_top_bins` highest citation bins of `prepare.bins` against the mean vector from all build papers: does the direction come from the well-cited papers alone?), `cosine_shuffled_real` (a shuffled vector against the real mean vector, before and after the removal: plan v3 6.3) or `cosine_layers` (a vector at this layer against itself at the next layer, for every stored vector: the shuffled ones show how much any direction carries over between neighbouring layers); defined in `checks.py`. |
| `subset` | checks.csv | split_half: `all` build papers or `strong` (a = 4) only; separation: `tune_known` or `tune_unknown` (a run before 2026-10-18: `tune_target`, `tune_control`); cosine_top_bins: `top_bins`; cosine_shuffled_real: `before` (the flipped mean as drawn) or `after` (the stored control: 0); else empty. |
| `value` | checks.csv | The check's value at that layer: a cosine (split_half, averaged over the repeats; cosines), or a separation rate (share of papers with `(pos - neg) . v > 0`; 0.5 = chance). |
| `n` | checks.csv | Repeats (split_half), papers (separation), build papers (cosines; cosine_top_bins: the build papers in the top bins). |
| `other` | checks.csv | The second aggregation (cosine_aggregations), `<run ref>:<aggregation>` (cosine_methods), `strong` for a separation rate of the vector built from the strong build papers only, the bins joined with `,` (cosine_top_bins), `mean` (cosine_shuffled_real: the real vector compared with), the next layer's number (cosine_layers); else empty. |
| `paper_id` | build_false_lists.jsonl | The known build paper the line belongs to. |
| `lists` | build_false_lists.jsonl | Its false lists (up to 3), each a list of names in the shared "initial. surname" format; `[]` when no pool holds a fitting source (the paper is skipped). |
| `sources` | build_false_lists.jsonl | The papers whose teams the lists are, in the same order (with `negatives: build_pool` build-part papers first, then the dev pool's when `pool_fallback` is `dev`; with `measure_items` the item's `false_sources`). |
| `bin_window` | build_false_lists.jsonl | How far the citation bin was widened to find them: 0 = the same bin, 1 / 2 = that many bins each way, 3 = any bin, `null` = no source at all. With `pool_fallback: dev`: the build draw's window when it found a list, else the dev draw's. |
| `over_cap` | build_false_lists.jsonl | How many of the lists come from a source already used 3 times (the soft reuse cap); summed over the build and the dev draw. |
| `et_al_mismatch` | build_false_lists.jsonl | How many of the lists sit on the other side of the 8-name cap ("et al." shown in some options but not all); summed over the build and the dev draw. |
| `pool_fallback` | build_false_lists.jsonl | `dev` when at least one list came from the dev pool (the split's build + tune papers, never test) because the build pool gave fewer than 3; `null` otherwise (also with `measure_items`). |
| `leakage_share_build_texts` | run.json | The share of the split's tune + test papers (`n_held_out_papers`) with an author key (surname + first initial, any field) among the names of any build text, true or false lists; `null` without tune or test papers. |
| `false_list_bin_distance` | run.json | `per_paper`: for every build paper, the distance in citation bins (places in `prepare.bins`) between each false list's source and the paper itself, in the order of its `sources` (a paper in 33-64 with sources in 33-64, 65-128 and 9-16: `[0, 1, 2]`); `counts`: false lists per distance over all build papers; `mean`, `max`; `n_unknown`: lists whose distance is unknown (a bin missing). |
| `n_build_short_lists` | run.json | Known build papers with 1 or 2 false lists instead of 3 (their difference averages over fewer texts). |
| `n_pool_fallback` | run.json | Known build papers whose `pool_fallback` is `dev`. |
| `lists_per_paper` | run.json | `{"0": a, "1": b, "2": c, "3": d}`: how many known build papers have 0, 1, 2 and 3 false lists (0 = skipped; the four add up to the known build papers). |

## How to run

GPU (cluster: `scripts/cluster/submit.sh`, docs/cluster_explorer.md). The full design's three paper combinations
(docs/experiment_design.md step 4) are one experiment file each; the commands on the cluster and their checks are in
docs/runs/full_design.md sections 4 and 4b. Smoke test first, on Qwen3-32B with its own tag:

```bash
python scripts/vectors/build.py --exp config/experiments/vectors_full_knr.yaml --limit 5 --tag smoke-knr
python scripts/vectors/build.py --exp config/experiments/vectors_full_knr.yaml     # known + notsure + recalled: the differences on the GPU, once
python scripts/vectors/build.py --exp config/experiments/vectors_full_kn.yaml      # known + notsure: the knr run's differences (diffs_run), no model
python scripts/vectors/build.py --exp config/experiments/vectors_full_k.yaml       # known: the same
python scripts/vectors/build.py --exp config/experiments/vectors_full2_knr.yaml    # the second build (wmean taus up to 16) from the same differences, no model; _kn, _k likewise
python scripts/vectors/build.py --exp config/experiments/vectors_v3_pilot_b.yaml   # the closed pilot's source b: the known papers of group_tight, all bins
```

The steering pilot's five sources (`vectors_v3_pilot_a.yaml` every known paper of `group`, `_b` every known paper of
`group_tight`, `_c_low` / `_c_mid` / `_c_high` the known papers of `group_tight` in the bins 0-32 / 33-512 / 513+) differ only
in `papers.group_column` and `papers.bins`; each is one run with its own tag.

Resumable: the differences and states are saved every 25 papers and the same command continues, and the model
is loaded only for what the folder lacks (`pipeline.model_work`: build papers without a difference, tune papers
without states, a missing typical_norm.csv). A re-run whose tensors are complete loads no model: it keeps its
vector files when all of them are there from the same papers (`assemble.stored_vectors`; else it rebuilds them
all) and only redoes the checks and the README (`assemble.py`). Example: the 2,840-paper pilot job of 2026-10-15
was killed for memory in the checks after writing every vector; the same command finishes it without a GPU.
If the code moved on since the run was written and a file that can change a run's rows differs (`common/runs.check_code_commit`:
Python under src/ or scripts/, base.yaml, models.yaml, the prompts, the run's experiment file), the run is refused; when
those files cannot change the rows this run holds (its differences, states and typical norm are complete, the tail
recomputes the vectors, the checks and the README from them), finish it with the same command plus
`--accept-code-change "REASON"`: run.json records the decision (`code_changes_accepted`: the two commits, the files,
the reason, the date) and the README states it; the claims, settings and upstream checks still apply.

The CPU part after the model (the aggregations, then the checks) reads the stored tensors one layer at a time
(`aggregation.layer_of`): on a synthetic 2,840 x 64 x 5,120 tensor with 766 tune papers the checks peak at 3.3 GB
on the laptop against 6.4 GB before (whole-tensor copies of the halves, the strong subset, the sign-flipped
differences and the float32 states), and they take about 55 s per split-half repeat (the pca singular vectors of
64 layers x 2 halves), about 20 minutes for the 20 repeats, longer on the cluster's 4 CPUs. So on the cluster the
checks leave the GPU job: `scripts/cluster/submit.sh --checks-job` runs `build.py ... --no-checks` on the GPU
(differences, states, vectors, typical norm; the model is released before the aggregations; run.json status
`partial`) and then `build.py ... --checks-only` as a CPU job on partition short (no model: a run that still needs
one is refused). The log of the CPU part names the peak memory of the process. The settings in run.json hold
`model_revision` and `chat_template_sha256` (`llm/loading.model_identity`): a later segment loaded with
other weights or another chat template is refused. A refusal that needs no model (a misspelt key, a label
run other than the split's, a compared run of another split, a finished run folder, other settings) comes
before the model is loaded.
