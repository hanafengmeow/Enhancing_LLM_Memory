# Independent Audit & Cross-Repo Synthesis (2026-11-30)

Verified against `Enhancing_LLM_Memory` (`ef52893`) and `ZhiQ1/jlens-authorship-recall` (`bcf7ca9`).

## 1. Code Bugs Verified (Actionable for Claude)

| ID | Status | Location | What is wrong & impact | Fix |
|---|---|---|---|---|
| `AC-1` | Open (P1) | `src/elm/stages/evaluate/tables.py:186,218`, `src/elm/stages/steer/results.py:63-69`, `src/elm/stages/evaluate/stats.py:176`, `src/elm/stages/analysis/steer_tables.py:81` | `rank_among_controls` and `helped_hurt` assume larger-is-better for all metrics. On smaller-is-better metrics (`hr2`, `h`, `u`), signs are inverted: CAA `tests.csv` records `known all hr2 = -0.002140` (`p = 0.0393`) as `rank = 21/21` (worst) instead of `0/21` (best), and swaps `share_helped`/`share_hurt`. Did **not** affect `bipo` or `gen_select`. | Parameterize metric direction (`hr2`, `h`, `u` smaller-is-better; `n_names` neutral) and recompute CPU evaluate tables (0 GPU). |
| `PE-3` | Open (P1) | `src/elm/stages/steer/pipeline.py:137-148`, `src/elm/stages/steer/settings.py:178-183` | `check_test_part` counts `grid.settings` before `expand_grid` multiplies `positions` / `signs` under `from_run`. Not triggered in CAA or BiPO tests, but remains a latent guard bypass. | Validate expanded real `+v` setting count `== 1` after `expand_grid`. |
| `GS-1` | Open (v1/CI) | `gen_select/config/prompts/mc_choose_lists.txt`, `gen_select/src/gen_select/evaluate/{summary.py:67,figures.py:92}` | All 24 all-papers runs used v1 prompt (`Answer: 1`/`2` examples -> up to 33.6% `"1"` picks). `2026-11-25` `prompt2` (`mc_choose_lists_v2.txt`) cut `"1"` from 33.6% to 23.1% (chance 2.2%, still strong primacy bias) with `HR2` unchanged (`0.970 -> 0.971`). `figures.py` plots unpaired CIs instead of `contrasts.csv`. | Do not rerun all 24 v1 jobs; fix `figures.py` to plot paired `contrasts.csv` intervals (0 GPU). |
| `SC-1` | Open (Test bug) | `starts_choice/src/starts_choice/evaluate/endpoints.py:48` | `{t for _, t in m["pairs"]}` set-deduplicates matched gold strings. On 40 of 3,829 test papers that have duplicate author strings in `gold["authors"]`, `M + U < len(authors)`. | Count matched pairs by gold index (or list/multiset matching) rather than `set`, preserving `M + U == len(authors)`. |
| `PR-1` | Open (Cluster crash) | `core/src/shared_core/common/provenance.py:57,70` | `_git` uses a hard `timeout=10`. Concurrent 4-shard job startup (`hq 104-107`) timed out shard 2 on `git status` before answering (`998cdf2`). | Increase timeout (e.g. `60s`) or avoid hard failure on slow Lustre/NFS `git status` at job start. |
| `SC-2` | Open (Baseline drift) | `starts_choice/src/starts_choice/answer/pipeline.py:126` & `evaluate/endpoints.py:114` | Evaluates H200 `starts@8` against stored A100 `greedy_text`. Same-H200 runs at `8eaa79d` show 37.5% (`1,436/3,829`) unsteered baseline text drift (`289-312` hits) due to `bf16` non-associativity + low first-token confidence (median `p=0.022`). | Record a fresh same-shard unsteered greedy baseline (or compare against `starts` `rank=1` + deterministic `bf16` settings) in every shard. |

## 2. Experimental Confounds Verified (No Silent Hook/Loss Bug)

1. **`src/elm`, `bipo`, `conditioned` core forward/loss/hook code is clean**: `hooks.py` position-ID masking, `bipo/train/{loss.py,batches.py}` shift/mask/sign, `bipo/tune/settings.py` norm-matched controls, and `conditioned/model_io.py` autograd are all verified clean.
2. **Why `CAA` (`+0.48 M/100`), `BiPO` (`14/14` test failures, `112/239` `m>0` broken), and `conditioned` (`257/560` text-identical to `map_shuffled`) failed**:
   - **`split_v3` block-size skew** (`src/elm/stages/split/parts.py:63-77`): Largest-first block packing with `tune` at 10% pushed `103-155` paper blocks into `build`/`test` (`m_base=0.1258`) and left `max_block=2` in `tune` (`m_base=0.0866`).
   - **`floor_check` override** (`data/splits/v3/card.json:34`): `0-2` citation MC pass rate was `38.57%` (`25.5%` tight vs `10%` max), inflating `known` with cue-passing items.
   - **BiPO pair confounds** (`pairs_build_v3.jsonl`): `known verbatim` (`2,840`) has `y+` `20.29` vs `y-` `31.85` tokens, `78.4%` style mismatch, `267` (`9.4%`) negatives with `m>0`, `240` (`8.5%`) cut-off negatives given synthetic `<|im_end|>`, plus `60` `H=0, U=0` negatives in `all_build`. Model learned shortening (`names -0.55`) and first-name perturbation (`90.6%` rescues change first name), breaking `46.86%` (`112/239`) of working baseline papers.
   - **`MapPush` collapse** (`experimental/conditioned/`): Copying BiPO's `lr=5e-4` to a 2.6M-parameter MLP with unconditioned `up.bias` and `capped(v, 28.41)` saturated outputs at the `28.41` cap from Epoch 1, collapsing onto a global vector.

## 3. Zhiqi's `jlens-authorship-recall` (`bcf7ca9`) Synthesis

Direct inspection of `371_stage12.py`, `stage12_cpu_report.md`, `summary_a20/a20_report.md`, `summary_a21/`, `summary_a16_20261115/report.md`, and `summary_decode_gap_20261114/report.md`:

1. **Less knowledge than Zhong et al. / MC claimed, yet non-zero**:
   - Zhong et al. claimed `78.9%` chance-corrected MC accuracy at `0-2` citations and `93.9%` retrieval bottlenecks.
   - Zhiqi's Stage 12 (`N2`) shows `~1/3` of `target - control` output separation exists **without any title** (`+0.087` vs `+0.247`).
   - **Addendum 20 (`a20_report.md`, Nov 20)**: Semantically close **fictitious titles** capture **`75.1%`** (`phi_T = 0.751`) of the true-vs-false title gap, leaving only **`+0.106`** (`+0.056` `target - control`) truly paper-specific in late layers (L40-L62).
2. **Causal injection fails too (`Addendum 21`, Nov 21)**: Amplifying arrived paper-specific L48/L52 states (`beta = 1, 2, 4` on `1,200` papers) yields **0 significant recall gain** (`base 3.8%`, Holm `p = 0.65-1.0`), independently corroborating CAA/BiPO/MLP failures.
3. **Direct guidance for `starts_choice` (`Decode Gap` + `Addendum 16 B/D` + `C24`)**:
   - `Decode Gap` (`4,104` Group A papers): First-token median rank is **9** for `initial_first` (`76%` of A, `36.1%` at rank `<=5`), vs **96** (`48.7% > 100`) for `given_first` (`24%` of A); `70%` of rank 2-5 winners are top-20 frequent initials/names (`' M'`, `David`, `John`).
   - `Addendum 16 B`: Supplying the first initial (`F4`) boosts A's full-name recovery `1.5% -> 12.3%` (`+0.085` DiD over B, `p=0.0025`), validating the `starts` mechanism.
   - `C24` (`29a6188`): Model's own output-confidence baseline reaches AUROC **`0.711`** (`probe` adds `+0.05-0.06` at L40-L52), motivating a **confidence/order-consistency safety gate** on `choice` to eliminate `recalled` losses.
