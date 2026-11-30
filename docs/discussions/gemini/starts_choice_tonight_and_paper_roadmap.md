# Action Plan: Tonight's `starts_choice` Run & Two-Paper Roadmap (2026-11-30)

## 1. Tonight's `starts_choice` Test Run Checklist

Before resubmitting `starts_choice` (`hq 104-107`, cancelled before writing rows), address the following in order:

### Must-Fix Before Running (Code / Job Hygiene)
1. **Fix `PR-1` (`core/src/shared_core/common/provenance.py:57`)**: Raise `_git` timeout (`10s -> 60s`) or avoid failing/stalling shard startup when 4 shards call `git status` concurrently.
2. **Fix `SC-1` (`starts_choice/src/starts_choice/evaluate/endpoints.py:48`)**: Replace `{t for _, t in m["pairs"]}` set deduplication so the 40 test papers with duplicate gold author strings keep `M + U == len(authors)`. (Can be merged before `evaluate` runs; verify `test_endpoints.py`.)
3. **Eliminate Baseline Drift (`SC-2`)**:
   - **Rule**: Sharding into 4 GPU jobs is **fine**, provided each shard computes its own same-card, same-job **unsteered greedy baseline** (or checks/uses `starts` `rank == 1` unforced/fresh greedy) rather than comparing H200 `starts@8` solely against stored A100 `greedy_text`.
   - In `core/src/shared_core/llm/loading.py`, consider enabling `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8` while keeping `bf16` (since `fp32` Qwen3-32B weights ~128 GB exceed single-GPU comfort).
4. **Decision on `choice_orders` (`answer_test_v3.yaml:21`)**:
   - Currently `choice_orders: 2` (8 options shown in only 2 rotations). Keeping `2` preserves 1-to-1 parity with `tune`; raising to `4` or `8` adds minimal 1-token forward cost (~2-6 min/shard) and strengthens order-consistency diagnostics.

### Zero-GPU Additions in `starts_choice/evaluate` (No Extra GPU Needed!)
Because `258f4f1` already saves `token_ids`, `token_logps`, `order_probs`, and `order_token_probs`, add these secondary analyses in `evaluate`:
1. **Safety Gate / Abstention Selector (Secondary arm)**: Test fallback to Greedy when (a) `choice` orders disagree or probability margin is below a `tune`-calibrated threshold, OR (b) Greedy's own `forward_mean` confidence exceeds a threshold (protecting `recalled`, informed by Zhiqi's `C24` `0.711` confidence AUROC).
2. **Format Stratification**: Stratify results by **`initial_first` vs `given_first`** (informed by Zhiqi's `Decode Gap`: median rank 9 vs 96).
3. **Strict Matching (`L1-L3`) & Donor Null**: Already included—report `strict M` beside broad `M`.

---

## 2. Standing Rules for Future Experiments (BiPO v2 / `split_v4`)

1. **Balanced `split_v4`**: Before any new tuned method (or BiPO v2), replace `parts.py` greedy largest-first packing so `tune` and `test` share comparable author-block size distributions, and report `all`, `known_tight`, `recalled`, and `no-title` controls together.
2. **BiPO / Steering Pair Hygiene (if revisited as BiPO v2)**:
   - Keep `max_new_tokens=96` at generation time, **but drop cut-off (`finish_reason == "length"`) negatives from training pairs (never append synthetic `<|im_end|>`)**.
   - Drop negatives with `H=0, U=0` or `m>0`; normalize name format across `y+`/`y-`; use per-token length-normalized loss + KL/gating instead of raw sequence-sum log-p.
   - Re-split into `split_v4` before tuning/testing BiPO v2.

---

## 3. Two-Paper Publication Strategy (Verified Against 50+ 2025-2026 Papers)

- **Literature overlap verdict**: `starts_choice`'s components are already published (`Sok et al. 2610.23400 App H`, `CoT-Decoding 2402.10200`, `Sample & Select 2312.09300`, `Knowing Is Not Choosing 2609.33142`), and `starts@8+choice` vs `ordinary@8+choice` on `tune` is `+0.035 [-0.007, +0.080]` (single model/dataset). Thus `starts_choice` alone cannot clear NeurIPS/ICLR/ACL/EMNLP Main.
- **Recommended Split**:
  1. **Paper 1 (Current Capstone + Workshop / Findings / Diagnostic Route)**: Combine Zhiqi's `JLens` + `Addendum 20/21` ("less knowledge than MC claimed, yet non-zero; injection fails") + our rigorous CAA/BiPO/MLP failure diagnosis (`112/239` `m>0` broken, `20`-seed random & donor controls) + `starts_choice` with safety gate (`initial` vs `given` breakdown). Strong fit for **NeurIPS/ICLR/EMNLP/ACL Workshops** immediately, and **EMNLP/ACL Findings** with a 2nd model check.
  2. **Paper 2 (New Main-Conference Method: `BoundaryBranch + SetSelect`)**: Item-boundary (`;`) conditional branching + prefix hallucination isolation + atomic entity contrastive scoring (`title - donor` + post-name state) + abstention gate on `split_v4`, evaluated across **>= 2 model families** (`Qwen3-32B` + `Llama-3.3-70B`/`Gemma-3-27B`) and **multiple benchmarks** (*Dreaming Up Authors* + `ListQA` [`arXiv:2610.19165`] + `PopQA`). Targets **EMNLP / ACL / NeurIPS / ICLR Main**.
