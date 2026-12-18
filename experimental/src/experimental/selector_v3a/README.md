# selector_v3a

Selector V3-A data contract (`selector_v3_1`), V2 58-feature parity reference, weighting strategies (`A1-A3`), separated objectives (`delta_m`, `delta_recall`, 3-class `gain/unchanged/loss`), and 9-cell multi-view pooling (`A4-A6`).

## Scope & Phase Boundary
- Parallel branch `codex/selector-v3a` (owned by Gemini V3-A) for Codex review before V3-C integration.
- **CPU fixtures only in this phase**: no model fitting on real data, no test-split access, no GPU/cloud, no edits outside `selector_v3a/`.
- Exports `experimental/config/selector_v3a/schema_selector_v3_1.json` and deterministic `fixtures_for_b.jsonl` (empty pools, multiple surface spellings, unmatched incumbents, missing spans) for V3-B.

## Modules
- `contract.py`: `selector_v3_1` join keys, strict validators (duplicates, future starts, wrong pool, non-finite scores, silent inner joins, forbidden test rows, legacy group labels), signal state (`measured` / `abstention` / `unavailable`), B fixtures.
- `proposals.py`: V2 zip/expanded pairings, `rgr_v1`, `rgr_v1_rematch`, identical-proposal `rgr_unlocked_rule`, bipartite assignment with keep option, exact L1-L4 delta labeling keeping unchanged examples.
- `features.py`: Exact V2 58-feature vector (`22 base + 19 path + 17 span`), monotonic constraints, schema/matrix SHA-256 hashes, full integrity audit.
- `weights.py`: `A1` paper-equal weighting, `A2` class weighting keeping unchanged strictly positive, `A3` build-only OOF hard-example mining, `A4-A6` pooled paper weights with Kish effective N, block-grouped folds, leave-one-model-out masks.
- `objectives.py`: Separated `delta_m`, `delta_recall`, and 3-class objectives accepting `sample_weight` with fit/predict feature-schema hash enforcement.
- `evaluation.py`: Cached L1-L4 scoring, strict length/order/key checks in `score_policy_fast` and `paired_contrast`, all 13 individual citation bins plus `high_cit_gt512`, `high_cit_gt1024`, `cold_le32`, `greedy_perfect_only`, paired block bootstrap, independent total verification.
- `views.py`: Pinned 9-cell Paper A catalog (`qwen3-32b`, `qwen2.5-72b`, `llama-3.3-70b` x `K=8,16,32`), empirical per-model semicolon token verifier (`verify_semicolon_token_id`, no hardcoded `26`), span alignment requiring explicit `semi_token_id`, future-start guard, read-only `dry_run_paper_cell`, `A4/A5/A6` view selectors with LOMO holdout.
- `pipeline.py`: End-to-end synthetic CPU smoke runner enforcing `fixture_mode: true`, unconfounded A2/A3 controls, true per-model LOMO evaluation on A5/A6, and gitignored CSV run metadata (`folds.csv`, `feature_manifest.csv`, `slice_summary.csv`) alongside compact `run.json["feature_manifest"]`.

## How to Run
```bash
PYTHONPATH=src:core/src:experimental/src .venv/bin/python -m pytest -q experimental/tests/selector_v3a/
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/export_fixtures.py
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/verify_v2_parity.py
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/dry_run_views.py
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/run_smoke.py --exp experimental/config/selector_v3a/smoke_v3a.yaml --tag fixture-smoke-v3
```

## Status & Verified Checks
- **A0 V2 Read-Only Parity (`verify_v2_parity.py`, no model fitting)**: **PASS**
  - `4,554` build papers -> `121,179` unlocked pairs (`pos_dm=2,985`, `zero_dm=116,196`, `neg_dm=1,998`), exact match to V2 `events.csv`.
  - `200` build papers / `5,469` pairs x `58` features (`schema_hash=551cc73d33f31f5b8833bf9366ad1092df40a46c568b9ce1f06882523933fb80`): `max_abs_diff_vs_v2 == 0.0`.
- **Clean CPU Fixture Smoke Run (v3, Codex review revision)**: `experimental/data/runs/selector_v3a/2026-12-18_qwen3-32b_fixture-smoke-v3/` (commit `1857b1ef`, `code_warning: null`, `is_smoke: true`, `33` policies, `528` verified `per_paper.jsonl.gz` rows, `48` synthetic papers, `feature_manifest.n_cols: 58`):
  - True per-model LOMO on both `A5` and `A6` across all 3 target models (`qwen3-32b`, `qwen2.5-72b`, `llama-3.3-70b`), excluding the target model from training/selection and evaluating on the target model's own tune rows against its own `rgr_v1__<model>`.
  - Unconfounded A2/A3 controls on `qwen3-32b` K32: `A0_cls_unweighted`, `A2_ridge_cls_w`, `A2_cls_weighted`, and `A3_hard_over_A1` contrasted directly against `A1_paper_eq`.
  - All 13 individual citation bins (`bin:0-2` through `bin:4097+`) plus `high_cit_gt512`, `high_cit_gt1024`, `cold_le32`, `greedy_perfect_only`, and `all` in `slice_summary.csv`.
  - Run metadata emitted as gitignored CSVs (`folds.csv`, `feature_manifest.csv`, `slice_summary.csv`) with compact `feature_manifest` embedded in `run.json`; no extra `.json` files beside `run.json`.
- **Previous CPU Fixture Smoke Run (preserved intact)**: `experimental/data/runs/selector_v3a/2026-12-18_qwen3-32b_fixture-smoke-v2/` (commit `e53d78c7`, `code_warning: null`, `is_smoke: true`, `18` policies, `288` verified `per_paper.jsonl.gz` rows, `48` synthetic papers, `tau=0.0` vs `-0.005` evaluated separately, `A0-A6` + `rgr_v1`/`rgr_v1_rematch`/`rgr_unlocked_rule`). Legacy untracked `folds.json` and `feature_manifest.json` archived alongside it without altering `smoke-v2` outputs.
- **Read-Only 8-View Loader Dry-Run (`dry_run_views.py`, zero model fitting, zero test rows read)**: **`8/8 PASS`**, `test_rows_skipped=2733` on every cell, empirical `semi_token_id=26` verified independently per model without hardcoding:
  - `qwen3-32b` K8: 5 papers, 186 opts, 178 spans, semi `26` (35/36)
  - `qwen3-32b` K16: 5 papers, 349 opts, 340 spans, semi `26` (68/70)
  - `qwen2.5-72b` K8: 5 papers, 155 opts, 153 spans, semi `26` (36/37)
  - `qwen2.5-72b` K16: 5 papers, 326 opts, 324 spans, semi `26` (70/71)
  - `qwen2.5-72b` K32: 5 papers, 594 opts, 590 spans, semi `26` (143/146)
  - `llama-3.3-70b` K8: 5 papers, 177 opts, 173 spans, semi `26` (40/40)
  - `llama-3.3-70b` K16: 5 papers, 331 opts, 327 spans, semi `26` (77/77)
  - `llama-3.3-70b` K32: 5 papers, 605 opts, 596 spans, semi `26` (157/157)
- **Contract Alignment & Shared Fixtures for V3-B**:
  - `experimental/config/selector_v3a/schema_selector_v3_1.json`
  - `experimental/config/selector_v3a/fixtures_for_b.jsonl` (5 deterministic edge cases: normal multi-author, empty pool, multiple spellings, unmatched incumbent, missing span).
  - `experimental/config/selector_v3a/CONTRACT_ALIGNMENT.md` (field-by-field mapping between `selector_v3a` and sibling `selector_v3b`).
  - `experimental/config/selector_v3a/shared_bundle_fixtures.jsonl` (8 V2-bundle-layout synthetic records verified against `selector_v3b.adapter.item_from_v2_bundle`).
  - `experimental/config/selector_v3a/shared_split_manifest.csv` (9-row manifest including 1 excluded `test` row).
- **Note**: Real-data training, test-split evaluation, and GPU/cloud runs remain disabled (`fixture_mode: true` guard) until Codex reviews and approves V3-C integration.
