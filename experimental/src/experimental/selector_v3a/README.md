# selector_v3a

Selector V3-A data contract (`selector_v3_1`), V2 58-feature parity reference, weighting strategies (`A1-A3`), separated objectives (`delta_m`, `delta_recall`, 3-class `gain/unchanged/loss`), and 9-cell multi-view pooling (`A4-A6`).

## Scope & Phase Boundary
- Parallel branch `codex/selector-v3a` (owned by Gemini V3-A) for Codex review before V3-C integration.
- **No real-data fitting in this phase**: all 9 Paper `build+tune` views (`views_v1`) are exported and verified read-only (raw files remain untracked on disk, never committed to Git); real model fitting in `run_paper_study.py` stays locked (`allow_real_fit: false`) until Codex reviews the entrypoint. Zero test-split access, zero GPU/cloud, zero edits outside `selector_v3a/`.
- Exports `experimental/config/selector_v3a/schema_selector_v3_1.json` and deterministic `fixtures_for_b.jsonl` (empty pools, multiple surface spellings, unmatched incumbents, missing spans) for V3-B.

## Modules
- `contract.py`: `selector_v3_1` join keys, strict validators (duplicates, future starts, wrong pool, non-finite scores, silent inner joins, forbidden test rows, legacy group labels), signal state (`measured` / `abstention` / `unavailable`), B fixtures.
- `proposals.py`: V2 zip/expanded pairings, `rgr_v1`, `rgr_v1_rematch`, identical-proposal `rgr_unlocked_rule`, global `apply_equal_budget_rule`, bipartite assignment with keep option, exact L1-L4 delta labeling keeping unchanged examples.
- `features.py`: Exact V2 58-feature vector (`22 base + 19 path + 17 span`), monotonic constraints, schema/matrix SHA-256 hashes, full integrity audit.
- `weights.py`: `A1` paper-equal weighting, `A2` class weighting keeping unchanged strictly positive, `A3` build-only OOF hard-example mining, `A4-A6` pooled paper weights with Kish effective N, block-grouped folds, leave-one-model-out masks.
- `objectives.py`: Separated `delta_m`, `delta_recall`, and 3-class objectives accepting `sample_weight` with fit/predict feature-schema hash enforcement.
- `evaluation.py`: Cached L1-L4 scoring, strict length/order/key checks in `score_policy_fast` and `paired_contrast`, all 13 individual citation bins plus `high_cit_gt512`, `high_cit_gt1024`, `cold_le32`, `greedy_perfect_only`, paired block bootstrap, independent total verification.
- `views.py`: Pinned 9-cell Paper A catalog (`qwen3-32b`, `qwen2.5-72b`, `llama-3.3-70b` x `K=8,16,32`), empirical per-model semicolon token verifier (`verify_semicolon_token_id`, no hardcoded `26`), span alignment requiring explicit `semi_token_id` and emitting `span_len`, `support_starts`, and `signal_state`, future-start guard, read-only `dry_run_paper_cell`, `A4/A5/A6` view selectors with LOMO holdout.
- `export/` (`exporter.py`, `verify.py`): Streaming atomic Paper `build+tune` exporter writing label-separated `items_enriched.jsonl.gz`, `gold_and_meta.jsonl.gz`, `candidates.jsonl.gz`, `pairs.jsonl.gz`, `manifest.json`, `schema.json`, and `COMPLETE.json` under `experimental/data/inputs/selector_v3a/views_v1/<model>_k<k>/` (untracked on disk; metadata recorded in tracked run cards), plus SHA-256 / split / V2-overlap parity verifier.
- `study/` (`judge.py`, `runner.py`): Unified CPU Paper study entrypoint enforcing `allow_real_fit: false` lock and `fixture_mode` real-data isolation; runs (1) 9-view joint training evaluated on all 9 tune views, (2) full-K model-level LOMO evaluated on all 3 K views per target, (3) serializable `FrozenJudge` round-trip (`*_judge.pt`, gitignored) with zero refitting, `A0-A3` controls, `A4`, and equal-budget rule controls.
- `pipeline.py`: End-to-end synthetic CPU smoke runner enforcing `fixture_mode: true`, unconfounded A2/A3 controls, true per-model LOMO evaluation on A5/A6, and gitignored CSV run metadata (`folds.csv`, `feature_manifest.csv`, `slice_summary.csv`) alongside compact `run.json["feature_manifest"]`.

## How to Run
```bash
PYTHONPATH=src:core/src:experimental/src .venv/bin/python -m pytest -q experimental/tests/selector_v3a/
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/export_fixtures.py
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/verify_v2_parity.py
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/dry_run_views.py
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/run_smoke.py --exp experimental/config/selector_v3a/smoke_v3a.yaml --tag fixture-smoke-v3
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/export_views.py --exp experimental/config/selector_v3a/export_views_v1.yaml --source-data <starts_choice_data> --split-manifest <citation_502030_v1.csv> --cells all9 --run-tag paper-views-v1-all9
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/run_paper_study.py --exp experimental/config/selector_v3a/study_v3a_fixture_entry.yaml --tag entrypoint-fixture-v1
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
- **Real Paper `build+tune` `views_v1` Export (9/9 cells COMPLETE, raw untracked, zero fitting, zero test)**: `experimental/data/runs/selector_v3a/2026-12-18_paper-all_paper-views-v1-all9/` (commit `3222c96c`, `code_warning: null`, `all_complete: true`, `zero_test_leaked: true`). Priority-3 interim card `2026-12-18_paper-all_paper-views-v1-priority3/` is preserved (had `code_warning` due to concurrent Stage 4 edits; superseded cleanly by `all9`).
  - Exported locally under `experimental/data/inputs/selector_v3a/views_v1/<model>_k<k>/` (`items_enriched.jsonl.gz`, `gold_and_meta.jsonl.gz`, `candidates.jsonl.gz`, `pairs.jsonl.gz`, `manifest.json`, `schema.json`, `COMPLETE.json`). Each cell holds exact `6,375` papers (`4,554` build + `1,821` tune, `2,733` test skipped, empirical `semi_token_id=26`, `source_hashes["aggregate"] == source_sha256`).
  - **5/5 V2 overlap parity checks `PASS` with `max_abs_diff == 0.0`** (`13,659` paper-view rows, `1,281,887` options checked across `qwen3-32b` K8/16/32, `qwen2.5-72b` K32, `llama-3.3-70b` K32).
  - **Live sibling `selector-v3b` ingestion check on real Priority-3 exports** (first 50 items per cell, read-only): `qwen2.5-72b_k8` (`1,795` cands, `span_len` `1,790/1,795`), `qwen2.5-72b_k16` (`3,136` cands, `span_len` `3,126/3,136`), and `llama-3.3-70b_k8` (`1,897` cands, `span_len` `1,862/1,897`) all passed `a_records.items_from_a_items`, `adapter.item_from_v2_bundle`, and `signals.pair_matrix` with `0` contract errors, `0` missing starts, and `0` missing path signals.
- **Unified Paper Study Entrypoint Fixture Check (`entrypoint-fixture-v1`)**: `experimental/data/runs/selector_v3a/2026-12-18_paper-all9_entrypoint-fixture-v1/` (commit `553a56e2`, `code_warning: null`, `is_smoke: true`, `82` policies, `984` `per_paper.jsonl.gz` rows, `0` summary/per-paper mismatches, `4` gitignored serialized frozen judges `*_judge.pt`, `joint_views_evaluated: 9`, `lomo_views_per_model: 3`, equal-budget rule matched on all 9 views).
  - Pre-training review fixes (`553a56e2`): strict count/finiteness/pair-key validation in `apply_bipartite_utility` and `apply_bipartite_outputs` (no silent `zip` truncation or Greedy fallback); `label_pair_outcomes` aligned with `_apply_chosen_swaps` reparse fallback; `estimator="ridge"` uses fixed `alpha` or author-block grouped CV with in-fold `StandardScaler` (`ridge_alpha_mode: block_cv`; `a6_joint_all9` selected `alpha=100.0`, `a6_lomo_*` selected `alpha=10.0`). `RidgeCV` is restricted solely to `ridge_cv_legacy_v2`.
  - **Empirical single-pair reparse-fallback audit across all 9 real `views_v1` cells (read-only)**: `2,077,334` single-pair swaps across `9 x 6,375` papers yielded **`0` fallbacks (`0.0000%`)** and **`0` nonzero raw `delta_m` discrepancies**.
- **Note**: Real-data model fitting remains locked (`allow_real_fit: false` in `study_v3a_paper.yaml`) until Codex reviews the entrypoint. Test-split evaluation and GPU/cloud runs remain disabled.
