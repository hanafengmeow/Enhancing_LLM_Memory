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
- `evaluation.py`: Cached L1-L4 scoring, citation slices (`high_cit_gt512`, `cold_le32`, `greedy_perfect_only`), paired block bootstrap, independent total verification.
- `views.py`: Pinned 9-cell Paper A catalog (`qwen3-32b`, `qwen2.5-72b`, `llama-3.3-70b` x `K=8,16,32`), span alignment (`SEMI_TOKEN_ID = 26`), future-start guard, `A4/A5/A6` view selectors with LOMO holdout.
- `pipeline.py`: End-to-end synthetic CPU smoke runner enforcing `fixture_mode: true`.

## How to Run
```bash
PYTHONPATH=src:core/src:experimental/src .venv/bin/python -m pytest -q experimental/tests/selector_v3a/
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/export_fixtures.py
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/verify_v2_parity.py
PYTHONPATH=src:core/src:experimental/src .venv/bin/python experimental/scripts/selector_v3a/run_smoke.py --exp experimental/config/selector_v3a/smoke_v3a.yaml --tag fixture-smoke-v1
```

## Status & Verified Checks
- **A0 V2 Read-Only Parity (`verify_v2_parity.py`, no model fitting)**: **PASS**
  - `4,554` build papers -> `121,179` unlocked pairs (`pos_dm=2,985`, `zero_dm=116,196`, `neg_dm=1,998`), exact match to V2 `events.csv`.
  - `200` build papers / `5,469` pairs x `58` features (`schema_hash=551cc73d33f31f5b8833bf9366ad1092df40a46c568b9ce1f06882523933fb80`): `max_abs_diff_vs_v2 == 0.0`.
- **Clean CPU Fixture Smoke Run**: `experimental/data/runs/selector_v3a/2026-12-18_qwen3-32b_fixture-smoke-v2/` (commit `e53d78c7`, `code_warning: null`, `is_smoke: true`, `18` policies, `288` verified `per_paper.jsonl.gz` rows, `48` synthetic papers, `tau=0.0` vs `-0.005` evaluated separately, `A0-A6` + `rgr_v1`/`rgr_v1_rematch`/`rgr_unlocked_rule`).
- **Contract & Fixtures for V3-B**:
  - `experimental/config/selector_v3a/schema_selector_v3_1.json`
  - `experimental/config/selector_v3a/fixtures_for_b.jsonl` (5 deterministic edge cases: normal multi-author, empty pool, multiple spellings, unmatched incumbent, missing span).
- **Note**: Real-data training, test-split evaluation, and GPU/cloud runs remain disabled (`fixture_mode: true` guard) until Codex reviews and approves V3-C integration.
