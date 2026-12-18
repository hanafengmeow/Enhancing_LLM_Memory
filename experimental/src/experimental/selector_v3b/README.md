# selector_v3b

Feature engineering for the learned answer selector (V3-B). The assignment is the section "Claude: V3-B feature
engineering" of `docs/discussions/codex/design/2026-12-18_selector_v3_inputs.md` (main 11a9af94); the roadmap is
`2026-12-18_codex_selector_roadmap.md` in the same folder. Branch `codex/selector-v3b`; Codex reviews it before V3-C.

## Question

With the V2 reference frozen (its pairs, its matching, its objective, its split and its edit budget), which signals
that exist at inference time, which votes of the comparative recognition (B) and which historical rule decisions are
worth giving to the selector as features, and do they reach the estimator exactly as computed?

This phase builds and tests the feature code on CPU fixtures only. It fits no model on real data, scores no target,
reads no test paper, and writes nothing outside its own four folders.

## Stages

| Stage | What | Module |
|---|---|---|
| contract | the `selector_v3_1` key, items and pairs, forbidden feature names, counted joins and filters | `contract.py` |
| adapter | a V2 input bundle row to an item; the split decides the part; labels and citation stay outside | `adapter.py` |
| sources | the settings, the pinned inventories, complete and unavailable recognition cells | `sources.py` |

The stages B0 to B3 are added below as they are written.

## Inputs

Read-only, named by root and relative path and pinned by bytes and sha256 in
`experimental/config/selector_v3b/selector_v3_evidence.csv` (a copy of the design note's file index):

- root `worktrees` (the folder that holds this worktree): the split
  `selector-signals/experimental/config/citation_502030_v1.csv` (4,554 build, 1,821 tune, 2,733 test), the V2 source
  and its five input bundles under `carbon-selector/` at 03b71c73.
- root `inventory` (outside the repository; `SELECTOR_V3_INVENTORY`): the three complete Paper B cells and the
  historical analysis tables.

These sources are not copied into `experimental/data/inputs/`: the design note pins them where they are, the bundles
hold the true authors, and raw rows are not to be published. This departs from experimental/README.md's rule that
inputs are copies; the departure is the design note's.

## How to run

    PYTHONPATH=core/src:experimental/src .venv/bin/python -m pytest -q experimental/tests/selector_v3b

## Runs

None yet.

## State

2026-12-18: contract, adapter and sources written and tested on synthetic fixtures (`fixtures.py`).
