# 2026-12-17_qwen3-32b_binary-k32-v1-select-v1

starts_choice, the select step (CPU): every pool spelling whose recognition score is >= tau is the answer. tau maximises the true names named subject to no more made-up names than the greedy answer, fitted on the tune part only (out of fold over author blocks, then refitted on all of tune and frozen for build and test).

- status: complete; model: qwen3-32b; method: binary; K: 32
- scores: ['recognize/2026-12-17_qwen3-32b_binary-k32-v1-s1of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s2of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s3of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s4of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s5of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s6of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s7of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s8of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s9of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s10of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s11of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s12of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s13of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s14of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s15of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s16of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s17of18', 'recognize/2026-12-17_qwen3-32b_binary-k32-v1-s18of18']; pool: people/2026-12-09_qwen3-32b_starts-all-v3c
- greedy answer (the budget): inputs
- folds: 5 (seed 42); tau frozen: 5.0000002342276275; per fold: [5.249999818392098, 5.0000002342276275, 5.000000195112079, 5.000000195112079, 5.2499999376013875]
- pools whose joined spellings read as another number of names than options (recorded, not refused): []
- written: {'papers': 9108, 'selected': 44007, 'changed': 0, 'empty_pools': 0}
- experiment file: starts_choice/config/experiments/select_v1.yaml; code commit: e8ee33ad24b2e4f6f0772eebd8bff0ca2abf7418

## Columns

`predictions.jsonl`, one row per paper:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `part` | its part of split v3 (build, tune, test) |
| `block_id` | its author block (the unit the tune folds keep whole) |
| `fold` | tune: the fold it was held out in (its tau was fitted on the other folds); build and test: null |
| `tau` | the threshold applied: tune, its fold's out-of-fold tau; build and test, the tau refitted on all of tune and frozen; null: select nobody |
| `n_options` | the options of its pool (people run; 0: a confirmed empty pool) |
| `selected` | the option numbers with score >= tau (scheme B: and at least one vote), ascending |
| `names` | the selected spellings as the pool shows them, in the same order |
| `text` | the answer: the names joined by '; ' (the empty answer when nothing is selected) |
| `changed` | the names the core's reader reads with another text: [{paper_id, candidate, raw, read}] (a final apostrophe on the last name, a reversed 'Surname, Given'); recorded, never refused |
