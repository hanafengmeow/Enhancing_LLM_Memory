# 2026-12-18_llama-3.3-70b_binary-k32-v1-select-v1

starts_choice, the select step (CPU): every pool spelling whose recognition score is >= tau is the answer. tau maximises the true names named subject to no more made-up names than the greedy answer, fitted on the tune part only (out of fold over author blocks, then refitted on all of tune and frozen for build and test).

- status: complete; model: llama-3.3-70b; method: binary; K: 32
- scores: ['recognize/2026-12-17_llama-3.3-70b_binary-k32-v1-s1of8', 'recognize/2026-12-17_llama-3.3-70b_binary-k32-v1-s2of8', 'recognize/2026-12-17_llama-3.3-70b_binary-k32-v1-s3of8', 'recognize/2026-12-17_llama-3.3-70b_binary-k32-v1-s4of8', 'recognize/2026-12-17_llama-3.3-70b_binary-k32-v1-s5of8', 'recognize/2026-12-17_llama-3.3-70b_binary-k32-v1-s6of8', 'recognize/2026-12-17_llama-3.3-70b_binary-k32-v1-s7of8', 'recognize/2026-12-17_llama-3.3-70b_binary-k32-v1-s8of8']; pool: people/2026-12-16_llama-3.3-70b_starts-all-v3
- greedy answer (the budget): ['answer/2026-12-16_llama-3.3-70b_starts-all-v3-s1of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s2of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s3of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s4of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s5of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s6of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s7of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s8of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s9of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s10of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s11of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s12of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s13of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s14of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s15of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s16of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s17of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s18of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s19of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s20of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s21of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s22of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s23of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s24of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s25of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s26of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s27of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s28of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s29of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s30of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s31of32', 'answer/2026-12-16_llama-3.3-70b_starts-all-v3-s32of32']
- folds: 5 (seed 42); tau frozen: 12.87500023842199; per fold: [12.87500023842199, 12.87500023842199, 12.750000000004093, 12.87500023842199, 12.87500023842199]
- pools whose joined spellings read as another number of names than options (recorded, not refused): []
- written: {'papers': 9108, 'selected': 45311, 'changed': 0, 'empty_pools': 0}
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
