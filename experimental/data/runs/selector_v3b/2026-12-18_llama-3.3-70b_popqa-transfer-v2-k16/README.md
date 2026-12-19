# 2026-12-18_llama-3.3-70b_popqa-transfer-v2-k16

selector_v3b: PopQA as a frozen-feature transfer task, llama-3.3-70b K16. Every question text is one item; the columns of the V2 reference, B1 and B3 are counted on its pairs. Nothing was fitted, normalised, balanced or tuned on PopQA; no evaluation file was opened; counts only.

- texts 13068, scored questions 14267, pairs 40066
- code commit: 0bf897e9e2a082a6b5d62cfb6e12a024df30dfb2

## Files

| File | Holds |
|---|---|
| `summary.csv` | one row per count (measure, value): texts, scored questions, candidates, A rows, candidates without A or with unknown path signals, where the Greedy answer is, items and pairs |
| `ledger.csv` | one row per column and stage (v2, b1, b3): group, present, computed, n_rows, n_missing, missing_rate, n_zero_filled, variance, constant, status, reason |
