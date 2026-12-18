# 2026-12-18_llama-3.3-70b_b2-real-v1-k8

selector_v3b: the CPU check of B2 on the real pairs of llama-3.3-70b K8: A's exported view joined with the complete B run of the same cell. Nothing was fitted, no file of true authors was opened, no test paper was read; the files hold counts only.

- items 6375, pairs 283379, anomalies 0
- code commit: e40f01d62123a1eb0c1344c00daf0bc065ec3635

## Files

| File | Holds |
|---|---|
| `summary.csv` | one row per count (measure, value): items, pairs by part, items and pairs with and without a vote table, pools that differ, A's pairs against B's own, anomalies |
| `ledger.csv` | one row per column and stage (v2, b1, b2_with, b2_without, b3_with, b3_without): group, present, computed, n_rows, n_missing, missing_rate, n_zero_filled, variance, constant, status, reason |
| `with_without.csv` | one row per B2 and B3 column: rows, missing cells with and without votes, cells that have a value only with votes, only without, and cells whose two values differ |
| `b_audit.csv` | one row per count of the B run (measure, value): papers, windows, each window status, repeated and unmatched fields, short and empty pools, candidates by state |
| `filters.csv` | every filter: step, reason, rows in, rows out, rows dropped |
