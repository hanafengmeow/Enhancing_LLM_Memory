# 2026-12-18_qwen3-32b_smoke-r2

selector_v3b: the CPU check of the feature code on a small sample of real rows. Nothing was fitted, nothing was scored against the true authors, no test paper was read; the files hold counts only.

- sample: the first 200 papers of the bundle qwen3-32b_k8 and of shard 1 of the B cell {'model': 'llama-3.3-70b', 'k': 8}
- written: {"papers": 200, "papers_with_pairs": 173, "pairs": 4754, "v2_source": "V2 source at 03b71c73"}
- code commit: cc28d79db61077cb037eba1081804f965f01dd21

## Files

| File | Holds |
|---|---|
| `v2_parity.csv` | the pinned copy of the V2 reference against the V2 source, per feature set: pairs and columns compared, whether the pair lists and the names are identical, the cells that differ and the largest absolute difference |
| `ledger.csv` | one row per column: stage (v2, b1, b3), group, present, computed, n_rows, n_missing, missing_rate, n_zero_filled (cells where V2 wrote 0 for an unavailable signal), variance, constant, status (fitted or dropped) and the reason |
| `field_availability.csv` | per raw candidate field: candidates in the sample, how many hold a value, the rate, the state |
| `b2_audit.csv` | one row per count of the B sample (measure, value): papers, windows, each window status, repeated and unmatched fields, short and empty pools, candidates by state, mean vote rate |
| `filters.csv` | every filter: step, reason, rows in, rows out, rows dropped |
