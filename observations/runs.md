# Runs: run-level facts that bear on design

Batching effects, speed, memory, reproducibility. Format and rules: [README.md](README.md).

### 2026-10-15 batching-changes-text
- What was seen: answering the same 400 papers batched and one at a time changes the text of 45.5% of greedy answers and M of 2 of the 400.
- Data: open_results_noise.jsonl of data/runs/filter/2026-10-15_qwen3-32b_v3-measure-a100; Qwen3-32B, A100.
- Reproduce: the column changed and the recall level of both texts.
- Checked: read in HANDOFF.md and docs/discussions/analysis/README.md C3, not recomputed.
- Not measured: the same on the H200.
- Tags: batching, reproducibility
- See also: -
