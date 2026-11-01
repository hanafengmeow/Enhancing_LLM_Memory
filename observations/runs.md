# Runs: run-level facts that bear on design

Batching effects, speed, memory, reproducibility. Format and rules: [README.md](README.md).

### 2026-11-01 h200-sampling-speed-t13
- What was seen: on one H200 (partition gpu-short, 2-hour tasks that each end at the limit), sampling at batch 128 and up to 96 new tokens wrote 83,136 and 83,200 answers per 2-hour task in shards 1 and 4 (7,200 s / 83,136 = 0.087 s per answer, the model load included), 76,288 in shard 3 (its second task's model load took 18 min, the others 1-3 min) and 56,320 in shard 2 (0.128 s per answer; about 440 batches a task against shard 1's 650) with answers of the same length (mean row 980 vs 1,004 characters).
- Data: the four shard folders gen_select/data/runs/sample/2026-10-29_qwen3-32b_t13-nocut-n100.shard<K>of4 in the Explorer clone (rows counted 2026-10-31), task times from sacct; docs/runs/gpu_log.md row of jobs 11483950-53; Qwen3-32B; temperature 1.3, no top-p / top-k cut, 9,108 papers, 100 answers each.
- Reproduce: count the rows of each shard's answers file after its two wave-1 tasks; divide 2 x 7,200 s by them.
- Checked: recomputed by gpu-jobs (row counts in the clone, sacct start and end times).
- Not measured: which of shard 2's two tasks was slow (rows and logs carry no time stamps); the speed without the model load; other batch sizes or answer lengths on the H200.
- Tags: speed, H200, sampling, batch 128, temperature 1.3
- See also: runs.md batching-changes-text

### 2026-10-15 batching-changes-text
- What was seen: answering the same 400 papers batched and one at a time changes the text of 45.5% of greedy answers and M of 2 of the 400.
- Data: open_results_noise.jsonl of data/runs/filter/2026-10-15_qwen3-32b_v3-measure-a100; Qwen3-32B, A100.
- Reproduce: the column changed and the recall level of both texts.
- Checked: read in HANDOFF.md and docs/discussions/analysis/README.md C3, not recomputed.
- Not measured: the same on the H200.
- Tags: batching, reproducibility
- See also: -
