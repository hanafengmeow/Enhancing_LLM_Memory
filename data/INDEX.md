# Index of runs

One row per run, oldest first. The run folder holds `run.json` (all settings) and a
`README.md` that explains every file and column. Rebuilt in full from the run.json files
by `src/elm/common/index.py` whenever a run card is written; never edit it by hand.
A run folder without a link is not in git: a run is committed only once it is complete,
so it is still being written or waits in the clone that wrote it. A stage run in shards
(`--shard K/N`, common/shards.py) shows each shard as `<stage>, shard K of N` (raw data, never an
upstream) and the merged run as `<stage>, merged from N shards`.

| Date | Stage | Run folder | Model | Papers | Result in one line |
|------|-------|------------|-------|--------|--------------------|
| 2026-10-05 | filter | [2026-10-05_qwen3-14b_smoke20](runs/filter/2026-10-05_qwen3-14b_smoke20/) | qwen/qwen3-14b | 20 | open perfect 5.0%; random_field both-right 65%; no_title control not run; knows-but-can't-say 11 (plain rule) / not measured (strict rule) |
| 2026-10-05 | filter | [2026-10-05_qwen3-32b_full](runs/filter/2026-10-05_qwen3-32b_full/) | qwen/qwen3-32b | 9108 | open perfect 1.4%; random_field both-right 69%; no_title control 36%; knows-but-can't-say 6,040 (plain rule) / 3,341 (strict rule) |
| 2026-10-05 | filter | [2026-10-05_qwen3-8b_smoke20](runs/filter/2026-10-05_qwen3-8b_smoke20/) | qwen/qwen3-8b | 15 | open perfect 0.0%; random_field both-right 69%; no_title control not run; knows-but-can't-say 8 (plain rule) / not measured (strict rule) |
| 2026-10-15 | analysis | [2026-10-15_qwen3-32b_v3-step1](runs/analysis/2026-10-15_qwen3-32b_v3-step1/) | Qwen/Qwen3-32B |  | 13 entries (A1, A2, B1, B2, B3, B4, C1, C2, C3, D1, D2, D3, D4), 0 skipped |
| 2026-10-15 | filter | [2026-10-15_qwen3-32b_v3-measure-a100](runs/filter/2026-10-15_qwen3-32b_v3-measure-a100/) | Qwen/Qwen3-32B | 9108 | open exact 1.4%, mean HR2 0.97, FA@1 3.4%; team: all 4 orders right for 53.2% (mean letter mass 1.00); team_b: all 4 orders right for 57.6% (mean letter mass 1.00); noise changed 45.5% of 400 |
| 2026-10-15 | label | [2026-10-15_qwen3-32b_v3_pilot](runs/label/2026-10-15_qwen3-32b_v3_pilot/) | Qwen/Qwen3-32B | 9108 | 9108 papers: guard 214, target 5680, control 2220, excluded 994 (4826 strong, 0 incomplete); floor bin 0-2 pass rate 38.6% -> even the tightened labels exceed it (the split refuses both group columns unless --allow-failed-floor-check); guard pass rate 98.1%; low-mass orders 0.0%; checks passed; second draw: pass label agrees 83.6% of 500 |
| 2026-10-15 | steer | [2026-10-15_qwen3-32b_v3_pilot_b](runs/steer/2026-10-15_qwen3-32b_v3_pilot_b/) | Qwen/Qwen3-32B | 70 | answers: 48 settings on 70 papers (40 targets); best by info on targets: real-c1-median-L32-a0.08723-p1gen-plus effect +0.000, z in cell 0.45, control-paper z nan; 18 kept (top); 18 settings tried |
| 2026-10-15 | steer | [2026-10-15_qwen3-32b_v3_pilot_c_low](runs/steer/2026-10-15_qwen3-32b_v3_pilot_c_low/) | Qwen/Qwen3-32B | 70 | answers: 48 settings on 70 papers (40 targets); best by info on targets: real-c1-mean-L24-a0.05879-p1gen-plus effect +0.000, z in cell 0.45, control-paper z nan; 18 kept (top); 18 settings tried |
| 2026-10-15 | vectors | 2026-10-15_qwen3-32b_v3_pilot_a (not in git; status started) | Qwen/Qwen3-32B |  | (not summarised yet) |
| 2026-10-15 | vectors | [2026-10-15_qwen3-32b_v3_pilot_b](runs/vectors/caa/2026-10-15_qwen3-32b_v3_pilot_b/) | Qwen/Qwen3-32B | 2327 | method c1: 3 aggregations + 10 shuffled from 2327 of 2328 build papers (targets under `group_tight` in bins all of the build part; 1 without false lists, 0 with a list from the build + tune pool; false lists drawn from the build part only; leakage share of the build texts over the 5274 tune + test papers 0.242); mean natural norm 150.90. Split-half cosine of the mean vector: real 0.65, shuffled -0.08. |
| 2026-10-15 | vectors | [2026-10-15_qwen3-32b_v3_pilot_c_low](runs/vectors/caa/2026-10-15_qwen3-32b_v3_pilot_c_low/) | Qwen/Qwen3-32B | 642 | method c1: 3 aggregations + 10 shuffled from 642 of 642 build papers (targets under `group_tight` in bins 0-2,3-4,5-8,9-16,17-32 of the build part; 0 without false lists, 0 with a list from the build + tune pool; false lists drawn from the build part only; leakage share of the build texts over the 5274 tune + test papers 0.119); mean natural norm 113.04. Split-half cosine of the mean vector: real 0.52, shuffled 0.01. |
| 2026-10-15 | vectors | 2026-10-15_qwen3-32b_v3_pilot_c_mid (not in git; status started) | Qwen/Qwen3-32B |  | (not summarised yet) |
