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
| 2026-10-15 | filter | [2026-10-15_qwen3-32b_v3-measure-a100](runs/filter/2026-10-15_qwen3-32b_v3-measure-a100/) | Qwen/Qwen3-32B | 9108 | open exact 1.4%, mean HR2 0.97, FA@1 3.4%; team: all 4 orders right for 53.2% (mean letter mass 1.00); team_b: all 4 orders right for 57.6% (mean letter mass 1.00); noise changed 45.5% of 400 |
