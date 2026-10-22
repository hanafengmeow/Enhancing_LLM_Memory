# Run sheet: the full design on the Explorer cluster

What is submitted, in order, for docs/experiment_design.md (the design; this file says how it runs). Every GPU job
gets a row in docs/runs/gpu_log.md when it is submitted and when it ends; after every job, the run is checked in
three places (the cluster's clone, GitHub, the laptop) before the next one is submitted (data.md). Every command is
shown to the user before it is submitted. Updated 2026-10-18.

## 1. gap (Step 3.5): done 2026-10-18 (gap/2026-10-18_qwen3-32b_v3-candidates)

| | |
|---|---|
| Jobs | 11183261, 11183262, 11183264, 11183265 (4 shards, A100, 8 h each) + merge 11183266 (CPU) |
| Command | `scripts/cluster/submit.sh --gpu a100 --shards 4 --hours 8 --mail --name gap-v3 scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml` |
| Output | data/runs/gap/2026-10-18_qwen3-32b_v3-candidates/ (`candidate_logp.jsonl` stays in the clone if over 95 MB: not_in_git.txt) |
| Check | run.json `status: complete`, the expected rows (`expected` vs `requests`), the per-bin table in its README; a shard over 8 hours fails: submit that shard again (same command with `--shard K/4` through submit.sh without `--shards`) |

## 2. label with the margins (CPU, on the cluster: candidate_logp.jsonl is there): done (label/2026-10-18_qwen3-32b_v3)

```bash
scripts/cluster/submit.sh --gpu none --hours 2 --mem 32G --name label-v3 scripts/label/make.py --filter-run filter/2026-10-15_qwen3-32b_v3-measure-a100 --gap-run gap/2026-10-18_qwen3-32b_v3-candidates --tag v3
```

Check: the groups are the pilot label run's (recalled 214, known 5,680, notsure 994, unknown 2,220: the rules did not
change; only `margin_*` columns are new), `checks.gap_coverage`, `checks_passed` true (the floor check fails as
before: 38.6% in bin 0-2, which the split overrides, recorded).

## 3. split v3 (laptop, after the label run is on GitHub): done (data/splits/v3)

```bash
.venv/bin/python scripts/split/make.py --name v3 --label-run label/<date>_qwen3-32b_v3 --allow-failed-floor-check
```

Check (card.json): `fractions` = base.yaml split.group_fractions; `n_no_part` = {}; `counts` near build 3,440 /
tune 1,830 / test 3,830 (estimate); `fractions_achieved` near the shares per bin; commit and push the split.

## 4. vectors (Step 4): done (vectors/caa/2026-10-18_qwen3-32b_full_knr, _kn, _k; knr with --mem 96G)

| Run | Where | Command |
|---|---|---|
| known + notsure + recalled (the differences, once) | GPU (A100) | `scripts/cluster/submit.sh --gpu a100 --chain 2 --mail --name vectors-full-knr scripts/vectors/build.py --exp config/experiments/vectors_full_knr.yaml` |
| known + notsure | CPU on the cluster (reads the first run's differences) | write the first run's id into `diffs_run` of config/experiments/vectors_full_kn.yaml, then `scripts/cluster/submit.sh --gpu none --hours 2 --mem 32G --name vectors-full-kn scripts/vectors/build.py --exp config/experiments/vectors_full_kn.yaml` |
| known | CPU on the cluster | the same with vectors_full_k.yaml |

Check: `n_papers` (build papers with false lists), `settings.groups`, `settings.checks` false, 4 aggregations + 10
shuffled in manifest.csv, `diffs_run` of the two CPU runs.

## 4b. vectors, second build (wmean taus up to 16; user, 2026-10-18)

The same three combinations from the knr run's differences, CPU only, one after the other (two jobs of ours on one
node kill each other): `scripts/cluster/submit.sh --gpu none --hours 2 --mem 32G --name vectors-full2-<c>
scripts/vectors/build.py --exp config/experiments/vectors_full2_<c>.yaml` for c = knr, kn, k. Check: mean, median, pca
and the shuffled controls equal the first build's byte for byte; wmean's tau and effective papers in run.json.

## 5. steering on tune (Step 5), first known + notsure + recalled

```bash
scripts/cluster/submit.sh --gpu a100 --shards 4 --chain 2 --mail --name steer-full2-knr scripts/steer/run.py --exp config/experiments/steer_full.yaml --vectors-runs vectors/caa/2026-10-18_qwen3-32b_full2_knr --tag full2_knr
```

4 random directions + 1 shuffled per cell, batch 128, cell by cell (user, 2026-10-18): about 6.33 million answers,
about 420 GPU hours at the 0.24 s per answer measured at batch 64 on an A100 (batch 128 should be faster):
partition gpu gives a user 4 GPUs at once and takes 8 submitted jobs (QOS gpu, checked 2026-10-18), so at that speed
about 4.4 days a source. On the A100 80GB for the whole run (user, 2026-10-18: the H200 queue put the shards about 2 days out, the A100 about 8 h; one card type: a paper's pushed and unpushed answers come from
the same kind of card). Each submission is 4 single-GPU shard jobs x a chain of 2 tasks, the 8 submitted jobs
partition gpu takes (its QOS allows 1 GPU per job, so `--pack` cannot run there; two shards on one node may kill each
other when one ends, docs/cluster_explorer.md d: a chain's next task resumes; accepted, user 2026-10-18); the same command is submitted again when they end (the shards resume; the merge of an earlier
submission refuses while a shard is not complete, the last one merges). A shard ends without summaries (the
merge computes them on every paper) and a task with nothing left loads no model. A complete shard compresses its answers
(answers.jsonl.gz, about 0.3 GB a shard); the merged run's answers stay in the clone (about 1.1 GB compressed), the
summaries go to git. Check after the first task of each shard: its log's speed (answers per hour) and memory, and that
the rows are being written; then once a day: the tasks done per shard.

## 6. reading the results

The summaries of the merged run (summary_answers.csv, summary_answers_by_group.csv, cut_off_by_team_size.csv); the
choice on tune is made with the user then; the test run names that one setting in its grid.settings (experiment_design.md
steps 6 and 7; no prereg.md since 2026-10-22).
