# 2026-11-04_qwen3-32b_temperature-sweep

gen-select Step 4, the sampling statistics (gen_select/docs/designdoc.md): every answer scored with the prior work's metrics, then per paper (a) the mean per answer, (b) the pooled list of k answers, (c) the best of k answers; means over papers per citation bin and group with bootstrap intervals. CPU only.

- status: complete; settings: greedy + ['sample/2026-10-29_qwen3-32b_t07-nocut-n100', 'sample/2026-10-28_qwen3-32b_t10-nocut', 'sample/2026-10-29_qwen3-32b_t13-nocut-n100', 'sample/2026-10-29_qwen3-32b_t16-nocut-n100']
- k: [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]; orders per paper: 20 (seed 1); bootstrap: 2000 resamples of the papers, level 0.95; groups: {'cold': ['0-2', '3-4', '5-8', '9-16', '17-32'], 'mid': ['33-64', '65-128', '129-256', '257-512'], 'hot': ['513-1024', '1025-2048', '2049-4096', '4097+']}
- pooled and best at k: averaged over n_orders orders of the paper's n answers (order 0 = sample order, the others random permutations seeded by seed and the paper id), each taking its first k
- pooled list of k answers: people = distinct people written (rule A over these k answers only, in the order taken); M = true authors named by at least one answer; U = true authors - M; H = people none of whose spellings in the k answers matched a true author; n_names = people
- best of k answers, the maximum-M oracle: the most true authors (M), a tie to the fewest made-up names (H), then the earliest
- way answer: (a) the mean over the paper's answers of each answer's value
- way pooled: (b) the k answers' names as one deduplicated list
- way best: (c) the maximum-M oracle: the one answer of the k with the most true authors (needs the answer key)
- experiment file: gen_select/config/experiments/evaluate_temperature_sweep.yaml; code commit: fbeac6f8a61dbb333666df6c586ee61144f83ccf

## `paper_values.csv.gz`

| Column | Meaning |
|---|---|
| setting | 'greedy' (the Step 1 greedy answer) or the sample run's temperature, 'T=<t>' |
| temperature | the sampling temperature (0 for greedy) |
| sample_run | the sample run the answers come from (empty for greedy) |
| way | answer, pooled or best (WAYS; greedy: answer only) |
| k | answers per paper the value is over (pooled, best); empty for answer |
| paper_id | the paper (papers_9108.csv) |
| citation_bin | the paper's citation bin (the prior work's 13 bins) |
| n_names | names written (a: the panel's count per answer; pooled: distinct people) |
| m | M, true authors named (matched by the prior work's matcher at level 1-4) |
| h | H, made-up names (pooled: people none of whose spellings matched a true author) |
| u | U, true authors not named |
| hr2 | HR2 = (H + U) / (M + H + U), the prior work's main rate, 1 minus the Jaccard similarity (0 = perfect) |
| hr4 | HR4 = H / (M + H), the share of the names written that are made up (no value for a list with no name) |
| hr5 | HR5 = U / (M + U), the share of the true authors not named |
| perfect | 1 when H = 0 and U = 0 (every true author named, nothing made up), else 0 |
| named_any | 1 when M > 0 (at least one true author named), else 0 |

## `summary.csv`

| Column | Meaning |
|---|---|
| setting | 'greedy' (the Step 1 greedy answer) or the sample run's temperature, 'T=<t>' |
| temperature | the sampling temperature (0 for greedy) |
| way | answer, pooled or best (WAYS; greedy: answer only) |
| k | answers per paper the value is over (pooled, best); empty for answer |
| group | 'all', a group of bins (settings.groups: cold, mid, hot) or one citation bin |
| metric | a column of METRIC_COLUMNS |
| n_papers | papers with a value (HR4: papers whose list names somebody) |
| mean | the mean over those papers of the paper-level value (every paper weighs the same, as in the prior work) |
| ci_low | the lower end of the percentile bootstrap interval of the mean (papers resampled; settings.ci_level) |
| ci_high | the upper end of that interval |

## `contrasts.csv`

| Column | Meaning |
|---|---|
| setting | 'greedy' (the Step 1 greedy answer) or the sample run's temperature, 'T=<t>' |
| temperature | the sampling temperature (0 for greedy) |
| way | answer, pooled or best (WAYS; greedy: answer only) |
| k | answers per paper the value is over (pooled, best); empty for answer |
| group | 'all', a group of bins (settings.groups: cold, mid, hot) or one citation bin |
| metric | a column of METRIC_COLUMNS |
| n_papers | papers with a value in both the setting and greedy |
| mean | the mean over those papers of (the paper's value in the setting - its greedy value): positive = higher than greedy |
| ci_low | the lower end of the paired percentile bootstrap interval of that mean (the same resampled papers for both; pointwise, not joint over rows) |
| ci_high | the upper end of that interval |

## `found.csv`

| Column | Meaning |
|---|---|
| setting | 'greedy' (the Step 1 greedy answer) or the sample run's temperature, 'T=<t>' |
| temperature | the sampling temperature (0 for greedy) |
| k | answers per paper the value is over (pooled, best); empty for answer |
| group | 'all', a group of bins (settings.groups: cold, mid, hot) or one citation bin |
| n_papers | papers of the group whose greedy answer named no true author (greedy M = 0) |
| share | the mean over those papers of the chance that at least one of k sampled answers names a true author (pooled named_any) |
| ci_low | the lower end of the percentile bootstrap interval of the mean (papers resampled; settings.ci_level) |
| ci_high | the upper end of that interval |

## Code changes accepted

This run was continued across code commits whose differing files can change a run's rows in general; the user accepted each one with `--accept-code-change` (run.json `code_changes_accepted`, the same order):

- 2026-11-04T14:24:19: commit `df278f503` -> `8f989001d`, files `gen_select/src/gen_select/evaluate/scoring.py`; reason: 8f98900: a paired name mapped back to the panel name (the first attempt stopped at T=1.6 with a KeyError); not resumable, so every setting is scored again
