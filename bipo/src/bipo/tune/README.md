# tune: answers with the trained vector pushed in, against the baseline and random directions

For every tune paper of split v3 the open question is answered (greedy, as Step 1) under each setting: the unpushed
baseline; the train run's vector of each compared epoch at each strength; and, per strength, random directions of the
same length (the same seeds and generator as CAA's controls). The push is added at every position of the layer, as the
vector was trained. Then a CPU summary compares every pushed setting with the baseline on the same papers.

The step answers on either part of the split, as CAA's steer stage does (experiment key `part`). `part: tune` compares
settings. `part: test` confirms one on the test papers: exactly one epoch and one strength, every paper, no `--limit`,
and the same vector at the same strength is answered once (`pipeline.check_test_part`: a complete run of another name
that holds the setting refuses the run; the same command again resumes or does nothing). Worked example:
`tune_test_verbatim_L24.yaml` answers 3,829 test papers under the baseline, the epoch-20 vector at strength 1 and 20
random directions (84,238 answers); a second file naming the same train run, epoch and strength under another tag is refused.

| File | What |
|---|---|
| `settings.py` | the plan of settings and each one's push: a unit direction and a length = strength x the reference epoch vector's length (shared by every setting of a strength) |
| `answers.py` | one setting's answers on a batch of papers, each scored by the metric panel |
| `pipeline.py` | `run_tune` (the answers run: resumable by batch, `--shard K/N`), `merge_tune` (the shards into one run), `summarize_tune` (the summary run) |
| `summary.py` | per pushed setting and group: effects against the baseline with author-block intervals and test, rescued and lost papers, the controls that reach a vector's effect |
| `results.py` | the files and every column (`ANSWER_COLUMNS`, `SUMMARY_COLUMNS`), the loaders, the READMEs |

Reads: the experiment file; `data/inputs/<papers>` (a copy of CAA-2's pairs run on the experiment's part: question, true
authors, group, author block, part); `data/inputs/<split>` (a copy of the split's table: each paper's part); the train
run (`train/<run>`) through `train/results.py`.
Writes: `data/runs/tune/<date>_<model>_<tag>/answers.jsonl` (shards: `<tag>.shard<K>of<N>/`), and
`data/runs/tune/<date>_<model>_<tag>-summary/summary.csv`.

Cut, resumed or sharded (as gen_select's answer runs, shared_core.common.answer_runs): a batch is one setting on a fixed
group of papers; a batch a killed task left half-written is removed and answered again; a resumed run on any card writes
the rows an uninterrupted one would (greedy); every shard answers the baseline and every setting for its own papers in
one job with the same batches, so each comparison stays within a job.

## Metrics

Every column is defined in `results.py`. The summary's main ones:

| Column | Meaning |
|---|---|
| effect_m, ci_low_m, ci_high_m, p_m | mean per-paper M pushed minus unpushed; percentile interval and sign-flip test over author blocks (core base.yaml `evaluate`, CAA's values) |
| rescued, lost, rescued_l1..l4 | papers going from M 0 to above 0 and the reverse; the rescued by their best match level |
| controls_above | for a vector: how many random directions of the same strength and group reach its effect_m |

Refusals: a key missing or unknown in the experiment file; a paper whose part in the file or in the split is not the
experiment's; on the test part more than one epoch or strength, a group list, a `--limit`, a papers file without every
test paper of the split, or a setting a complete test run already holds; an epoch the train run did not save; a train run not complete
or of another model; a paper row without a needed field, a paper twice, a group the file lacks; rows in the file that are
not in the plan (another paper list or batch size); a summary of a shard or of a run not complete.
