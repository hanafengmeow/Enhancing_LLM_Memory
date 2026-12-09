# judge

See the package docstring (`__init__.py`) and `pipeline.py`; the design is popqa/docs/designdoc.md (judge). CPU only.

| File | What |
|---|---|
| `pipeline.py` | `run_judge`: the experiment file, the upstream run, the rows, the run record; `run_export`: a subagent review's batches |
| `results.py` | the file name, every column, the loader a later step uses, the run's README |
| `rules.py` | the rule labeller: answer, no_answer, unsure |
| `review.py` | the Claude subagent review: export, read and import; scope flagged (a rules run) or wide (a first subagent run) |

Run: `python popqa/scripts/judge/run.py --exp judge_answer_all_rules2.yaml`; a subagent review:
`python popqa/scripts/judge/export.py --exp judge_answer_all_subagent.yaml`, one subagent per batch, then
`python popqa/scripts/judge/run.py --exp judge_answer_all_subagent.yaml`; the second pass the same with `*_subagent2.yaml`.

## Metrics

The columns are listed in `results.py` and in every run's README.md.
