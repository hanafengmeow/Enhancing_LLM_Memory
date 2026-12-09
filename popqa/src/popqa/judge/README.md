# judge

See the package docstring (`__init__.py`) and `pipeline.py`; the design is popqa/docs/designdoc.md (judge). CPU only.

| File | What |
|---|---|
| `pipeline.py` | `run_judge`: the experiment file, the upstream run, the rows, the run record |
| `results.py` | the file name, every column, the loader a later step uses, the run's README |
| `rules.py` | the rule labeller: answer, no_answer, unsure |

Run: `python popqa/scripts/judge/run.py --exp judge_answer_all_rules.yaml`.

## Metrics

The columns are listed in `results.py` and in every run's README.md.
