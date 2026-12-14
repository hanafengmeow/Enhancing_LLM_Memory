# merge

See the package docstring (`__init__.py`) and `pipeline.py`; the design is popqa/docs/designdoc.md (merge). CPU only.

| File | What |
|---|---|
| `pipeline.py` | `run_merge`: the experiment file, the upstream run, the rows, the run record |
| `results.py` | the file name, every column, the loader a later step uses, the run's README |
| `options.py` | the options of one question text |

Run: `python popqa/scripts/merge/run.py --exp merge_starts_all.yaml` (every candidate); `merge_starts_first8.yaml`,
`merge_starts_first16.yaml` (the first 8 / 16 candidates of each text).

## Metrics

The columns are listed in `results.py` and in every run's README.md.
