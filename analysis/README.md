# analysis: cross-method data analysis

The fourth kind of folder at the repository root (structure.md section 6; user, 2026-11-04): analyses that read finished
runs across methods and write their own runs. Not a method: nothing here runs a model, and the research design of the
methods stays in docs/experiment_design.md (CAA) and each experiment's docs/designdoc.md.

- It reads CAA's data through copies in `data/inputs/` (`manifest.csv` names each file's source and sha256), and an
  experiment's run through that experiment's own results loader, inside `analysis.common.experiment.reading(<folder>)`,
  which points the core's data root at that folder for the block.
- It imports shared_core, itself, and the `results` modules of the experiment folders (checked by tests/test_experiments.py).
- Its runs go to `data/runs/<analysis>/<date>_<model>_<tag>/` through shared_core.common.runs, like an experiment's;
  their tables (small csv files) are kept in git, as CAA's are.

| Analysis | Question | Doc |
|---|---|---|
| `first_name` | how far the true first author is from the first name the model writes (gen-select's sampled answers vs CAA's greedy answers); whether a true first name goes with more true names after it | [src/analysis/first_name/README.md](src/analysis/first_name/README.md) |

Layout: `src/analysis/<analysis>/` (README.md, pipeline.py, results.py, its own logic), `src/analysis/common/`,
`scripts/<analysis>/run.py`, `config/experiments/<analysis>_<what>.yaml`, `tests/<analysis>/`, `data/inputs/`,
`data/runs/`, `docs/designdoc.md` (the change log).

Install (the tests need gen_select importable too):

    .venv/bin/python -m pip install -e analysis --no-deps
