# MLflow: what it could add to our runs, and where it would hook into the code

**Status (2026-10-17):** knowledge collected, nothing decided. Raised by the user on 2026-10-17 ("learn how to
hook MLflow in"); the notes below are proposed (assistant, 2026-10-17), not decided. Nothing is installed, no
MLflow code was run, and no project code or rule was changed for it.

| File | What it holds |
|---|---|
| [mlflow_features.md](mlflow_features.md) | MLflow's parts one by one (runs, child runs, metrics with steps, datasets, artifacts, evaluation, tracing, system metrics, ...): what each does, whether it fits our steering runs, and its limits. |
| [fit_to_our_code.md](fit_to_our_code.md) | How our runs are recorded today, the two places a hook could go, what each stage's files would become in MLflow, the worked example on the strength-sweep run, the setup questions (where the database lives, which Python environment), and the open decisions. |

## The short version

- **What MLflow is.** A tracker: each execution of code is a *run* with *params* (settings, stored as text),
  *metrics* (numbers, optionally with a step), *tags* (labels) and *artifacts* (files). Runs are grouped in
  *experiments*, can have *child runs*, and are browsed in a local web page (`mlflow server`, then
  http://localhost:5000). Fact (docs read 2026-10-17, mlflow.org/docs/latest/ml/tracking/).
- **What we lack today.** Our runs are already well recorded (run.json, the summary CSVs, data/INDEX.md, git), but
  there is no way to *compare many settings or runs visually*, and no stage writes a figure (Fact: no `matplotlib`
  or `savefig` under src/ or scripts/, no `figures/` folder under data/runs/; checked 2026-10-17), although
  data.md asks every run for a `figures/` folder.
- **Where it fits best (proposed).** Reading *finished* runs on the laptop and copying their summaries into a
  local MLflow database: each steer setting becomes a child run, so the 56 settings of one run (real, random and
  shuffled directions) can be filtered and plotted against each other, and runs of different vector sources side by
  side. Nothing in the pipeline or on the cluster changes.
- **What it does not do.** It computes no new result: every number it shows comes from a CSV a stage already
  wrote. The run folders stay the record of truth.
- **What we would not use.** Tracing, LLM judges, the model and prompt registries, the AI gateway, autologging,
  the setup wizard (`curl ... | sh`): they serve API-based agents or model training, not local steering with hooks.
  Details and reasons in mlflow_features.md.

## How these notes were made (what was read, what was not)

| Source | Read by me on 2026-10-17 | Not read |
|---|---|---|
| MLflow docs (version 3.17.1) | home page; Tracking overview; Backend Store; Artifact Store; Self-hosting overview; Tracking APIs; System Metrics; Search Runs; Dataset tracking; Hyperparameter-tuning tutorial; Tracing overview; GenAI evaluation overview; the Python API entries of `log_table`, `log_figure`, `log_dict`, `log_metrics`, `log_params`, `log_artifacts`, `load_table`, `start_run`, `set_tracking_uri`, `MlflowClient.create_run`, `set_terminated`, `log_batch`, `log_inputs`, `mlflow.genai.evaluate`, `mlflow.genai.scorer`; the REST API's request limits; PyPI metadata of mlflow and mlflow-skinny 3.17.1 | the UI guide (chart types are recalled, not read: marked where used), the Tracing SDK pages, the Prompt and Model Registry, Deployment, Projects, Auth, export and import |
| The setup wizard `https://mlflow.org/wizard/setup.sh` (1,658 lines, saved as text, not executed) | lines 1-60 and 1496-1658 (the prompt it gives a coding agent and how it starts it); the rest only by keyword search | the other lines line by line |
| Our code | src/elm/common/runs.py, provenance.py, index.py (whole files); scripts/cluster/job.sh (whole); the READMEs of the filter, gap, label, split, vectors, steer, evaluate stages and of authorship/metrics (whole); the analysis README (committed version, first 80 lines, and the uncommitted diff another session is writing); the loader names of every stage's results.py; the run folders under data/runs/ and the files of one vectors run and one steer run | the stages' Python beyond those files; prepare; the old filter path |

An earlier sketch of 2026-10-17 relied on a subagent's report of our code; several of its line numbers were wrong
(it cited `index.py:346` and `provenance.py:222`; the files have 56 and 152 lines). Everything in these notes was
re-read directly.
