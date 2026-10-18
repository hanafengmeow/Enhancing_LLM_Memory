# MLflow's parts, one by one, against our steering runs

Proposed (assistant, 2026-10-17), not decided. "Fact (docs)" = read on mlflow.org on 2026-10-17 (version 3.17.1);
"Recalled" = known from before, not re-read; "Inferred" = my reasoning, not tested. No MLflow code was run.

## 1. The building blocks

| Block | What it is (Fact, docs) | Our counterpart today |
|---|---|---|
| Experiment | A named group of runs that are compared together. | A stage (`data/runs/steer/`), or a plan step. |
| Run | One execution: start and end time, status, params, metrics, tags, artifacts. `MlflowClient.create_run(start_time=...)` and `set_terminated(end_time=..., status=...)` create a run after the fact with the original times. | One run folder, `data/runs/<stage>/<date>_<model>_<tag>/`, with run.json. |
| Child run | A run with a parent (`start_run(nested=True)` or `parent_run_id=`); the docs use it for each trial of a hyperparameter sweep. | One **setting** of a steer run (`real-c1-pca-L24-a1.881-p1gen-plus`); one evaluate test row. |
| Param | A setting, **stored as text**: search compares strings (`params.layer = "24"`), so `> 20` does not work on a param. | run.json `settings`; a setting's layer, alpha, method, kind. |
| Metric | A number, optionally with an integer `step` and a timestamp; the UI plots its history over the steps. | A summary number: `effect`, `z_cell`, `mean`; a vectors check per layer. |
| Tag | A text label; `mlflow.note.content` is shown as the run's notes. MLflow sets `mlflow.source.git.commit` itself when run from a git repo. | run.json `status`, `git_commit`, `one_line_result`, `result_sentences`, the run reference. |
| Dataset input | `mlflow.log_input(dataset, context=...)`: a name, a **digest** (a hash) and a source; runs can be searched by `datasets.digest`. | A split (`data/splits/v2-pilot/`, its `split_sha256`), a prepared file. |
| Artifact | Any file **copied** into the MLflow store (`log_artifact`, `log_dict`, `log_table`, `log_figure`). | The run's own files (they would be copied, not linked). |

## 2. Each part: does it fit?

| Part | What it gives | Fits our runs? | Why |
|---|---|---|---|
| Runs + params + metrics + tags | A searchable table of every run; the UI lists and compares them. | **Yes** | Every stage writes run.json and a summary; they map one to one (fit_to_our_code.md section 3). |
| Child runs per setting | One row per setting under its run, filterable by kind, layer, strength; plotted against each other. | **Yes, the main gain** | research.md asks that every steering effect be read against random and shuffled directions of the same cell: a plot of effect against strength, coloured by `kind`, shows that directly. |
| Metric with `step` | A line over steps in the UI. | **Yes, for per-layer numbers** | The vectors checks are per layer (64 layers): `split_half` cosine, `separation`, `natural_norm`, `typical_norm`. Logged with `step = layer`, each becomes one curve, e.g. where the C1 direction is stable. |
| Search (`mlflow.search_runs`, the UI filter box) | SQL-like filter, returns a pandas table: `metrics.z_cell > 2 AND params.kind = "real"`. No `OR`; values of params and tags need quotes. | **Yes** | Replaces opening several summary CSVs by hand for a cross-run question. |
| Dataset input with our hash | Runs that used the same split can be found by digest. | **Probably** | The split is not a run (no run.json); its `split_sha256` (run.json `settings.split_sha256`) is the natural digest. Not checked: whether a 64-character digest is accepted as given. |
| Notes tag | `one_line_result` and `result_sentences` shown on the run page. | **Yes** | Already written by every report. |
| Artifacts | The run page lists the files; images and tables are shown. | **Only small ones** | They are copies. Our raw files are large (`answers.jsonl` 5 MB per steer run; the score shards about 230 MB each, 3.7 GB per screen, HANDOFF): copying them doubles the storage and makes a second copy that can drift. Small summaries (kept_settings.json, README.md) could be copied; the rest is pointed to by a tag holding the run reference. |
| `log_table` / `load_table` | A table saved as a JSON artifact; `load_table` joins it across runs with a `run_id` column. | **Maybe** | Useful for small per-run tables (a vectors run's `checks.csv` has 4,531 rows); a copy again. |
| `log_figure` | Saves a matplotlib or plotly figure in the run. | **Maybe** | Only if we write figures; the figures rule (data.md: every run has `figures/`) is met by our report code, not by MLflow. |
| GenAI evaluation (`mlflow.genai.evaluate`) | Per-row results in the UI for a table of `inputs`, `outputs`, `expectations`, scored by `@scorer` functions; outputs may be **already generated** (no `predict_fn`, no model call). | **Later, maybe** | The steer answers are already generated (`answers.jsonl`: `generated_text` per paper and setting). A scorer that calls our panel (`authorship/metrics/panel.py`) would show, paper by paper, the true authors, the baseline answer and the steered answer with Info, H and n_names: research.md asks to read raw outputs and per-paper effects before averages. Not tested: whether it runs without any LLM judge or network access (Inferred: yes with code-only scorers); it records a trace per row, so 3,990 rows per steer run. The built-in LLM judges (`Correctness`, `Guidelines`) call a paid API: **never** used. |
| System metrics (`log_system_metrics=True`) | CPU, RAM, GPU use and memory every 10 s while a run is open; needs `psutil` and `nvidia-ml-py`. | **No, not now** | It only works inside the live process (a GPU job). docs/runs/gpu_log.md and `provenance.peak_memory_gb` already record what decided the job sizes. |
| Tracing, autologging (`mlflow.openai.autolog()` ...) | Records each call of an LLM API or agent framework: inputs, outputs, tokens, cost. | **No** | Our model runs locally with forward hooks (`llm/hooks.py`); no API call is made during steering. The OpenRouter runs of the old filter path are finished. |
| Model registry, logged models | Versions of trained models. | **No** | We train nothing; the model identity is already in run.json (`model_revision`, `chat_template_sha256`). |
| Prompt registry | Versions of prompt texts. | **No** | `config/prompts/` is in git and its sha256 is in every run's settings. |
| AI gateway, agent server | An API proxy for LLM providers; hosting agents. | **No** | Not our setting. |
| The setup wizard (`curl -LsSf https://mlflow.org/wizard/setup.sh \| sh`) | Downloads and runs a shell script that asks where to store data, may install the Databricks CLI into `~/.local/bin` (lines 920-937), then starts a coding agent in the repository with a prompt to add `mlflow-tracing` and autologging, to "proceed without setup questions" and to run the application "with a realistic input" (lines 1496-1636). | **No** | It edits code without asking, and running our application "for real" could start a paid OpenRouter call or a GPU job (CLAUDE.md forbids both unless asked). And it sets up tracing, which we do not need. |

## 3. Storage and the local web page

- **Where the data goes** (Fact, docs): since 3.7.0 the default is a SQLite file `mlflow.db` in the current folder;
  the old `./mlruns` folder store is "in maintenance mode" and "to be deprecated soon". Artifacts go to a local
  folder unless a store is named. Deleted runs stay until `mlflow gc`.
- **The web page**: `mlflow server --port 5000` serves the UI at http://localhost:5000 from that database. The
  in-app browser of the Claude desktop app cannot open a server Claude starts in its shell (built-in-browser
  skill), so the user opens it in their own browser.
- **Chart types** (Recalled, not read on 2026-10-17): the run table has a chart view with bar, line, scatter,
  parallel-coordinates and contour charts across the selected runs.

## 4. Limits that matter for our data

| Limit | Source | What it means for us |
|---|---|---|
| A request holds at most 1,000 metrics, 100 params, 100 tags; 1 MB | Fact, REST API "Request Limits" | Fine per child run (a steer setting has 15 answers metrics x 3 groups = 45); a whole run.json is too big to be params: log the chosen keys, copy run.json as a small artifact or leave it in its folder. |
| Param and tag values: 250 characters (REST API page) vs 6,000 (Backend Store page, since 2023) | Conflict between two docs pages | Long values (the grid, `result_sentences`) cannot be params; the notes tag holds the sentences (length limit of that tag not checked). |
| Params are text | Fact, Search Runs | Layer and alpha are logged both as params (to filter by equality) and as metrics (to plot and compare numerically). |
| Special values | Fact, `log_metrics`: "+/- Infinity may be replaced" by the SQL store | Our summaries hold NaN (e.g. `control_z_cell` is empty when no control paper moved). Not checked how NaN is stored: an exporter skips empty values instead of logging them. |
| Metric key characters | Not checked | Our column names hold `%` (`exact_%`, `fa1_%` in filter bin_table.csv); they may need renaming on export (`exact_pct`). |
| Version | Fact, PyPI: mlflow 3.17.1 published 2026-10-13 | Four days old today; pin a version that is at least two weeks old. |
| Dependencies | Fact, PyPI metadata: the full package needs Flask, SQLAlchemy, alembic, pyarrow, scikit-learn, scipy, matplotlib, docker, gunicorn, ...; `mlflow-skinny` has no server, UI or SQL store | Our laptop environment is pinned to the old team's versions (requirements.txt: numpy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2): fit_to_our_code.md section 5. |
