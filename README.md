# Enhancing LLM Memory

A language model often **knows** who wrote a paper (it picks the right author list in a multiple-choice question) but cannot **say** it (it fails the open question).
This project tries to close that gap for Qwen3 models (currently Qwen3-32B) with **activation steering** -- adding a vector to the model's hidden states -- without retraining.
It builds on the "Dreaming Up Authors" release (Zhong et al.) and uses the same papers, prompts and scoring rules, so our numbers can be compared with theirs.

- Old team's repo (read-only, never edited): `/Users/hanafeng/Desktop/NEU/Capstone/dataset/dreaming-up-authors-code-v0`
- Team plan from before the proposal (Lark): <https://tjpyoyumev26.jp.larksuite.com/wiki/N0zAwURaCiA3JekDV9wjYEkOp8g>
- The experiment design (what each step builds, decided or open): [docs/experiment_design.md](docs/experiment_design.md); what to do next: [docs/next_steps.md](docs/next_steps.md)
- The state (which runs exist, findings, open points): [HANDOFF.md](HANDOFF.md); research decisions: [docs/decisions.md](docs/decisions.md)

## The pipeline

The team's step names and the folder names used in `src/elm/stages/`, `scripts/`, `tests/stages/` and `data/runs/`:

| Team name | Stage (folder) | What | Where |
|-----------|----------------|------|-------|
| Step 0    | `prepare`  | All 9,108 papers (13 citation bins, no sampling), their multiple-choice (MC) questions, the real-team items and the candidate lists. | laptop, CPU |
| Step 1    | `filter`   | The measure path (design step 1): the open question once, the multiple choice (kinds team, team_b, coauthor) in 4 orders with letter probabilities. The old path of the 10/5 runs (--old-path) asked each MC question twice and grouped the papers itself. | cluster GPU (old path also OpenRouter) |
| --        | `label`    | One label per paper from a filter run (and a gap run): recall level R0/R1/R2, multiple-choice outcome, the margins, group recalled / known / notsure / unknown (design step 2; renamed from guard / target / control / excluded on 2026-10-18, docs/decisions.md). | laptop or cluster, CPU |
| --        | `split`    | The papers every later stage uses, split once per group and citation bin into build / tune / test (design step 3). | laptop, CPU |
| Step 1.5  | `gap`      | The unsteered log probability of 20 candidate author lists per paper (the true list and 19 real teams): how far each paper is from being said; the label stage turns it into margins (design step 3.5). | cluster GPU |
| Step 2    | `vectors`  | One method's steering vectors from the build papers of chosen groups: four aggregations (mean, wmean, median, pca), label-shuffled controls, the typical hidden-state norm (design step 4). | cluster GPU (CPU when it reads another run's differences) |
| Step 3    | `steer`    | Every setting of a grid (vector, layer, strength, position, sign; random and shuffled controls) while the model answers the open question, cell by cell, with the baseline in the same job (design step 5). | cluster GPU |
| Step 4    | `evaluate` | Statistics of the tune and test runs: panel means per condition and group, paired permutation tests against the baseline and the controls, ranks, helped / hurt shares, bin curves, the leakage variant, the chance-corrected M (design steps 6-7). | laptop, CPU |
| --        | `analysis` | Side stage (reads any finished run; not a step): the tables of the analysis plan (docs/discussions/analysis/README.md): Step 1's long-tail baseline, batching noise and letter bias, the vectors' separation (E4), a steer run while it is written (E5), the model's states at the names of its own answers (E6); raw example answers. | laptop or cluster, CPU; E6 GPU |

"Design step n" is a step of [docs/experiment_design.md](docs/experiment_design.md). Which runs exist for each
stage, and what they found, is in [HANDOFF.md](HANDOFF.md) only; the table above does not repeat it.
What each stage reads, writes and measures (every file and column) is in its README: `src/elm/stages/<stage>/README.md`.
The shared scores (M, H, U, HR2, perfect, ...) are defined in [src/elm/authorship/metrics/README.md](src/elm/authorship/metrics/README.md).

## Folder map

```
Enhancing_LLM_Memory/
├── config/                  settings: base.yaml (one section per stage), models.yaml, prompts/, experiments/
├── core/                    the core every new method's experiment imports (package shared_core): a 2026-10-28 copy of src/elm's model, scoring, prompts, run records, push and backup, and statistics; src/elm is not changed (core/README.md)
├── data/                    everything the code writes and reads (see data/README.md)
│   ├── external/            the old team's release files (read only)
│   ├── prepared/            Step 0 output: papers and MC questions; its collaborators_cache/ (Semantic Scholar fetch of 2026-10-05, 279 files) and coauthors_cache/ are raw data, not caches
│   ├── splits/              one folder per split
│   ├── runs/                one folder per run, by stage (vectors: by method)
│   └── cache/               resume caches (deletable; the raw fetches under prepared/ are not)
├── gen_select/              gen-select, the advisor's generate-then-select experiment: many sampled answers per paper, the model picks one (gen_select/README.md, docs/designdoc.md)
├── bipo/                    BiPO: a steering vector trained with the bi-directional preference loss, y+ = the true list, y- = the model's own greedy answer (bipo/README.md, docs/designdoc.md)
├── experimental/            exploratory method studies before a method is fixed, one sub-folder per study, exempt from the by-step layout (experimental/README.md; first study: reverse_score)
├── starts_choice/           forced answer starts + the model's own choice among its own lists in a numbered question, graduated from experimental/routes; run on all 9,108 papers, raw rows only (starts_choice/README.md, docs/designdoc.md)
├── popqa/                   the two methods (forced starts, sampling, each then the model's own choice) on PopQA and LongTailQA's single-answer fact questions (popqa/README.md, docs/designdoc.md)
├── analysis/                cross-method data analysis of the finished runs (CAA's copied inputs, the experiments' runs), one sub-folder per analysis; not a method (analysis/README.md)
├── observations/            what the data showed, not what we conclude: one Markdown file per kind of thing observed, the newest entries in observations/README.md
├── docs/                    experiment_design.md (the design), next_steps.md (what to do next), decisions.md, cluster_explorer.md and cluster_jetstream2.md (the two clusters), offsite_data.md (the backup of data not in git), discussions/ (topics under discussion), references/ (sources by step), runs/ (run sheets per experiment), jlens/ (the teammate's J-Lens project, read from its repo)
├── scripts/                 command-line entries, one folder per stage, plus cluster/ (cluster jobs; cluster/platforms/: one settings file per cluster), offsite/ (the Hugging Face backup of data not in git) and figures.py (any run's figures again from its own csv)
├── src/elm/                 the Python package ("elm" = Enhancing LLM Memory)
│   ├── common/              settings and paths, run folders, file helpers, the figure plumbing every stage's figures.py shares (plots.py)
│   │   ├── git/             the git side of the runs: the git command line and how finished runs reach GitHub
│   │   └── offsite/         the data not in git: its Hugging Face backup and the fetch back (docs/offsite_data.md)
│   ├── llm/                 talking to a model: loading, batched generation and scoring, hidden states, steering hook, chat template, OpenRouter
│   ├── authorship/          the task: papers, questions/, distractors/, metrics/
│   ├── stages/              one folder per stage: prepare, filter, label, split, gap, vectors, steer, evaluate; side stage analysis
│   │   ├── prepare/fetch/   the fetchers of outside data (Semantic Scholar co-authors; network, resumable caches)
│   │   ├── filter/measure/  the measure path of Step 1: the open question in batches, the multiple choice in its 4 orders, the noise re-run
│   │   ├── filter/old/      the old Step 1 path of the 10/5 runs (--old-path only; kept for their byte-for-byte rebuild and OpenRouter)
│   │   ├── vectors/methods/ one file per way to build a steering vector (c1 = CAA on the multiple choice, c2 = the open-answer contrast) and their registry
│   │   └── analysis/recall_states/  E6: the model's states at the names of its own mixed answers (a GPU run of its own) and the probes on them
│   └── vendor/              code copied from the old team's repo (MIT; never edited)
└── tests/                   pytest tests, mirroring src/elm/ (no GPU, no paid calls)
```

## How to run

### Set up the laptop

```bash
cd Enhancing_LLM_Memory
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps           # the package elm, from src/
.venv/bin/python -m pip install -e core --no-deps          # and one line per experiment folder
.venv/bin/python -m pip install -e gen_select --no-deps
.venv/bin/python -m pip install -e bipo --no-deps
```

### Step 0 -- prepare (laptop; already done)

```bash
.venv/bin/python scripts/prepare/build_questions.py
.venv/bin/python scripts/prepare/fetch_collaborators.py            # network, resumable; needs S2_API_KEY to finish
.venv/bin/python scripts/prepare/build_collaborator_questions.py
.venv/bin/python scripts/prepare/fetch_coauthors.py                # network, resumable, NO key: co-authors by paper id
```

### Step 1 -- filter

On the cluster (the answers later stages reuse must come from the original weights): see
[docs/cluster_explorer.md](docs/cluster_explorer.md). In short, on a login node:

```bash
scripts/cluster/submit.sh --hours 1 --name smoke-measure scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml --limit 5 --tag smoke-measure
scripts/cluster/submit.sh --shards 3 --name v3-measure scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml   # 3 GPU jobs at once + the merge job
```

Via OpenRouter from the laptop (paid; only when asked -- costs and caveats in the filter README):

```bash
.venv/bin/python scripts/filter/run_openrouter.py --models qwen3-32b --limit 20
```

Summaries and comparisons (CPU; a finished run is never rewritten, `--rebuild-check` compares a
rebuild in a temporary folder with the run's files):

```bash
.venv/bin/python scripts/filter/summarize.py [--run-dir data/runs/filter/<run id>] [--rebuild-check]
.venv/bin/python scripts/filter/compare_models.py [--name NAME]
```

### Split

```bash
.venv/bin/python scripts/split/make.py --label-run label/<run id> --name v3   # from a label run (docs/experiment_design.md step 3; docs/runs/full_design.md 3)
```

### Steps 1.5, 2 and 3 -- gap, vectors, steer (GPU)

All three take `--exp` (an experiment file, see `config/experiments/README.md`), `--model` (a name
from `config/models.yaml`), `--tag`, `--run-dir` (continue a run from another day), `--split-tag`
(which `data/splits/<name>/`; the full design's experiment files name `split: v3`) and `--limit N` (smoke test: N
papers per split group).
Before loading the model they check every upstream run (the split's source run, the gap run, the
vectors run): it must exist, be complete and come from the same model (a smoke test only warns
about another model). Every run is resumable and writes a run folder with `run.json` and
`README.md`, listed in `data/INDEX.md`. Smoke test first, on the real model with a few papers and its
own tag (about 15 GPU minutes, mostly loading Qwen3-32B; it checks the plumbing and that the answers parse):

```bash
python scripts/gap/run.py       --exp config/experiments/gap_v3_candidates.yaml --limit 5 --tag smoke-gap
python scripts/vectors/build.py --exp config/experiments/vectors_full_knr.yaml  --limit 5 --tag smoke-vectors
python scripts/steer/run.py     --exp config/experiments/steer_full.yaml --vectors-runs vectors/caa/<run id> --limit 3 --tag smoke-steer
```

On the cluster, replace `python` with `scripts/cluster/submit.sh [--chain N | --shards N] --name NAME` in the same
commands: `--shards N` runs a stage whose papers are independent (filter's measure path, gap, steer) as N GPU jobs
at once (`--shard K/N` each) and merges them (`--merge-shards N`) into the one run the next stage reads
(docs/cluster_explorer.md d; vectors is not sharded). The full design's sequence (gap, label, split, the vectors runs of the
three paper combinations, the steering run) is one experiment file each in `config/experiments/`
(`vectors_full*.yaml`, `steer_full*.yaml`); its run sheet is docs/runs/full_design.md.

### Step 4 -- evaluate (laptop, CPU)

```bash
.venv/bin/python scripts/evaluate/run.py --steer-runs steer/<run id> --label-run label/<run id> --split-tag v3 [--prereg docs/discussions/caa/prereg.md]
```

Or `--exp` with an experiment file of stage `evaluate` (none is written yet: the tune choice and the test come after
this round, docs/experiment_design.md steps 6-7).

### Analysis (laptop, CPU; not a step)

```bash
.venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_v3_step1.yaml   # --allow-partial for a run still being written
```

### Figures of any run (laptop, CPU)

Any run's figures are (re)drawn from its own csv by the stage's `figures.py`; `figures/README.md` names the commit that drew them:

```bash
.venv/bin/python scripts/figures.py analysis/<run id>      # or evaluate/<run id>, or a run folder
```

### Tests

```bash
.venv/bin/python -m pytest -q
```

Some tests are optional and skip themselves when a package is missing (`torch`, `transformers`,
`jinja2`). They download the Qwen3-8B *tokenizer* once (15 MB, into `.cache/` inside the project)
and run the model code on a tiny random model on the CPU. No test needs a GPU or an API key.

## Conventions

- **Stages have names, not numbers**, the same in `src/elm/stages/`, `scripts/`, `tests/stages/` and `data/runs/`. Scripts are thin (parse arguments, call one pipeline function); the logic lives in `src/elm/`.
- **One folder per run**: `data/runs/<stage>/<date>_<model>_<tag>/` with `run.json` (all settings, upstream run ids, inputs with sha256, the code version, torch / transformers versions and the GPU) and a generated `README.md` (every column explained). `data/INDEX.md` is rebuilt from all run cards. Runs are resumable and never overwritten by other settings: the scripts stop and ask for a new `--tag`.
- **Upstream results are named by run id** (`filter/2026-10-05_qwen3-32b_full`), never by path, and checked before a run (exists, complete, same model).
- **Model names are the keys of `config/models.yaml`** (`qwen3-32b`), never Hugging Face ids. One experiment = one file in `config/experiments/`.
- **Splits are made only by `scripts/split/make.py`** and frozen once a run used them.
- **`data/external/` and `src/elm/vendor/` are never edited; the old repo is never written to.**
- **Settings live in `config/`** (`base.yaml`, `models.yaml`, `experiments/`), not in the code. Same seed everywhere (`seed: 42`).
- Where new files go, and the code rules, are checked by `tests/test_architecture.py`; the core and the experiment folders (structure.md 6; their registry is experiments.txt) by `tests/test_experiments.py`.

## Things worth knowing

- **Our scoring equals the old team's**: the same M, H, U and HR2 on 9,096 of 9,108 papers of their released Qwen3-32B and Mistral-24B answers; in the other 12 the *old* run had a wrong true-author list (metrics README).
- **Semicolon lists.** The old repo has two name splitters; only the one used for the open models understands `Name; Name`. The scorer adds that rule on top of the vendored code.
- **"The authors are: ..."** is *not* cleaned away by the old team's rule (only "Authors: ..."). We keep it that way to stay comparable.
- **30 papers have last-name-only authors** in the data and cannot be scored as correct by a normal answer; they are kept, not dropped (prepare README, "Known data caveats").
