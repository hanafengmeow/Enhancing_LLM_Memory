# starts_choice: forced answer starts and the model's own choice

For every question, without any knowledge of the answer and without training: the method takes the 32 most likely
distinct first tokens of the answer, forces each one, lets the model complete the answer greedily (the first
completion is the greedy answer), groups the completions that name the same people into one list, and lets the model
choose among its own lists in one numbered question. It is stated for any (subject, relation, answer); authorship
("who wrote this paper?") is the testbed.

The method was found in the exploratory study `experimental/` routes: on the 566 known tune questions of split v3 the
choice among the first 8 forced starts named +0.118 true authors per question more than the greedy answer (95%
interval +0.079 to +0.162; observations/selection.md, routes-all-bins-known-tune). This folder runs it on all 9,108
papers of the dataset (the user, 2026-11-30): all 32 starts in one question, gen-select's grouping, question and
prompt, four orders, raw rows only. The design, what is fixed and the change log: [docs/designdoc.md](docs/designdoc.md).

It imports the core (`core/`, package `shared_core`: model loading, the prompt, the grouping of answers into people
and lists, the numbered question, the scoring, the run records, the paired author-block intervals) and itself only,
never `src/elm`, `experimental/` or another experiment (structure.md section 6).

## Folders

| Folder | What |
|---|---|
| `docs/designdoc.md` | the design, step by step, the setting fixed before the run, and the change log |
| `src/starts_choice/answer/` | the GPU step: one pool a run (forced starts; stored ordinary samples), the forward scores, the lists of each menu, the numbered questions with their raw read-out |
| `src/starts_choice/evaluate/` | the CPU step, parked: its run is written after the first look at the raw rows; the scoring against the true authors and the tables stay |
| `scripts/answer/run.py`, `scripts/answer/build_inputs.py`, `scripts/evaluate/run.py` | the commands |
| `config/experiments/` | `answer_starts_all_v3.yaml` (the method's pool on all 9,108 papers) and `answer_ordinary_test_v3.yaml` (the comparator pool on the 3,829 test papers) |
| `config/prompts/` | `mc_choose_lists_v2.txt`: gen-select's prompt of 2026-11-25, byte for byte (a test compares the two files) |
| `jobs/` | the job specs the cluster launcher reads: the 20 shards of the starts run and its smoke test |
| `tests/` | the tests (a tiny random model, no GPU), mirroring `src/` |
| `data/inputs/` | the three input files (build, tune, test) and `manifest.csv` (source, sha256) |
| `data/runs/answer/` | the results, one folder per run (written by code only) |

## How to run

    .venv/bin/python -m pip install -e core --no-deps
    .venv/bin/python -m pip install -e starts_choice --no-deps
    .venv/bin/python -m pytest -q starts_choice/tests

    # once, CPU: an input file per part; add the printed line to data/inputs/manifest.csv
    python starts_choice/scripts/answer/build_inputs.py --pairs <pairs of the part> --part build --out papers_build_v3.jsonl --n-ordinary 0
    python starts_choice/scripts/answer/build_inputs.py --pairs <pairs_test_v3.jsonl> --samples <samples extract .jsonl.gz> \
        --part test --out papers_test_v3.jsonl --n-ordinary 32

    # GPU: the smoke test (5 papers), then one job per shard (jobs/answer_starts_all_v3_s<I>of20.job; an H200 each)
    python starts_choice/scripts/answer/run.py --exp answer_starts_all_v3.yaml --limit 5
    python starts_choice/scripts/answer/run.py --exp answer_starts_all_v3.yaml --shard I/20

    # GPU, the comparator on the test papers
    python starts_choice/scripts/answer/run.py --exp answer_ordinary_test_v3.yaml --shard I/4

A run is not resumable: a job that is cut starts its shard again.
