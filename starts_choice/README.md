# starts_choice: forced answer starts and the model's own choice

For every question, without any knowledge of the answer and without training: the method takes the 32 most likely
distinct first tokens of the answer, forces each one and lets the model complete the answer greedily (the first
completion is the greedy answer); the completions that are author lists are grouped by the people they name; and the
model chooses among its own lists in one numbered question. It is stated for any (subject, relation, answer);
authorship ("who wrote this paper?") is the testbed.

The method was found in the exploratory study `experimental/` routes: on the 566 known tune questions of split v3 the
choice among the first 8 forced starts named +0.118 true authors per question more than the greedy answer (95%
interval +0.079 to +0.162; observations/selection.md, routes-all-bins-known-tune). This folder runs it on all 9,108
papers of the dataset in four steps (the user, 2026-11-30): the model generates the 32 answers (step answer, run);
every candidate is read and judged to be an author list or not (step judge, Claude Sonnet 5.5 through OpenRouter, run);
the candidates judged to be names are grouped into each paper's distinct lists, the options of the choice question
(step lists, CPU, coded); the model chooses among the options (step choose, GPU, coded). The design, what is fixed and the change log: [docs/designdoc.md](docs/designdoc.md).

It imports the core (`core/`, package `shared_core`: model loading, the prompt, the scoring, the run records, the paired author-block
intervals; for the choose step the grouping of answers into people and lists and the numbered question) and itself only,
never `src/elm`, `experimental/` or another experiment (structure.md section 6).

## Folders

| Folder | What |
|---|---|
| `docs/designdoc.md` | the design, step by step, the setting fixed before the run, and the change log |
| `src/starts_choice/answer/` | the GPU step: one pool a run (forced starts; stored ordinary samples) and the candidates' forward scores |
| `src/starts_choice/greedy/` | the GPU step: one real greedy answer per paper, generated on its own (never a forced start), with its token ids and their log probabilities; one experiment file per model |
| `src/starts_choice/judge/` | the paid step, no GPU: every candidate labelled by a hosted Claude model (names, names with other words, no names, broken) |
| `src/starts_choice/lists/` | the CPU step: per paper the candidates judged to be names grouped into distinct author lists, the options of the choice question, numbered and checked |
| `src/starts_choice/people/` | the CPU step: per paper every distinct name spelling its lists hold, one spelling an option of the names question, nothing merged (each spelling's person recorded only); which spellings are shown (all, or the most written) is a setting here |
| `src/starts_choice/choose/` | the GPU step: one question a paper over all its options, in up to 4 orders: the lists of a lists run as numbered lines (the model writes one number; the numbers' probabilities read out too), or the spellings of a people run on one line separated by "; " (the model writes the names it is sure of); the answers and their tokens' log probabilities stored raw |
| `src/starts_choice/common/` | what several steps share: finding a step's runs by their tag, the check of the run a step reads its options from, and the experiment-file checks of the answer and greedy steps |
| `src/starts_choice/evaluate/` | the CPU step that reads the true authors: per paper the mean over the orders of the answer the model chose, against the stored greedy answer; summed up per part, group, citation band and citation bin |
| `scripts/answer/run.py`, `scripts/answer/build_inputs.py`, `scripts/greedy/run.py`, `scripts/judge/run.py`, `scripts/judge/batches.py`, `scripts/lists/run.py`, `scripts/people/run.py`, `scripts/choose/run.py`, `scripts/evaluate/run.py` | the commands |
| `config/experiments/` | one file a step and run: e.g. `answer_starts_all_v3.yaml` (the method's pool on all 9,108 papers), `answer_ordinary_test_v3.yaml` (the comparator pool on the 3,829 test papers); for the lists, people and choose steps one file per group (the first 8, the first 16, all 32 starts) and model (`_72b`: Qwen2.5-72B) |
| `jobs/` | the job specs the cluster launcher reads: the 40 shards of the starts run and its smoke test, the shards of the list questions, the smoke tests of the names question (Qwen3-32B, one a group) |
| `tests/` | the tests (a tiny random model, no GPU), mirroring `src/` |
| `data/inputs/` | the three input files (build, tune, test) and `manifest.csv` (source, sha256) |
| `data/runs/answer/`, `data/runs/greedy/`, `data/runs/judge/`, `data/runs/lists/`, `data/runs/people/`, `data/runs/choose/`, `data/runs/evaluate/` | the results, one folder per run (written by code only) |

## How to run

    .venv/bin/python -m pip install -e core --no-deps
    .venv/bin/python -m pip install -e starts_choice --no-deps
    .venv/bin/python -m pytest -q starts_choice/tests

    # once, CPU: an input file per part; add the printed line to data/inputs/manifest.csv
    python starts_choice/scripts/answer/build_inputs.py --pairs <pairs of the part> --part build --out papers_build_v3.jsonl --n-ordinary 0
    python starts_choice/scripts/answer/build_inputs.py --pairs <pairs_test_v3.jsonl> --samples <samples extract .jsonl.gz> \
        --part test --out papers_test_v3.jsonl --n-ordinary 32

    # GPU: the smoke test (5 papers), then one job per shard (jobs/answer_starts_all_v3_s<I>of40.job; an H200 each)
    python starts_choice/scripts/answer/run.py --exp answer_starts_all_v3.yaml --limit 5
    python starts_choice/scripts/answer/run.py --exp answer_starts_all_v3.yaml --shard I/40

    # GPU, the comparator on the test papers
    python starts_choice/scripts/answer/run.py --exp answer_ordinary_test_v3.yaml --shard I/4

A run is not resumable: a job that is cut starts its shard again.
