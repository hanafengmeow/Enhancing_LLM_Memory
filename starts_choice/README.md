# starts_choice: forced answer starts and the model's own choice

For a question the model answers wrongly, the method asks the same question again in a different way, without any
knowledge of the answer: it takes the k most likely distinct first tokens of the answer, forces each one, lets the
model complete the answer greedily, and then lets the model choose among its own completions in one multiple-choice
question. It is stated for any (subject, relation, answer); authorship ("who wrote this paper?") is the testbed.

The method was found in the exploratory study `experimental/` routes. On the 566 known tune questions of split v3 it
named +0.118 true authors per question more than the greedy answer (95% interval +0.079 to +0.162;
observations/selection.md, routes-all-bins-known-tune). This folder confirms that result once on the test part of
split v3 (the user, 2026-11-25). The design, what was ported, the copy check and the change log:
[docs/designdoc.md](docs/designdoc.md).

It imports the core (`core/`, package `shared_core`: model loading, the prompt, the scoring, the run records, the
paired author-block intervals) and itself only, never `src/elm`, `experimental/` or another experiment (structure.md
section 6).

## Folders

| Folder | What |
|---|---|
| `docs/designdoc.md` | the design, step by step, what is fixed before the test, and the change log |
| `src/starts_choice/answer/` | the GPU step: the two pools (forced starts; stored ordinary samples), the forward scores, the choice questions |
| `src/starts_choice/evaluate/` | the CPU step: the returned answers against the true authors, per group and citation band |
| `scripts/answer/run.py`, `scripts/answer/build_inputs.py`, `scripts/evaluate/run.py` | the commands |
| `config/experiments/` | `answer_test_v3.yaml` (the setting fixed on tune, on the test part) and `evaluate_test_v3.yaml` (its evaluation and the primary row) |
| `jobs/` | the job specs the cluster launcher reads: the 4 shards of the answer step and the evaluate step |
| `tests/` | the tests (a tiny random model, no GPU), mirroring `src/` |
| `data/inputs/` | the input file and `manifest.csv` (source, sha256) |
| `data/runs/answer/`, `data/runs/evaluate/` | the results, one folder per run (written by code only) |

## How to run

    .venv/bin/python -m pip install -e core --no-deps
    .venv/bin/python -m pip install -e starts_choice --no-deps
    .venv/bin/python -m pytest -q starts_choice/tests

    # once, CPU: the input file (every test paper of split v3 with its first 32 stored samples); add the printed line to data/inputs/manifest.csv
    python starts_choice/scripts/answer/build_inputs.py --pairs <pairs_test_v3.jsonl> --samples <samples extract .jsonl.gz> \
        --part test --out papers_test_v3.jsonl --n-ordinary 32

    # GPU, one job per shard (jobs/answer_test_v3_s<I>of4.job; an H200 each)
    python starts_choice/scripts/answer/run.py --exp answer_test_v3.yaml --shard I/4

    # CPU, after the 4 shards are complete (jobs/evaluate_test_v3.job)
    python starts_choice/scripts/evaluate/run.py --exp evaluate_test_v3.yaml

The test part is answered once: the answer step refuses `--limit` there and refuses papers that a complete run
already answered. To try the commands, use an experiment file with `part: tune` and a tune input.
