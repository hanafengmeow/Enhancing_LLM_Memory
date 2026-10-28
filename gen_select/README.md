# gen_select (gen-select): generate many answers, let the model pick one

The advisor's generate-then-select idea (the teammate's direction of the team project, done here by Hana; user,
2026-10-27): turn recall into recognition. For each paper, sample many author lists from the model, put the most
frequent distinct lists into a multiple-choice question, let the model pick one, and compare the picked list with
the model's single greedy answer, by citation bin. The design and its change log: [docs/designdoc.md](docs/designdoc.md).

It imports the core (`core/`, package `shared_core`: model loading, greedy generation, the prompt, the scoring, run
records) and itself only, never `src/elm` (structure.md section 6).

## Folders

| Folder | What |
|---|---|
| `docs/designdoc.md` | the design, step by step, and its change log |
| `src/gen_select/<step>/` | one sub-package per step: `answer/` (Step 1: sampled or greedy answers) |
| `scripts/<step>/` | the command of each step: `scripts/answer/run.py` |
| `config/experiments/` | one file per run setting: `answer_sample_t07_qwen.yaml`, `answer_sample_t07.yaml`, `answer_greedy.yaml` |
| `tests/` | the tests (tiny random model, no GPU), mirroring `src/` |
| `data/inputs/` | the copied input files and `manifest.csv` (source, sha256) |
| `data/runs/<step>/` | the results, one folder per run (written by code only) |

## How to run

    .venv/bin/python -m pip install -e core --no-deps
    .venv/bin/python -m pip install -e gen_select --no-deps
    .venv/bin/python -m pytest -q gen_select/tests
    python gen_select/scripts/answer/run.py --exp answer_sample_t07_qwen.yaml      # Step 1 (GPU)
