# bipo (BiPO): a steering vector trained on the frozen model

BiPO (Cao et al. 2024, arXiv 2406.00045): one vector at one layer of the residual stream, trained so that adding it
makes the true author list (y+) more likely than the model's own greedy answer (y-), and subtracting it the reverse;
the model's weights never change. The supervised baseline a new method must beat. The design, every choice with its
source in the paper or the authors' code, and the change log: [docs/designdoc.md](docs/designdoc.md).

It imports the core (`core/`, package `shared_core`: model loading, batching, the prompt, the run records) and itself
only, never `src/elm` (structure.md section 6).

## Folders

| Folder | What |
|---|---|
| `docs/designdoc.md` | the design, step by step, and its change log |
| `src/bipo/train/` | the train step: the loss, the trainable vector, the batches, the pairs, the records |
| `src/bipo/tune/` | the tune step: answers with the vector pushed in, the baseline and random directions, the summary |
| `scripts/train/run.py`, `scripts/tune/run.py`, `scripts/tune/summarize.py` | the commands |
| `jobs/` | the job specs the cluster launcher reads |
| `config/experiments/` | `train_rewritten.yaml`, `train_verbatim.yaml` (one per version of the pairs, the known build papers), `train_rewritten_all.yaml` (every build paper: prepared, not decided), `all_build/` (the sub-experiment trained on every build paper: train, tune and test files of the verbatim vector at layer 24, its README.md; job specs in `jobs/all_build/`), `tune_<version>_L<layer>.yaml` (one per trained vector: rewritten at layers 16, 24, 32, 40 and 52, verbatim at 8, 16, 20, 22, 24, 26, 28, 32, 36, 40, 44, 48, 52, 56 and 60), `tune_test_<version>_L<layer>[_m05|_m2].yaml` (the tune step on the test part: one setting, once; `_m05` = strength 0.5, `_m2` = strength 2) |
| `tests/train/` | the tests (tiny random model, no GPU), mirroring `src/` |
| `data/inputs/` | the copied inputs and `manifest.csv` (source, sha256): CAA-2's pairs files, split v3's table and CAA's mean vectors |
| `data/runs/train/`, `data/runs/tune/` | the results, one folder per run (written by code only) |

## How to run

    .venv/bin/python -m pip install -e core --no-deps
    .venv/bin/python -m pip install -e bipo --no-deps
    .venv/bin/python -m pytest -q bipo/tests
    python bipo/scripts/train/run.py --exp train_rewritten.yaml --layer 24     # GPU (an H200: about 77 GB by estimate)
