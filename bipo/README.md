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
| `scripts/train/run.py` | the command of the train step |
| `config/experiments/` | `train_rewritten.yaml`, `train_verbatim.yaml`: one per version of the pairs |
| `tests/train/` | the tests (tiny random model, no GPU), mirroring `src/` |
| `data/inputs/` | the copied inputs and `manifest.csv` (source, sha256): CAA-2's pairs files and CAA's mean vectors |
| `data/runs/train/` | the results, one folder per version and layer (written by code only) |

## How to run

    .venv/bin/python -m pip install -e core --no-deps
    .venv/bin/python -m pip install -e bipo --no-deps
    .venv/bin/python -m pytest -q bipo/tests
    python bipo/scripts/train/run.py --exp train_rewritten.yaml --layer 24     # GPU (an H200: about 77 GB by estimate)
