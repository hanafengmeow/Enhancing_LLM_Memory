# caa2 (CAA-2): a steering vector from the model's own generation

Version 3 (CAA, `src/elm`) read its vector from a multiple choice: the state at the answer letter when the true list is
chosen against the false one. At layers 24 and later every build paper's difference points the same way (cosine
0.96-1.00 between citation bins, analysis E7, 2026-11-05), and the direction between a true name and a made-up one in
the model's own answers is nearly orthogonal to it (cosine -0.05 to 0.16). CAA-2 reads its vector from the model's
own generation instead: for each build paper, the true author list (y+) against the model's own greedy answer (y-),
both written after the same open question (x); the per-paper difference of hidden states on y+ and y-, then the mean
(the user, 2026-11-12). The design and its change log: [docs/designdoc.md](docs/designdoc.md).

It imports the core (`core/`, package `shared_core`: the prompt and chat template, the name helpers, run records) and
itself only, never `src/elm` (structure.md section 6). BiPO (`bipo/`, later) copies the pairs file into its own
`data/inputs/` with a sha256 manifest; the two share no code.

## Folders

| Folder | What |
|---|---|
| `docs/designdoc.md` | the design, step by step, and its change log |
| `src/caa2/pairs/` | Step 1: the pairs file (x, y+, y- per paper, both writings, Step 1's scores); CPU only |
| `scripts/pairs/build.py` | the command of Step 1 |
| `config/experiments/` | one file per run setting: `pairs_build_v3.yaml` (the build part), `pairs_tune_v3.yaml` (the tune part), `pairs_test_v3.yaml` (the test part) |
| `config/rewrite_corrections.csv` | the hand corrections of rewritten names the build applies (paper_id, side, produced, corrected, reason) |
| `tests/` | the tests (the Qwen3 tokenizer, no model), mirroring `src/` |
| `data/inputs/` | the copied input files and `manifest.csv` (source, sha256): the papers, Step 1's open answers, split v3 |
| `data/runs/pairs/` | the results, one folder per run (written by code only) |

## How to run

    .venv/bin/python -m pip install -e core --no-deps
    .venv/bin/python -m pip install -e caa2 --no-deps
    .venv/bin/python -m pytest -q caa2/tests
    python caa2/scripts/pairs/build.py --exp pairs_build_v3.yaml          # Step 1 (CPU, the laptop)
