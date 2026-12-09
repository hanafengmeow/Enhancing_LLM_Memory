# popqa: the two methods on single-answer fact questions

starts_choice's method (32 forced answer starts, then the model picks among its own answers) and gen_select's
(sampled answers, then the model picks) run on questions whose answer is one short fact, instead of paper
authorship: PopQA (Mallen et al. 2023, all 14,267 questions) and LongTailQA's three parts (the 460 rewritten PopQA
questions, EntityQuestions' 2,882, WITQA's 2,256). The design, what is decided and open, and the change log:
[docs/designdoc.md](docs/designdoc.md); the facts of the data: docs/discussions/popqa/dataset_facts.md.

It imports the core (`shared_core`: the run records, the batch-by-batch writing, the chat template, the model
loading) and itself only. The model code it shares with starts_choice and gen_select is a copy in
`src/popqa/common/` (the user, 2026-12-09), so those experiments stay untouched.

## Folders

| Folder | What |
|---|---|
| `docs/designdoc.md` | the design and the change log |
| `src/popqa/common/` | the question reader, the open question, the experiment files, the run plumbing, the forward score, and the model code copied from starts_choice (decoding.py) and gen_select (sampling.py) |
| `src/popqa/greedy/` | GPU: the direct answer per distinct question text (the baseline) |
| `src/popqa/answer/` | GPU: 32 forced starts per distinct question text |
| `src/popqa/sample/` | GPU: sampled answers per distinct question text, one temperature a run |
| `scripts/<step>/run.py` | the commands |
| `config/prompts/open_question.json` | the open question |
| `config/experiments/` | greedy_all, answer_starts_all, sample_t07/t10/t13/t16_n100 |
| `tests/` | the tests (a tiny random model, no GPU), mirroring `src/` |
| `data/inputs/` | the four data files as downloaded and `manifest.csv` (source URL, sha256) |
| `data/runs/` | the results, one folder per run (written by code only) |

The judge, merge, choose and evaluate steps are not written yet (designdoc, Steps). No run has been made.

## How to run (each GPU run only on the user's yes; the smoke run of 200 texts first)

    python popqa/scripts/greedy/run.py --exp greedy_all.yaml --limit 200
    python popqa/scripts/answer/run.py --exp answer_starts_all.yaml --limit 200
    python popqa/scripts/sample/run.py --exp sample_t07_n100.yaml --limit 200

Tests: `PYTHONPATH=core/src:popqa/src .venv/bin/python -m pytest -q popqa/tests`.
