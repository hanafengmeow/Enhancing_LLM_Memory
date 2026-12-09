# choose

The choice question (GPU): per question text with 2 or more options, the options on one line separated by "; ", in
up to n_orders seeded orders (the full run: 8), and the model writes the one it is sure of or "none" (popqa/docs/designdoc.md, choose; the
prompt config/prompts/choose_answer.txt, approved by the user on 2026-12-09). Stored raw; evaluate reads which option
the text names.

| File | What |
|---|---|
| `question.py` | the prompt, the options line, the orders |
| `pipeline.py` | `run_choose`: the merge run, the questions batch by batch (resumable, sharded by text), the run record |
| `results.py` | the file name, every column, the run's README |

Run: `python popqa/scripts/choose/run.py --exp choose_starts_all.yaml [--shard K/N]`.

## Metrics

The columns are listed in `results.py` and in every run's README.md.
