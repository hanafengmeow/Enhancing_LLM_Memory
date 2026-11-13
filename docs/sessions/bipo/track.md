# bipo: track

## Made
- The critique of the coordinator's 2026-11-01 synthesis, Q2 (is BiPO worth doing; ScPO and SIMS read in full):
  side-session notes folder, bipo_critique_2026-11-01.md (outside the repo).
- The BiPO paper (LaTeX source of arXiv 2406.00045, appendix included) and the official code (CaoYuanpu/BiPO at
  cef1d00) read in full on 2026-11-12, every point reported to the user with section or file:line; notes in the
  session's scratchpad only.
- bipo/ (2026-11-12, the user's yes to the layout): the train step (src/bipo/train/: loss, vector, batches, pairs,
  steps, tracking, pipeline, results), scripts/train/run.py, config/experiments/train_rewritten.yaml and
  train_verbatim.yaml, tests/train/ (tiny model, CPU), docs/designdoc.md; its experiments.txt line; README folder map.
  Checks: every bipo test passes; 13 deliberate mistakes each fail a test (scratchpad mutate.py); the authors' own
  get_batch_logps and dpo_loss give the same numbers (scratchpad faithful.py).

## Now
- The train step's commit range goes to the coordinator for code-review.

## Waits for the user
- .gitignore lines for bipo/data/runs/ data files (jsonl, csv, pt), as gen_select's (the user's rule: ask first).
- The layers of the first GPU job; which epochs the tune step compares.
- W&B: the cluster's network check and the upload settings (mlflow session, user).

## Waits for others
- CAA-2's pairs runs on the build part (training) and the tune part (the epoch checks), copied into bipo/data/inputs/
  with CAA's mean vectors (vectors/caa/2026-10-18_qwen3-32b_full2_knr/vectors_mean.pt) and manifest.csv.
