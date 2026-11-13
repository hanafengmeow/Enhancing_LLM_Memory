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
- Train step: code-done (code-review cleared 357dcd1..1db33a6 with 0448df4, bf7b5c0 with 8ee7595).
- Tune step (2026-11-13): src/bipo/tune/ (settings, answers, pipeline with shards, resume and merge on
  shared_core.common.answer_runs, summary), scripts/tune/run.py and summarize.py, tune_rewritten_L24.yaml, tests; its
  commit range is with code-review.
- bipo/data/inputs/ (in git; user: "先进 git 之后 hf"): pairs_build_v3.jsonl = CAA-2's final build pairs
  (pairs/2026-11-13_qwen3-32b_build-v3d, 3,446 rows), pairs_tune_v3.jsonl = its tune pairs
  (pairs/2026-11-13_qwen3-32b_tune-v3b, 1,833 rows: v3 with 3 rewritten names corrected), caa_vectors_mean_full2_knr.pt,
  manifest.csv. The Hugging Face copy waits for Hugging Face to answer from the laptop (blocked by the network there).
- bipo/jobs/: train_rewritten_L24 (first), tune_rewritten_L24, and the three trainings queued after.

## Decided by the user for the first GPU job (2026-11-12/13)
- Layer 24, the rewritten version, the whole chain (train on build, then tune) at the highest priority; the other
  trainings (layer 24 verbatim, layer 52 both versions) queued after it.
- Tune: strengths 0.5, 1, 2 (the user); that every push of a strength has the epoch-20 vector's length x the strength is
  the assistant's choice, put to the user on 2026-11-13; epochs best-by-eval-loss, 10 and 20 first, more if the
  vector still changes (cos_previous); 4 random directions per strength; all 1,833 tune papers; no CAA setting beside.

## Waits for others
- The coordinator.s word that tune-v3b is the final tune pairs (copied already).
- mlflow: wandb installed in the cluster environment (the lock has it since 3553cf8); then `wandb:` in the train configs
  is switched on (entity hanameow-yf-northeastern-university, online through the cluster's proxy).
- gpu-jobs: submission after the user's yes. After the training: its run id into tune_rewritten_L24.yaml's train_run.
