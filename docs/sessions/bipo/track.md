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
- Train step: reviewed twice (357dcd1..1db33a6 cleared after 0448df4; bf7b5c0's fixes in 8ee7595, with code-review).
- bipo/data/inputs/ (user, 2026-11-13: "先进 git 之后 hf"): pairs_build_v3.jsonl (CAA-2's final build pairs run
  pairs/2026-11-13_qwen3-32b_build-v3c, 3,446 rows: 2,829 rewritten and 2,840 verbatim known pairs) and
  caa_vectors_mean_full2_knr.pt, with manifest.csv. In git now; the Hugging Face copy follows (core/scripts/backup.py
  --experiment bipo) once Hugging Face answers again.
- Tune step: settings, answers and summary written with tests (scratchpad, not committed); its pipeline (shards, resume,
  merge) waits for core-builder's move of gen_select's batches/shards helpers into core.

## Decided by the user for the first GPU job (2026-11-12/13)
- Layer 24, the rewritten version, the whole chain (train on build, then tune) at the highest priority; the other
  trainings (layer 24 verbatim, layer 52 both versions) queued after it.
- Tune: strengths 0.5, 1, 2 x the epoch-20 vector's length; epochs best-by-eval-loss, 10 and 20 first, more if the
  vector still changes (cos_previous); 4 random directions per strength; all 1,833 tune papers; no CAA setting beside.

## Waits for others
- caa-next: the tune-part pairs run (all 1,833 tune papers), then its copy as bipo/data/inputs/pairs_tune_v3.jsonl.
- core-builder: batches/shards in core.
- mlflow: wandb in the cluster environment, the network check (W&B stays off in the configs until then).
- gpu-jobs: submission after the user's yes.
