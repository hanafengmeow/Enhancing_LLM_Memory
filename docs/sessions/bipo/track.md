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
- Tune step (2026-11-13): src/bipo/tune/ (settings, answers, pipeline resumable by batch, with shards and merge on
  shared_core.common.answer_runs for an sbatch run, summary), scripts/tune/run.py and summarize.py, one
  tune_<version>_L<layer>.yaml per trained vector, tests; cleared by code-review (through b743dbc..3f3313f).
- bipo/data/inputs/ (in git; user: "先进 git 之后 hf"): pairs_build_v3.jsonl = CAA-2's final build pairs
  (pairs/2026-11-13_qwen3-32b_build-v3d, 3,446 rows), pairs_tune_v3.jsonl = its tune pairs
  (pairs/2026-11-13_qwen3-32b_tune-v3b, 1,833 rows: v3 with 3 rewritten names corrected), caa_vectors_mean_full2_knr.pt,
  manifest.csv. The Hugging Face copy waits for Hugging Face to answer from the laptop (blocked by the network there).
- bipo/jobs/: one train spec per version and layer, one tune spec per trained vector (a single hq task, no shards).

## Decided by the user for the first GPU job (2026-11-12/13)
- Layer 24, the rewritten version, the whole chain (train on build, then tune) at the highest priority; the other
  trainings (layer 24 verbatim, layer 52 both versions) after it, each with its own tune (see Running).
- Tune: strengths 0.5, 1, 2 (the user); that every push of a strength has the epoch-20 vector's length x the strength is
  the assistant's choice, put to the user on 2026-11-13; epochs best-by-eval-loss, 10 and 20 first, more if the
  vector still changes (cos_previous); 4 random directions per strength; all 1,833 tune papers; no CAA setting beside.

## Running (2026-11-13; submitted by gpu-jobs on HyperQueue after the user's yes; W&B project bipo)
- Four trainings, 20 epochs each, the known build pairs: rewritten L24 (hq task 29, run train/2026-11-13_qwen3-32b_rewritten-wb-L24;
  task 28's folder rewritten-L24 without W&B stays incomplete), verbatim L24, rewritten L52, verbatim L52.
- Queued behind them: rewritten L32, L16, L40 (hq tasks 35, 36, 37; job specs b743dbc; submitted by command from
  snapshot 5dff940, default tag, so train/<date>_qwen3-32b_rewritten-L<N>).
- The order (user, 2026-11-13): the layer-24 rewritten chain, then the other three running trainings' chains
  (tune + summary each), then the new layers. Each tune is one resumable hq task, no shards (3f3313f); the four tune
  configs name their train runs (63b1a0c).
- Kept by the user: training on the known build papers only (train_rewritten_all.yaml is not to be submitted); no extra
  layers for the verbatim version until its tune results exist; the W&B overview's hostname stays as it is.

## Waits for others
- gpu-jobs: the cluster clone syncs after its hand-requested worker ends (about 13:00 on 11-13); the tune configs of
  63b1a0c reach the clone then. The tunes are submitted by gpu-jobs after each training completes.
- Tune configs for layers 32, 16, 40: written when their train runs exist and the user wants their tune.
- The Hugging Face copy of bipo/data/inputs: when the laptop reaches Hugging Face again (user: later).
