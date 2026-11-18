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
  (pairs/2026-11-13_qwen3-32b_tune-v3b, 1,833 rows: v3 with 3 rewritten names corrected), pairs_test_v3.jsonl = its test
  pairs (pairs/2026-11-16_qwen3-32b_test-v3c, 3,829 rows, copied 2026-11-16: sha256 as its run card, every test paper of the
  split; v3c = v3 with the rewritten true list of 8 rows corrected, no field the tune step reads changed), caa_vectors_mean_full2_knr.pt,
  manifest.csv. The Hugging Face copy waits for Hugging Face to answer from the laptop (blocked by the network there).
- bipo/jobs/: one train spec per version and layer, one tune spec per trained vector (a single hq task, no shards).

## Decided by the user for the first GPU job (2026-11-12/13)
- Layer 24, the rewritten version, the whole chain (train on build, then tune) at the highest priority; the other
  trainings (layer 24 verbatim, layer 52 both versions) after it, each with its own tune (see Running).
- Tune: strengths 0.5, 1, 2 (the user); that every push of a strength has the epoch-20 vector's length x the strength is
  the assistant's choice, put to the user on 2026-11-13; epochs best-by-eval-loss, 10 and 20 first, more if the
  vector still changes (cos_previous); 4 random directions per strength; all 1,833 tune papers; no CAA setting beside.

## Done (2026-11-13, updated 21:40 EST; W&B project bipo; every GPU job submitted by gpu-jobs after the user's yes)
- Trained, 20 epochs, the known build pairs: rewritten at layers 16, 24 (run rewritten-wb-L24), 32, 40, 52; verbatim at
  24, 32, 36, 40, 44, 48, 52 (36, 44, 48 added by the user on 2026-11-13: job specs and tune files in e67db00).
- Tune runs complete with summaries for all 12 (observations/interventions.md 2026-11-13 bipo-tune-layers): known tune
  papers, epoch 20, strength 1, M per 100 papers: verbatim L24 +6.4, L32 +3.7, L36 +4.2, L40 +4.4, L44 +0.7, L48 +1.1,
  L52 +3.0; rewritten L16 +1.6, L24 +3.9, L32 +2.5, L40 +2.5, L52 +3.4. No BiPO job is queued; the runs since the 15:43
  sync are in the cluster clone and on Hugging Face, not on GitHub (the sync is the user's call, through gpu-jobs).
- The test part is coded in the tune step (0ea41e0, review fixes 7703795: the papers file checked against the split's
  table, old run cards read as tune runs). The user chose the test settings: both layer-24 vectors, epoch 20, strength 1
  (bipo/jobs/tune_test_verbatim_L24.job, tune_test_rewritten_L24.job).
- The meeting page https://claude.ai/artifact/JYr9rcPz3nEuVraq6YdjUP holds a BiPO part (sections 9-13), built by the
  session's scratchpad script from the runs' files; gen-select owns sections 1-8 and merges the BiPO part on its
  publishes; this session answers the comments on sections 9-13. Section 11 ends with a table of all 12 tune runs (published 2026-11-13, version 33); its charts and section 12 show the first four.

## Queued on 2026-11-16 (gpu-jobs, HyperQueue, code 8eaa79d; the user's yes in gpu-jobs' session: "交，test 优先")
- The 11 test runs (rule and list: bipo/docs/designdoc.md, the test part), tasks 69-79, above the trainings: verbatim L24,
  rewritten L24, verbatim L32, L32 x0.5, L36, L40, L48 x0.5, rewritten L16 x2, L32 x2, L40 x0.5, L52; a summary after each.
  Input: pairs_test_v3.jsonl = caa2's test-v3c.
- Eight more verbatim layers (the user, 2026-11-14; the layers are the assistant's pick), trainings with --run-date
  2026-11-14, tasks 61-68 in the order 22, 26, 20, 28, 16, 56, 8, 60; each tune after its training, then its summary.
- To do when they end: read the summaries (and W&B for the trainings), an observations entry, the cross-layer table and the
  test comparison with CAA on the meeting page; the new layers' epoch-20 settings that pass the test rule go to test too.

## Queued on 2026-11-17 (gpu-jobs, HyperQueue)
- all_build (10e1876): train/2026-11-17_qwen3-32b_all-verbatim-L24 hq 90 (priority 200, the user's top priority); its tune
  and test (bipo/jobs/all_build/) follow by script at 199, then summaries and the HF backup (~/elm_logs/bipo_all24.status). Done 2026-11-18: test known 304 -> 302 (-0.09), same as known-only; observations bipo-all-build-verbatim-L24.
- verbatim L22 tests (53cedac): done 2026-11-17, known M per 100 -0.26 (x1), -1.23 (x2); observations 9677a79.
- All 11 earlier tests and the 8 new verbatim tune layers read: observations 41b8d46. Nine more new-layer settings pass the
  test rule (L8 x1, L16 x0.5/x1/x2, L20 x0.5/x1, L26 x1, L28 x0.5/x1): not sent, the user has not decided.
- PopQA (the neighbouring team's dataset, their deliverable5 slides): scoring the trained vectors on it was looked at
  and is on hold (user, 2026-11-17: "popqa 先放一放").

## Waits for others
- code-review cleared 62c98b0..7703795, b421231^..e67db00 and eaf4dea..8eaa79d (2026-11-16, no P0-P2; its P3s done in the
  next commit: the tune numbers of the 36 epoch-20 settings in observations, --pool ta in the job specs' comments, a test of
  a rebuilt papers file and of the split key).
- The Hugging Face copy of bipo/data/inputs: when the laptop reaches Hugging Face again (user: later).

## Pending refactor (noted 2026-11-17, not asked for yet)
- BiPO's loss and pair batches were copied unchanged into core/src/shared_core/llm/preference.py (method-v4, d21b6c6, from bipo/src/bipo/train/loss.py and batches.py at 9fe2177). Switching bipo's imports to shared_core.llm.preference and deleting bipo's copy (code.md reuse rule) waits for the user: raise it when BiPO code is next changed.
