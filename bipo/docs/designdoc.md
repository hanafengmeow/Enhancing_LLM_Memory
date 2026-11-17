# BiPO: design and change log

The BiPO experiment (Cao et al. 2024, "Personalized Steering of Large Language Models: Versatile Steering Vectors
Through Bi-directional Preference Optimization", NeurIPS 2024, arXiv 2406.00045; code CaoYuanpu/BiPO at cef1d00, read
in full on 2026-11-12). Its role: the supervised baseline of a new method (decisions.md 2026-10-26/27). Every choice
below names its source: the paper (section, equation), the authors' code (file:line), or the user's decision (date).

## The method, as the authors define and code it

For a question x, a wanted answer y+ and an unwanted one y-, a vector v at layer L, and d drawn as +1 or -1 per batch:

    loss = -log sigmoid( d * beta * [ (log p_{dv}(y+) - log p_0(y+)) - (log p_{dv}(y-) - log p_0(y-)) ] )

(Eq. 3; Algorithm 1; bipo_trainer.py:1134, 1145-1146, 1153). log p of an answer = the sum over its tokens, the end
token included (bipo_trainer.py:1282, 897-902). Worked example: log p(y+) -60 -> -50 and log p(y-) -25 -> -28 under +v,
beta 0.1: the margin is 1.0 + 0.3 = 1.3 and the loss -log sigmoid(1.3) = 0.2410; at v = 0 the loss is log 2 = 0.6931.

## Step: train (coded 2026-11-12)

| Choice | Value | Source |
|---|---|---|
| Pairs | y+ = the true author list, y- = the model's own greedy Step 1 answer (filter/2026-10-15_qwen3-32b_v3-measure-a100) | decisions.md 2026-10-07; user 2026-11-01 |
| Two versions, one vector each | verbatim (both as written) and rewritten (both "initial. surname") | user 2026-11-12 ("可以都有") |
| Pairs file | a copy of CAA-2's pairs run (one file for both experiments); the build part for training, the tune part for the epoch checks | user 2026-11-12 |
| Training papers | the known build papers of split v3 (2,829 usable rewritten pairs): train_rewritten.yaml, train_verbatim.yaml. A setting (the experiment file's `groups`) | the assistant's proposal; kept by the user on 2026-11-13 ("暂时不改 保持现在这样"). train_rewritten_all.yaml (every build paper, 3,376 pairs) is prepared, not decided and not submitted |
| Left out, counted | a pair whose two sides are the same text, or with an empty side (a refusal has no names to rewrite) | this code: such a pair cannot move the vector |
| Positions | every position, training and inference | train.py:51-54; paper footnote to Eq. 2; user 2026-11-12 |
| Layer | one per run, a setting (`layer`, or `--layer`); which ones: decided before the GPU job | paper 4.1 and appendix A.2 (CAA's layer); user 2026-11-12 |
| beta, lr, weight decay, batch, warm-up, epochs | 0.1, 5e-4, 0.05, 4 pairs, 100 steps then cosine, 20 | appendix A.3; train.py:68-92 (train.py's own default is 100 epochs, line 92; the 20 is appendix A.3's for the persona and hallucination sets on Llama-2 and the README's `--ckp_epoch 20`) |
| Adam betas and epsilon, gradient clipping | 0.9, 0.999, 1e-8; length 1.0 | transformers' TrainingArguments defaults, which the authors' Trainer applied (train.py:197-216 sets none of them) |
| Start | zeros | Algorithm 1 line 1; train.py:49 |
| Seed | 11; each epoch's order and d draws from the seed and the epoch | train.py:149; the per-epoch rule makes a resumed run equal an uninterrupted one |
| Reference log p | the same model with the vector off, in the same batch | the authors load a second copy (train.py:172-175): the same numbers without 65 GB more |
| Precision | the model in bf16, the vector in float32 (added in bf16), log softmax in float32 | the authors' fp32 does not fit 32B on one card |
| Every epoch | the vector saved (as bipo_trainer.py:1584-1593), the eval pairs' log p under +v and -v, the change of log p(y+) and of log p(y-) separately, the KL under +v, the relative push in two units (vector length / the median hidden-state length over CAA's positions, and over every position), cosines with the previous epoch and with CAA's mean vector, a new-best flag on eval loss | user 2026-11-12 (the logging list; KL, the separate changes, the relative push and the flag added the same day) |
| Every step | the loss, both log p with and without the push, rewards, margin, agree (d * margin > 0), the KL with against without the push over the answers' tokens, the vector's and the gradient's length, the relative push in the two units | user 2026-11-12; KL and the relative push are recorded only, never part of the loss |
| Best epoch | lowest eval loss, recorded as a pointer; the epoch actually used is chosen by M in the tune step | user 2026-11-12 |
| M, H, HR2 | not during training (it generates nothing); in the tune step with its controls | user 2026-11-12 |
| W&B | the step and epoch rows live, the csv the record; the team under the user's account (entity hanameow-yf-northeastern-university, a setting); key read into WANDB_API_KEY (never `wandb login`), files under ~/elm_logs/wandb, fixed run id with resume "allow"; nothing else uploaded but the logged numbers and the training hyperparameters (never paths, file names, hashes or the key file's place): code, git state, system metrics, console output, package list and machine metadata all off (settings) | user 2026-11-12; mlflow's reading of the W&B docs and of wandb 0.31.0's source |

Checked against the authors' code (scratchpad, 2026-11-12): their get_batch_logps and dpo_loss, copied verbatim and run
next to loss.py on the same random tensors: log p identical, the loss within 1.2e-7 for d = +1 and -1.

## Step: tune (coded 2026-11-13)

| Choice | Value | Source |
|---|---|---|
| Papers | every tune paper of split v3 (known 566, notsure 99, recalled 54, unknown 1,114), from a copy of CAA-2's pairs run on the tune part | user 2026-11-12 ("全部") |
| Settings | the unpushed baseline; the vector of epochs best (lowest eval loss), 10 and 20; strengths 0.5, 1, 2; 4 random directions per strength (seeds 1-4, shared_core.stats.directions: CAA's controls) | user 2026-11-12 (option A for the epochs: more are added after training if cos_previous shows the vector still moving) |
| Length of a push | strength x the epoch-20 vector's length, the same for every setting of a strength, so the epochs differ in direction only and share one set of controls | the assistant's choice when coding (2026-11-13), reported to the user, not yet confirmed by them: one control set per strength instead of one per epoch. The alternative, each epoch's vector at its own trained length as the paper applies it, needs controls per epoch |
| Position | every position of the layer, as trained | user 2026-11-12 |
| Answers | greedy, at most 96 tokens, batch 128, scored by the metric panel; the baseline in the same job with the same batches | as CAA's tune (experiment_design.md step 5) |
| No CAA setting beside it | not run | user 2026-11-13 ("暂时不做") |
| Cut, resumed, sharded | resumable by batch and mergeable from shards with shared_core.common.answer_runs (gen_select's code, moved to core for this) | user 2026-11-12 |
| Summary | a CPU run of its own: effects on M (and strict M, H, HR2, Info, names written) against the baseline per group, intervals and test over author blocks with CAA's settings, rescued and lost papers by match level, the controls that reach a vector's effect | experiment_design.md step 5 "Measure"; shared_core.stats |
| Not coded | the label-shuffled BiPO control (one more training), added if this run shows a gain | user 2026-11-12 ("好") |

## The test part (coded 2026-11-13, in the tune step)

| Choice | Value | Source |
|---|---|---|
| Where | the tune step with `part: test`, runs under data/runs/tune/ with a `test-` tag | as CAA, whose steer stage runs its tune and its test part (steer/2026-10-22_qwen3-32b_test_full2_knr_L24) |
| Rule | one epoch and one strength per experiment, every test paper, no `--limit`, the same vector (train run, epoch) at the same strength answered once on a split's test part (a refusal in code: pipeline.check_test_part, keyed on the split's sha256 as CAA's) | docs/experiment_design.md step 7 (user 2026-10-22) |
| Settings | first (2026-11-13): layer 24, epoch 20, strength 1, the verbatim and the rewritten vector (two test runs); 20 random directions (seeds 1-20, CAA's test) and the baseline in the same job; 84,238 answers each. Chosen on tune: on the 566 known tune papers only the strength-1 row has an M interval above 0 and above all 4 random directions (rewritten +3.9 per 100 papers, +1.1 to +6.7; verbatim +6.4, +2.5 to +10.4); the three epochs of that row do not differ (intervals overlap), epoch 20 is the paper's own choice | proposed by the assistant with the full tune grid; user 2026-11-13 ("可以") |
| More settings (2026-11-14) | every tune setting that is good by one rule, each its own test run of 84,238 answers: epoch 20 (the paper's choice, so no epoch is picked on tune), any of the three strengths, on the 566 known tune papers an M interval above 0 and no random direction of its strength reaching it. 11 of the 36 epoch-20 settings of the 12 tune runs pass (M per 100 known tune papers): verbatim L24 x1 +6.36, L40 x1 +4.42, L36 x1 +4.24, L48 x0.5 +4.06, L32 x0.5 +3.89, L32 x1 +3.71; rewritten L16 x2 +4.42, L24 x1 +3.89, L40 x0.5 +3.71, L32 x2 +3.36, L52 x1 +3.36 (tune_test_<version>_L<layer>[_m05|_m2].yaml). The verbatim layers added on 2026-11-14 are held to the same rule after their tune runs: layer 22 (2026-11-16) passes at x1 +4.42 and x2 +6.18 (both above all 4 random directions; tune_test_verbatim_L22[_m2].yaml), so 13 settings go to test. Tune ranks them: verbatim L24 x1 is the tune-best and stays the headline; the test reports all, with their count | the rule and the list are the assistant's; user 2026-11-14 ("test 把 tune 结果比较好的都跑吧") |
| Papers | bipo/data/inputs/pairs_test_v3.jsonl, a copy of CAA-2's pairs run on the test part (pairs/2026-11-16_qwen3-32b_test-v3c, the build with the 32 corrections the user approved: 3,829 rows, known 2,274, notsure 398, recalled 51, unknown 1,106; copied 2026-11-16, manifest.csv; the step reads a row's x_text, authors, part, group and block only, never y_plus, y_minus or the rewritten forms, so test-v3 (the first copy), test-v3b and test-v3c give the same answers and scores: they differ in the rewritten true list of 8 rows only); checked against the split's table (bipo/data/inputs/split_v3.csv, a copy of data/splits/v3/split.csv): every row of the test part, and every test paper of the split in the file | user 2026-11-13; code-review 2026-11-13 (CAA takes the test part from the split itself) |

## Open
- The layers of the first GPU job; which epochs the tune step compares (proposed: the best by eval loss, 10 and 20).
- W&B: the cluster's network and the upload settings (mlflow session, user).

## Changes
- 2026-11-17: sub-experiment all_build (user: "可以训练一个 24 层看下效果 用不改写 直接完整跑完 训练 validate 还有测试",
  "必须和之前的实验分开来 单独一个文件夹"; the sub-folder over a new root folder: user's choice): the verbatim vector at
  layer 24 trained on every build paper (known + notsure + recalled, 3,446) and checked on the tune papers of the same
  groups, then its tune run and one test setting fixed beforehand (epoch 20, strength 1, as the known-only headline),
  in bipo/config/experiments/all_build/ (README.md) and bipo/jobs/all_build/; run folders all-verbatim-L24 and
  test-all-verbatim-L24. Why: none of the 11 known-only test settings kept its tune gain (observations 2026-11-17
  bipo-test-all-11). The loaders find <sub-folder>/<name>; tests/test_experiments.py allows one sub-folder level with
  a README.md.
- 2026-11-14: the verbatim version at eight more layers (user: "24 层周围再试试", "再浅层和深层都试试"): 20, 22, 26, 28
  around 24 (the layer with the most extra true names on tune, +6.36 per 100 known papers), 8 and 16 below and 56 and
  60 above the trained range 24-52; the layers and the choice of the verbatim version only are the assistant's (the
  rewritten version's full-name gain is +0.7 to +0.9 per 100 at every trained layer). Job specs train_verbatim_L<N>.job
  and tune_verbatim_L<N>.job, tune files naming train/2026-11-14_qwen3-32b_verbatim-L<N> (submitted with --run-date 2026-11-14).
- 2026-11-14: the test settings widened (user: "test 把 tune 结果比较好的都跑吧"): the 11 epoch-20 tune settings whose
  known-M interval is above 0 and that no random direction reaches (the test part's table); nine new test files and job specs.
- 2026-11-13: job specs and tune files for the verbatim version at layers 36, 44 and 48 (user: "要"). On the 560 held-out
  known tune pairs every training number orders the layers 16 < 24 < 32 < 40 and layer 52 falls back, in both versions
  (rewritten at epoch 20: eval loss 0.518, 0.499, 0.478, 0.408, 0.556; change of log p(y+) under +v 3.47, 3.50, 4.08,
  4.47, 2.64; verbatim at epoch 6, layers 24, 32, 40, 52: 0.266, 0.254, 0.165, 0.322 and 5.92, 6.91, 8.60, 5.08), at
  one relative length of the vector (about 12% of the layer's state at layers 16-40, 5% at 52); the KL under +v is
  about 3 times layer 24's at layer 40. Whether more true names are written is the tune step's to say. The tune files
  name train/2026-11-13_qwen3-32b_verbatim-L<N> and are corrected if the trainings start on another day.
- 2026-11-13: job specs and tune files for the verbatim version at layers 32 and 40 (the user asked whether the verbatim
  version should get other layers: its layer-24 vector has the largest tune gain, +6.4 per 100 known papers, and among the
  rewritten vectors the eval loss is lowest at layers 40 and 32); the tune files name train/2026-11-13_qwen3-32b_verbatim-L<N>
  and are corrected if the trainings start on another day. Submitted only after the user's yes.
- 2026-11-13: the test settings decided (user: "可以"): both layer-24 vectors, epoch 20, strength 1 (the test part's table).
- 2026-11-13 (code-review of 84f032f..62c98b0): the papers file is checked against the split's table (experiment key `split`;
  rows of another part and a test file short of a test paper are refused); the test rule is keyed on the split, not on the
  papers file; a run card written before the part and the split were recorded (the four first tune runs) is read as a tune
  run on today's split, so it resumes and a complete one says nothing to do; split_v3.csv copied into bipo/data/inputs.
- 2026-11-13: tune files and job specs for the rewritten vectors at layers 32, 16 and 40 (user: "要"), the settings of the
  other tune files; each is submitted when its training is complete.
- 2026-11-13: the test part coded inside the tune step (experiment key `part`; check_test_part refuses a second run of a
  setting on the test papers), two test experiment files and job specs for layer 24; the four tune files say `part: tune`.
- 2026-11-13: how the authors pick the vector they report, read again (appendix A.3 and E, README, prompting_with_steering.py:13-16, 74):
  a fixed number of epochs per data set (20, 5, 10 or 1), the last epoch's vector, multiplier x that vector (1 and 2 shown), no
  held-out selection; train.py's default of 100 epochs is not what the paper reports. Our tune covers it (epoch 20 at 1x and 2x).
- 2026-11-13: every running training gets its complete chain (user): tune configs and job specs for the verbatim
  vector at layer 24 and both versions at layer 52 (tune_verbatim_L24, tune_rewritten_L52, tune_verbatim_L52; the
  settings of tune_rewritten_L24), and tune_rewritten_L24.yaml names its train run (rewritten-wb-L24). Order of the
  GPU work (user): the layer-24 rewritten chain, then the other three chains, then the new layers 32, 16, 40.
- 2026-11-13: job specs for three more layers of the rewritten version, 16, 32 and 40 (bipo/jobs/train_rewritten_L16.job,
  _L32, _L40; with 24 and 52 they cover a quarter to four fifths of the 64 layers), on the user's question whether
  to add layers while the four trainings (rewritten and verbatim at 24 and 52) ran; submitted only after the user's yes.
- 2026-11-13: training papers stay the known build papers (user: "暂时不改 保持现在这样"). The assistant had read the
  user's question about it as a wish for every build paper and prepared train_rewritten_all.yaml and its job spec
  (c8f0848); they stay as an option, not decided, not submitted.
- 2026-11-13: the tune step coded (settings, answers, pipeline with shards and resume, summary); the training inputs
  copied (CAA-2's final build pairs, CAA's mean vectors).
- 2026-11-13: the relative push recorded in two units (user: "好"): rel_norm against the median hidden-state length at
  the last question token and the answer tokens (CAA's typical-norm positions) and rel_norm_all against the median over
  every position the vector is added to; the first version divided by a mean over every token and called it CAA's unit.
- 2026-11-12: code-review of bf7b5c0: W&B gets only the training hyperparameters as its config (it was given the whole
  settings, paths and hashes included); tests of the KL's direction and weighting, the hidden length before the push,
  the epoch's relative push and the new-best flag after a resume.
- 2026-11-12: recorded besides (user): KL with the push against without it (every step, every epoch under +v), the
  change of log p(y+) and log p(y-) separately on the eval pairs, the relative push, the eval-loss new-best flag (also
  W&B's summary minimum). The loss is unchanged.
- 2026-11-12: code-review of 357dcd1..1db33a6: tests pin d in the forward and both signs, the -v epoch check, a torn
  last line on resume; two checks that could not fail removed.
- 2026-11-12: the train step coded (loss, vector, batches, pairs, steps, tracking, pipeline, results), its tests and
  13 deliberate mistakes each caught by a test.
