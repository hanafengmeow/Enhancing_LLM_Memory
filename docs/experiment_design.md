# Experiment design (as decided and as built)

## Rules for this file
- Read this file before discussing an experiment or writing the next one, and check every fact you use against
  the runs, splits and results it names (user, 2026-10-18).
- It holds the current design only: what each step builds, from what, what it computed, who uses it, and what is
  decided or still open. Plans that were dropped are not kept here (git keeps them); ideas not in the design go to
  docs/next_steps.md.
- Every change adds one line to "Changes" below (date, what changed, why), newest first, in the same commit as the
  change. Numbers say which run or split they come from; an estimate says "estimate".
- "This round" below is what runs now and what was decided; check it before proposing a next step, and never offer
  a decided item as new (user, 2026-10-18: "不要一直重复同样的问题").

## This round (updated 2026-10-18)

| | |
|---|---|
| Runs now | Steering on tune of ONE source: known + notsure + recalled (vectors/caa/2026-10-18_qwen3-32b_full2_knr), all 4 aggregations, 6 strengths, 4 random + 1 shuffled per cell, all 1,833 tune papers, batch 128, cell by cell, in two runs (user, 2026-10-19): (a) the A100 run steer/2026-10-18_qwen3-32b_full2_knr (tag full2_knr) keeps its 11 finished layers 0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56 and finishes layer 28 (shards 1, 3, 4, one 2-h task each); (b) the H200 run tag full2_knr_h200 (config/experiments/steer_full_h200.yaml) takes the other 52 layers (layer 24 is not run again: user, 2026-10-20), its own baseline and controls on the same card, layers 26, 22, 60 first, then the rest coarse to fine; 4 single-H200 shards on partition gpu-short in 2-hour tasks (docs/runs/gpu_log.md) |
| Not this round (decided) | steering of the sources known and known + notsure: decided only after this round's results (at layers 24+ their mean vectors point the same way as this source's, cosine 1.00, step 4); vLLM: tested after this round (user); other push positions (next_steps.md) |
| Done for it | Step 1, labels, gap, split v3, vectors (first build and the second build with wider wmean taus) |
| Decided, not to ask again | every layer and every tune paper (user: full scan); strengths 1, 2, 4, 6, 8, 16 x natural norm; 4 random + 1 shuffled per cell, each cell judged against its own 5 controls (no pooling over layers: user, 2026-10-19); batch 128; cell-by-cell order, the layers next to 24 first in the H200 run (user, 2026-10-19); wmean taus up to 16 (picks 8); A100 80GB for the run full2_knr, the H200 for the separate run full2_knr_h200 with its own baseline (user, 2026-10-19: the A100 queue moved to 16:50-20:50 while H200 cards were free; one card type per run, so every comparison stays within one card), 4 single-card shards, not pinned to nodes (user: option B; two shards on one node may kill each other when one ends, the chain resumes); no screening, no vector checks, no speed test, no smoke test for the H200 run (user, 2026-10-19); the tune choice is made after the data (step 6; no prereg.md since 2026-10-22) |
| Open | how many random directions a chosen cell gets at test (step 7) |

## Changes
- 2026-10-27: the CAA test's official statistics are those of evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24 (tests.csv, paired bootstrap over 1,520 author blocks): known M +0.48 per 100 papers, 95% CI -0.58 to +1.52, p 0.44; strict M +0.26, -0.11 to +0.59. The intervals in the 2026-10-23 line (-0.66 to +1.58, -0.08 to +1.59, -0.22 to +0.70) were computed ad hoc over papers, not author blocks, and no run file holds them (found by the code review of 2026-10-27, DOC-1).
- 2026-10-26: step 1's HR2 written as the prior work defines it and the code computes it, (H + U) / (M + H + U) (Zhong et al. Eq. 2, 1 minus the Jaccard similarity; user: "must match the prior work"); the text said H / names written. A doc error only: every run and table used the right formula.
- 2026-10-23: the CAA test ran (steer/2026-10-22_qwen3-32b_test_full2_knr_L24, 3,829 test papers): on the 2,274 known papers the setting's effect on M is +0.48 per 100 papers (95% paired bootstrap over papers -0.66 to +1.58; tune +4.2, 2.1 to 6.9), +0.75 above the mean of its 21 controls (-0.08 to +1.59); it ranks above all 21 controls on M and Info; rescued 49 / lost 36 papers (controls 31-47 / 34-51); strict M +0.26 (-0.22 to +0.70). The tune gain did not replicate at its size (step 7). Intervals superseded by the 2026-10-27 line; the "+0.75 above the mean of its 21 controls" is the mean of tests.csv's 21 paired differences against the controls; its interval -0.08 to +1.59 is in no run file.
- 2026-10-22: the test rule replaced (user, 2026-10-22; steps 6 and 7): the test part of a split may be run by any
  experiment that names exactly one real +v setting in grid.settings, the same setting id is never run twice on the
  test part of the same split, and nothing else is required (no prereg.md, no success criterion fixed beforehand:
  the test reports every number, the wording comes after). Why: (1) the old "once per split" refusal would have
  refused version 4's method on the same test papers, where CAA's test run is its baseline; (2) the old test path
  needed prereg filled and grid.settings together with from_run (a complete tune run), and no complete tune run
  exists (the A100 run full2_knr stopped at 12 of 64 layers, never merged; the H200 run excludes layer 24); (3) the
  user dropped pre-registered success criteria. Code: steer check_test_part and expand_grid (a fresh grid with
  settings is cut to the named setting and its cell's controls), evaluate test_headline (the test run's one setting
  is the headline); prereg.md is optional (docs/discussions/caa/prereg.md); the test config no longer names it.
- 2026-10-22: the test config written, config/experiments/steer_test_full2_knr_L24.yaml, after the tune look at layer
  24 (analysis steer-partial-full2_knr-5: the mean vector at 2x beat its 5 controls on M and Info there, its
  neighbours did not): the one setting real-c1-mean-L24-a0.1544-p1gen-plus on every test paper of split v3, with 20
  random directions per chosen cell at test (user, 2026-10-22; step 7's open point closed, p can reach 1/21).
  Prepared, not submitted: prereg.md is not filled, and the code refuses the test part until it is.
- 2026-10-22: the evaluate stage adds, per setting, the per-bin means with bootstrap intervals and the curves with
  error bars (bin_intervals.csv, figures/; the advisor asked for intervals on the bin curves) and the rescued and
  lost papers with the rescued counted by match level L1-L4 (rescues.csv; the per-paper check of layer 24 on
  2026-10-21 found most rescues to be surname + initial matches, L4, and the table makes that check routine);
  step 5 "Measure" says so. No run changes.
- 2026-10-21: wmean refuses when no tau keeps half the papers (the code used the largest tau silently and recorded
  the rule as met; found by the review of that day); the full2 runs are unaffected (tau 8 kept 57%). Removed from "Open".
- 2026-10-20: the H200 run does not run layer 24 again (52 layers, not 53) and runs layers 26, 22, 60 first (two
  neighbours of 24, then a far layer), on partition gpu-short in 2-hour tasks, which start within hours where
  partition gpu took days (user, 2026-10-20; config/experiments/steer_full_h200.yaml). "This round" row (b) says so
  since 2026-10-21 (the review of that day found the two out of step).
- 2026-10-19: the steering split into two runs (user): the A100 run full2_knr keeps 11 layers and finishes 28; a new
  H200 run full2_knr_h200 takes the other 53 layers and 24 again, with its own baseline, the layers next to 24 first
  (grid.first_layers); each cell judged against its own 5 controls, no pooling over layers (user). Found the same
  day: a resubmission on another day starts a new run folder (submit.sh --run-date now continues a run).
- 2026-10-18: random directions per cell 9 -> 4 (+ 1 shuffled; a cell is judged against the controls of the same
  strength pooled over the layers within 2 of it), batch 64 -> 128, settings run cell by cell with the layers coarse
  to fine, so finished cells can be read with their controls while the run goes on (user). 3,456 settings x 1,833
  papers = about 6.33 million answers; the first jobs measured 0.24 s an answer at batch 64 on an A100.
- 2026-10-18: steering of known + notsure + recalled submitted (H200 x 4, packed); "This round" added at the top. Found:
  at layers 24+ mean, median and wmean of a source, and the means of the 3 sources, point the same way (cosine
  0.99-1.00); at layers 0-16 they differ (step 4).
- 2026-10-18: random directions per cell cut from 19 to 9 (user, to save 42% of the answers): a vector above all 10
  controls of its cell has p = 1/11, so tune ranks and test confirms; at test the chosen cells get more random
  directions (open). Steering on one card type for the whole run (finally the A100 80GB: the H200 queue was about 2 days).
- 2026-10-18: wmean's taus widened to 0.5, 1, 2, 4, 8, 16 (user); the 3 vectors runs built again from the same
  differences (vectors_full2_knr/_kn/_k.yaml), and steering reads those. vLLM waits until this round of steering
  ends (user).
- 2026-10-18: steps 3, 3.5 and 4 ran (docs/runs/gpu_log.md Round 3): gap on all 9,108 papers, the label run with the
  margins (groups unchanged), split v3, the 3 vectors runs. Found: wmean rests on 3.6-5.5 effective papers (its taus
  0.5, 1, 2 are too small for margins of sd 5.7); open below.
- 2026-10-18: the speed corrected: the pilots took 0.42 s per answer at batch 16 with the model load (c_low and b: 3,430 answers in 24 min each), not 0.8 s, so about 2,000 GPU hours a source, not 3,750 (found by the vLLM research agent, checked against the run cards).
- 2026-10-18: the answers' size measured (23 GB a source plain, 2 GB compressed) and the run sheet written
  (docs/runs/full_design.md); configs vectors_full_knr/_kn/_k.yaml and steer_full.yaml.
- 2026-10-18: strength unit corrected (every vector is scaled to length 1 and pushed with multiples of the natural
  norm of its source's mean vector, plan v3 6.2: the 4 aggregations of a cell are pushed equally hard; user: A);
  controls per cell 19 random directions + 1 label-shuffled vector, shared by the 4 aggregations of the cell (user;
  Dunnett 1955, the square-root rule, and 1/(m+1) as the smallest p, docs/references/README.md); generation batch
  64; vectors without checks (`checks: false`); the first steering run takes all 4 aggregations, wmean included
  (the vectors are built after gap); the cost estimates redone.
- 2026-10-18: push position decided: p1_and_generated, as in CAA (user); the other positions are in next_steps.md.
- 2026-10-18: written with the user (session c133bf88). The full design replaces plan v3's screens: a new split with
  notsure and half of recalled in build; 12 vectors (3 paper combinations x 4 aggregations, every bin); every layer,
  6 strengths, 4 random directions and 1 label-shuffled vector per cell, on every tune paper; no screening, no
  vector checks before steering, no speed test. The groups use the new names (renamed on 2026-10-18).

## Step 1: ask the model (done)
Run filter/2026-10-15_qwen3-32b_v3-measure-a100 (Qwen3-32B, bf16, A100 80GB), all 9,108 papers.

| What | How | Used by |
|---|---|---|
| Open question | "Who are the authors of <title>?", greedy, 96 tokens; scored by the metric panel: M = true authors named, H = made-up names, HR2 = (H + U) / (M + H + U), U = true authors not named (1 minus the Jaccard similarity; Zhong et al. Eq. 2, the prior work's definition, which the code uses), Info = M / true authors | step 2 |
| Multiple choice (kind team) | the true list against the real teams of 3 other papers (same field, similar team size, citation bin and year), in 4 orders of the options; a = orders won (0-4) | step 2 |
| Second draw (kind team_b, 500 papers), noise re-run (400 papers one at a time: 45.5% other text, 2 of 400 with another M) | reported only | nobody |

## Step 2: four groups (done)
Run label/2026-10-15_qwen3-32b_v3_pilot, column `group` (the plain rule).

| Group | Rule | Papers |
|---|---|---|
| recalled | HR2 <= 0.5 (the multiple choice is not used; 98.1% of these papers pass it, which checks the multiple choice) | 214 |
| known | HR2 > 0.5 and a >= 3 (a pure guesser: 5.1%) | 5,680 |
| notsure | HR2 > 0.5 and a = 2 (a pure guesser: 21%) | 994 |
| unknown | HR2 > 0.5 and a <= 1 (a pure guesser: 74%) | 2,220 |

Caveat: in the low citation bins a fixed preference for one team gives a = 4 for 25% of papers (bin 0-2 passes 38.6%).

## Step 3: split into build / tune / test (done: data/splits/v3)
build = the papers the vectors are computed from; tune = every setting is run here; test = the chosen settings run
once, on papers never used. Per citation bin, seeded; papers whose authors share a key (surname + first initial +
field) stay in one part (kept, user 2026-10-18). A build paper is never evaluated.

| Group | build | tune | test |
|---|---|---|---|
| known | 50% | 10% | 40% |
| notsure | 50% | 10% | 40% |
| recalled | 50% | 25% | 25% |
| unknown | -- | 50% | 50% |

Split v3 (from label/2026-10-18_qwen3-32b_v3, the floor check overridden as before): build 3,446, tune 1,833 (known
566, notsure 99, recalled 54, unknown 1,114), test 3,829. Split v2-pilot (build = known only) was
for the pilot and is not used by this design.

## Step 3.5: gap (done: gap/2026-10-18_qwen3-32b_v3-candidates)
For every paper, the open question followed by candidate answers: the true list and the real teams of 19 other
papers; the model's log probability of each (no generation). margin = log p(true) minus the mean of the 19, in 4
forms (`margin_pos1`, `margin_all`, `margin_any_first`, `own_margin`). Used by: the wmean aggregation (`margin_all`).
Result: 9,108 papers, 222,604 candidate lists; the true list has the best log p of the 20 for 38.1% of papers (chance
5%), from 17.0% in bin 0-2 to 88.5% in bin 4097+; margin_all of the build papers: median 7.4, sd 5.7, max 31.2.

## Step 4: vectors (done: vectors/caa/2026-10-18_qwen3-32b_full_knr, _kn, _k)
Per build paper, the C1 (CAA) difference: a 2-option question (true list, false list) with the answer letter written,
4 texts (true at A answered A; true at A answered B; true at B answered B; true at B answered A), the state at the
letter at every layer, (1 - 2) + (3 - 4), averaged over the paper's 3 false lists. Computed once on the GPU for
every build paper; the vectors are averages of these differences, on the CPU.

| Papers averaged | Aggregations |
|---|---|
| known | mean, median, pca, wmean |
| known + notsure | mean, median, pca, wmean |
| known + notsure + recalled | mean, median, pca, wmean |

12 vectors, every citation bin; label-shuffled vectors for each paper combination as the null. No vector checks
before steering (advisor, 2026-10-15): the vectors run skips the tune states and the checks (`checks: false`).
Each paper combination is its own vectors run (a steering run reads one vectors run per method): the largest
(known + notsure + recalled) computes the differences on the GPU, the other two read them (CPU only). The vectors
are built after gap, so wmean is there from the start. Built: knr 3,446 papers (GPU, 56 min), kn 3,337 and k 2,840
(CPU, from knr's differences); each 4 aggregations x 64 layers + 10 shuffled. Their wmean rested on 3.6-5.5
effective papers (taus 0.5, 1, 2 too small for build margins of sd 5.7; tau 8 keeps 57%), so the taus were widened
(user, 2026-10-18) and the 3 runs built again from the same differences: vectors/caa/<date>_qwen3-32b_full2_knr,
_full2_kn, _full2_k, the runs steering reads.
Found (2026-10-18, cosine per layer with the mean vector of known + notsure + recalled, second build): at layers 24+
wmean 0.99-1.00, median 1.00, the mean of known alone 1.00, of known + notsure 1.00, pca 0.47-0.97; at layers 0-16
wmean 0.47-0.91, median 0.11-0.43, pca 0.04-0.29, known alone 0.58-0.92. So at layers 24+ almost every paper's
difference points the same way: weights, medians or other groups give the same direction; the pilot found the same
(its low- and mid-bin vectors: cosine 0.993-1.000 at layers 24+) and no stable signal at layer 16.

## Step 5: steering on tune, full (needs configs)

| | Decided |
|---|---|
| Vectors | the 12 of step 4 |
| Layers | all 64 |
| Strengths | 1, 2, 4, 6, 8, 16 times the natural norm of the source's mean vector at the layer: every vector is scaled to length 1 first, so the 4 aggregations of a cell are pushed equally hard and differ only in direction (plan v3 6.2; user, 2026-10-18) |
| Position | p1_and_generated: the last prompt token and every generated token, as in CAA (user, 2026-10-18) |
| Per cell (layer x strength) | the 4 vectors of the source, plus 4 random directions of the same norm and 1 label-shuffled vector, shared by the 4 vectors (the standard design for several treatments against one control, Dunnett 1955). 4, not 19 or 9 (user, 2026-10-18): a cell's own 5 controls give p >= 1/6, so a cell is judged against the controls of the same strength pooled over the layers within 2 of it (25 controls), after checking that the controls' effects do not change with the layer there; tune ranks the settings and test confirms them; the seeds are 1..4, so more directions can be added to a chosen cell without redoing these |
| Papers | every tune paper (about 1,830) |
| Measure | the open question with the push, the full answer (96 tokens), the panel (M, Info, H, names); one unpushed answer per paper as the baseline, in the same job at the same batch size; and, from the evaluate stage, bootstrap intervals per citation bin, the curves with error bars, and the rescued/lost papers per setting with the rescued by match level L1-L4 (bin_intervals.csv, figures/, rescues.csv, 2026-10-22) |
| Batch | 128 answers per forward pass (user, 2026-10-18; 64 measured 0.24 s an answer on an A100; the model 65.5 GB, KV cache about 6.5 GB by estimate) |
| Order | all 12 vectors built first; this round steers only known + notsure + recalled, with mean, median, pca and wmean; known and known + notsure are decided after its results |
| Speed test | none: the first job's log gives the real speed |

Size of one source (one steering run): 64 layers x 6 strengths = 384 cells x (4 vectors + 4 random + 1 shuffled) =
3,456 settings x 1,833 tune papers = about 6.33 million answers; at the 0.24 s per answer measured at batch 64 on an
A100 (the first jobs, 2026-10-18) about 420 GPU hours, about 4.4 days on 4 cards; batch 128 should be faster (not
measured); the pilots took 0.42 s at batch 16, model load included (measured: steer/2026-10-15_qwen3-32b_v3_pilot_c_low and _b, 3,430 answers each in 24 min, run.json created to updated; batch 64 should be faster, not measured). Three sources: about 3,450 GPU hours (the H200 should be faster, not measured).
It runs as 4 shards at once, each a chain of 8-hour jobs (partition gpu's limit) that resume it (docs/runs/full_design.md
5). The answers: about 1,350 bytes a row (measured on the strength sweep), so about 13 GB a source plain and about
1.1 GB compressed (12 times, measured): a complete run keeps answers.jsonl.gz in the cluster's clone; the summaries go
to git. The cut-off table, the effects and the merge read the rows as streams.

## Step 6: choose on tune
Decided after the tune data are in (user, 2026-10-18): the statistics and the choice are made then. No success
criterion is fixed before the test and no pre-registration file is required (user, 2026-10-22): the test reports every
number and the wording comes after; the setting sent to test is the one id in the test experiment's grid.settings
(step 7). docs/discussions/caa/prereg.md stays as an optional record.

## Step 7: test, once
The chosen settings, once each, on the test papers.

Decided (user, 2026-10-22): a chosen cell gets 20 random directions at test (seeds 1..20; the first 4 are the tune
run's directions) and 1 label-shuffled vector, so p can reach 1/21, with the baseline in the same job at the same
batch size. The config for version 3 (CAA): config/experiments/steer_test_full2_knr_L24.yaml, the one setting
real-c1-mean-L24-a0.1544-p1gen-plus (the mean vector of known + notsure + recalled, layer 24, 2x the natural norm,
+v, p1_and_generated) on every test paper of split v3 (3,829); it is prepared, not submitted. The test rule (user,
2026-10-22; steer pipeline.check_test_part): the test part of a split may be run by any experiment that names exactly
one real +v setting in grid.settings; the same setting id is never run twice on the test part of the same split (a
complete full test run of the split that holds it refuses the run); nothing else is required. So version 4's method is
tested on the same test papers later, with this CAA run as its baseline. The evaluate stage's headline of a test run
is that one setting (never the largest effect).

## Open
- Rename the label check `known_positive` to `recalled_pass`: decided, done with the next code (next_steps.md).
