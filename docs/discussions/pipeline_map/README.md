# Pipeline map: what each step builds, from what, and who uses it

**Status:** started 2026-10-18 with the user (session c133bf88), steps 1-3 first. One page that says, step by step,
what is built, how, what it computed, whether a later step uses it and for what, and what is done, decided or
only proposed. Details stay in each stage's README (linked); numbers come from the runs named.

Group names: renamed on 2026-10-18 (user). Old name in finished runs -> new name:
target -> **known**, control -> **unknown**, excluded -> **notsure**, guard -> **recalled**.

## Step 1: ask the model (done)

| What | How | Result (Qwen3-32B, A100, run filter/2026-10-15_qwen3-32b_v3-measure-a100) | Used later by |
|---|---|---|---|
| Open question | "Who are the authors of <title>?", greedy, 96 tokens; scored by the metric panel (M = true authors named, H = made-up names, HR2 = H / names written) | 9,108 answers | Step 2 (recall level), analysis A-C |
| Multiple choice, kind team | the true list vs the real teams of 3 other papers (same field, similar team size, citation bin, year), 4 orders of the options; a = orders won | 36,432 orders (9,108 x 4) | Step 2 (a, p_true), analysis D |
| Multiple choice, kind team_b | the same with a second draw of the 3 false teams, 500 sampled papers | 2,000 orders | reported only (`strong_both`); not used by steering (user, 2026-10-17) |
| Noise re-run | 400 papers answered again one at a time | 45.5% other text | reported only (analysis C3) |

## Step 2: four groups per paper (done)

Rule (stages/label/README.md), in this order. Run: label/2026-10-15_qwen3-32b_v3_pilot.

| Group | Rule | Papers | Example |
|---|---|---|---|
| recalled | open answer HR2 <= 0.5 (the multiple choice is not used, so it can check the multiple choice: 98.1% of them pass it) | 214 | R. C. Carrington, sunspot positions (bin 3-4): named |
| known | HR2 > 0.5 and a >= 3 | 5,680 | J. Hagel, B. Zotter (bin 0-2): no author named, a = 4 |
| notsure | HR2 > 0.5 and a = 2 (a pure guesser lands here 21% of the time) | 994 | an EEG paper (bin 0-2): a = 2 |
| unknown | HR2 > 0.5 and a <= 1 (a pure guesser: 74%) | 2,220 | G. Papadopoulos, ML investing (bin 0-2): a = 0 |

Second column `group_tight`: known needs a = 4 and p_true >= 0.5; 1,059 known papers become notsure (known 4,621,
notsure 2,053); recalled and unknown are the same. Caveat: in the low citation bins a fixed preference for one team
already gives a = 4 for 25% of papers (the floor check failed: bin 0-2 passes 38.6%, tightened 25.5%).

## Step 3: put the papers into build / tune / test

What the three parts are for:

| Part | Like | Used for |
|---|---|---|
| build | the textbook | the papers the steering vectors are computed from |
| tune | the practice exam | every setting (source, aggregation, layer, strength, position) is tried here; the best are chosen here |
| test | the final exam, taken once | the chosen settings only, on papers never used before: an effect that was luck on tune falls back here |

Fixed in every option: the parts are drawn per citation bin with a seed; papers whose authors share a key
(surname + first initial + field) stay in one part, so one person is never in build and in test
(stages/split/README.md, "Blocks"). A paper used in build is never evaluated: the vector carries its true list.

### Option A: split v2-pilot (exists, used by every run so far)

| Group | build | tune | test | not used |
|---|---|---|---|---|
| known 5,680 | 2,840 (50%) | 566 (10%) | 2,274 (40%) | |
| unknown 2,220 | | 1,114 (50%) | 1,106 (50%) | |
| recalled 214 | | 111 (50%) | 103 (50%) | |
| notsure 994 | | | | 994 |
| total 9,108 | 2,840 | 1,791 | 3,483 | 994 |

Vector sources it allows (built, stages/vectors `papers.group_column`, `papers.bins`): a = every known paper of
build; b = known under `group_tight` (2,327 of the 2,840); c_low / c_mid / c_high = b per bin group (0-32, 33-512,
513+). It cannot make a source with notsure, recalled or unknown papers: none of them is in build.

### Option B: one new split for every source (proposed, 2026-10-18)

| Group | build | tune | test | Why |
|---|---|---|---|---|
| known | 50% | 10% | 40% | as now |
| notsure | 100% | | | only a vector source; nobody steers toward a = 2 papers |
| recalled | 50% | 25% | 25% | half becomes a source; the other half still checks that steering does not break answers the model knows (the damage seen so far is large, Info 0.914 -> 0.45-0.79 at 32x, visible with about 50 papers) |
| unknown | 1/3 | 1/3 | 1/3 | a third becomes a source ("every not-recalled paper"); two thirds stay the comparison |

Sources then = which build papers are averaged, all from one GPU pass over every build paper (the per-paper
differences are stored; averaging is CPU only): known; known + notsure; known + notsure + recalled; all four;
each also per bin group, and with the aggregations mean, median, pca, wmean (needs gap), and a group-balanced mean
(each group's mean, then the groups averaged with equal weight). Every source is tested on the same tune papers.
Cosines between the vectors are computed first: sources whose vectors are nearly the same (cosine above about
0.99, as c_low, b and c_mid at layers 24+) need one steering run, not several.

Gives up: tune and test differ from v2-pilot, so the pilot runs (all null) are not compared paper for paper with
the new ones; fewer recalled and unknown papers in tune and test. Needs code: the split's fractions per group
(build for notsure, recalled, unknown), a vectors run that reuses another run's differences and averages chosen
groups, the group-balanced mean.

### Option C: keep v2-pilot and add only notsure (proposed)

notsure is in no part of v2-pilot, so it can join build without touching tune or test (`papers.min_a: 2`). The
pilot runs stay comparable; recalled and unknown never become sources.

## Steps 4 onward

Not written yet (gap, vectors, steering, evaluation): next, after step 3 is decided.
