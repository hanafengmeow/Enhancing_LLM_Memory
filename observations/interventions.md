# Interventions: what happens under a push or a patch

Steering vectors, random directions, dose, rescued and lost papers. Format and rules: [README.md](README.md).

### 2026-11-13 bipo-tune-known-m-hr2
- What was seen: four BiPO vectors (trained 20 epochs on the known build pairs; layer 24 or 52; pairs verbatim or both sides rewritten to "initial. surname"), the epoch-20 vector added at every position at its trained length, on the 566 known tune papers, pushed against unpushed in the same job: rewritten L24 M 45 -> 67 names (+3.89 per 100 papers, 95% interval +1.06 to +6.73, p 0.010), HR2 0.985 -> 0.969; rewritten L52 46 -> 65 (+3.36, +0.71 to +6.20, p 0.027), HR2 0.984 -> 0.972; verbatim L24 49 -> 85 (+6.36, +2.48 to +10.42, p 0.002), HR2 0.984 -> 0.955, strict M 5 -> 21; verbatim L52 43 -> 60 (+3.00, +0.17 to +6.18, p 0.080), HR2 0.986 -> 0.968. The 4 random directions of the same length per run: +0.5 to +1.1, +0.2 to +2.8, -0.7 to +1.6, +1.2 to +4.8 per 100 papers (one above the verbatim L52 vector, none above the other three); their HR2 changes -0.001 to -0.011. H per paper falls under every vector (4.40 -> 3.93, 4.46 -> 3.87, 4.47 -> 3.95, 4.49 -> 3.69). Rescued / lost known papers: 24 / 12, 18 / 9, 33 / 14, 23 / 14 (random directions of the first three runs 8-19 / 7-14); of the rescued 20, 16, 22 match at L4 only in the first three runs. On all 1,833 tune papers M changes by +0.49, +0.93, +1.31, 0.00 per 100 papers, every interval reaching 0; the 54 recalled papers go from 86 names to 77, 82, 73, 67.
- Data: bipo/data/runs/tune/2026-11-13_qwen3-32b_{rewritten-L24, rewritten-L52, verbatim-L24, verbatim-L52}/answers.jsonl and their -summary/summary.csv (the cluster clone and the Hugging Face backup; setting bipo-ep20-m1, groups known, all, recalled); train runs bipo/data/runs/train/2026-11-13_qwen3-32b_{rewritten-wb-L24, rewritten-L52, verbatim-L24, verbatim-L52}; Qwen3-32B; split v3 tune; open question, greedy, batch 128.
- Reproduce: bipo/scripts/tune/summarize.py --run tune/<the answers run>; the M totals and HR2 means from answers.jsonl by setting and group.
- Checked: recomputed by bipo (2026-11-13) from the answers files with the step's summary code; equal cell for cell to the three summary runs of jobs 11851071-73; the verbatim-L52 summary run (job 11851595) not read yet.
- Not measured: the test part; a label-shuffled BiPO vector; more than 4 random directions per strength; vectors trained on every build paper.
- Tags: BiPO, tune, known, recalled, L24, L52, strength 1, HR2, M
- See also: interventions.md 2026-10-31 caa-test-hr2; interventions.md 2026-11-13 bipo-tune-strength-epoch; internals.md 2026-11-13 bipo-vector-over-epochs

### 2026-11-13 bipo-tune-strength-epoch
- What was seen: on the 566 known tune papers, M per 100 papers against unpushed. By strength (epoch-20 vector, the push = strength x that vector's length): rewritten L24 +1.24 at 0.5 (interval -1.06 to +3.71), +3.89 at 1, +2.47 at 2 (-0.35 to +5.66); verbatim L24 +1.06 at 0.5 (-1.59 to +3.85), +6.36 at 1, +1.94 at 2 (-1.42 to +5.82). By epoch at strength 1 (each epoch's direction at the epoch-20 length): rewritten L24 +3.00 (epoch 10), +2.65 (epoch 19, lowest eval loss), +3.89 (epoch 20); verbatim L24 +5.48 (10), +4.06 (18, lowest eval loss), +6.36 (20); rewritten L52 +3.36 (10) and +3.36 (20). At strength 2 the 54 recalled papers lose 31 to 41 names per 100 papers under every vector of the first three runs (verbatim L52 not read).
- Data: as bipo-tune-known-m-hr2 (summary.csv, settings bipo-ep<k>-m<x>).
- Reproduce: the known rows of summary.csv.
- Checked: recomputed by bipo (2026-11-13).
- Not measured: strengths between 1 and 2; epochs before 10.
- Tags: BiPO, tune, known, dose, epochs
- See also: interventions.md 2026-11-13 bipo-tune-known-m-hr2

### 2026-10-31 tune-cells-vectors-above-controls
- What was seen: on 566 known tune papers, over 16 layers x 6 strengths, the cells where all 4 vectors (mean, median, wmean, pca of known + notsure + recalled) beat all 5 of the cell's controls: on HR2 (lower than the lowest control) L24 at 2x, 4x, 6x, 8x, 16x, L48 and L60 at 2x, L40 at 16x; on M (higher than the highest control) L24 at 2x and 16x, L48 and L60 at 2x, L20 and L28 at 8x. At L48 and L60, 2x, every vector and control lowers M (about -6 per 100 papers).
- Data: data/runs/analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16/e5_settings.csv and e5_controls.csv (both tune runs, each against its own baseline).
- Reproduce: per cell, the 4 real +v settings' effect against control_min / control_max of e5_controls.csv; figure F7 of ELM_TrainningData/paper_figures_2026-10-31/make_figures.py.
- Checked: recomputed by results (2026-10-31).
- Not measured: the other 48 layers (not in this look); cells pooled over neighbouring layers.
- Tags: tune, known, layers 0-60, strengths 1x-16x, HR2, M
- See also: interventions.md 2026-10-26 late-layer-push-breaks

### 2026-10-31 caa-test-hr2
- What was seen: on 2,274 known test papers the setting real-c1-mean-L24-a0.1544-p1gen-plus changes HR2 by -0.21 x 100 (95% CI -0.42 to -0.03, p 0.039, paired bootstrap over 1,520 author blocks; one setting, no correction); against each of its 21 controls the difference is -0.31 to -0.04 x 100 (21 of 21 below 0). On 566 known tune papers: -0.73 x 100 (95% CI -1.42 to -0.23, bootstrap over papers). Papers whose HR2 goes down: 91 (controls 71-93); up: 77 (controls 70-98). Papers that newly name a true author: 49 (controls 31-47); that no longer name any: 36 (controls 34-51).
- Data: data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/tests.csv (metric hr2, columns statistic, p, ci_low, ci_high only) and papers.csv (m, d_m, d_hr2); tune: data/runs/analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16/e5_settings.csv.
- Reproduce: tests.csv rows group known, variant all, metric hr2; papers.csv known rows per setting: baseline M = m - d_m, counts of d_hr2 < 0 and > 0. Figures F4, F11 of ELM_TrainningData/paper_figures_2026-10-31/make_figures.py.
- Checked: recomputed by results (2026-10-31); tests.csv's hr2 rank and share columns not read (reversed, AC-1).
- Not measured: HR2 change per citation bin as a paired difference (bin_intervals.csv holds each setting's own interval only).
- Tags: L24, test, tune, HR2, known
- See also: interventions.md 2026-10-26 caa-test-effect; interventions.md 2026-11-01 caa-test-rescues-random

### 2026-11-01 caa-test-rescues-random
- What was seen: of the 49 known test papers rescued (M 0 -> M > 0) by the chosen setting, 46 are also rescued by at least one of the 20 random directions and 42 by at least 3 of them; each random direction alone rescues 31-47 papers.
- Data: data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/papers.csv; split v3 test, 2,274 known papers.
- Reproduce: per known paper with baseline M = 0, the settings under which M > 0.
- Checked: recomputed by caa-next (2026-11-01).
- Not measured: -
- Tags: L24, test, random directions
- See also: matching.md 2026-10-26 caa-test-rescues-l4

### 2026-10-26 caa-test-effect
- What was seen: on 2,274 known test papers the setting real-c1-mean-L24-a0.1544-p1gen-plus changes M by +0.48 per 100 papers (95% CI -0.58 to +1.52, p 0.44, paired bootstrap over 1,520 author blocks); on 566 known tune papers the same setting gave +4.2 per 100.
- Data: data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/tests.csv; tune: data/runs/analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16.
- Reproduce: tests.csv, metric m, group known.
- Checked: read in docs/experiment_design.md (change line 2026-10-27), not recomputed.
- Not measured: -
- Tags: L24, test, tune
- See also: interventions.md 2026-11-01 caa-test-rescues-random

### 2026-10-26 late-layer-push-breaks
- What was seen: at L48 and L56 from 4x the natural norm, and at L60 from 6x, every push (vectors and controls alike) takes known M to 0 (change -0.074 to -0.078 per paper; baseline 0.078 on the A100 run, 0.076 on the H200 run) and recalled papers lose all their names (baseline 1.69 and 1.63). At 2x, known M falls by 0.064-0.073 per paper at L48 and L56 and by 0.035-0.059 at L60; recalled papers lose 1.24-1.52 names each. At 1x at L60 the 4 vectors change known M by +0.002 to +0.023 per paper and the 5 controls by at most +0.004.
- Data: data/runs/analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16, e5.csv and e5_controls.csv; 566 known and 54 recalled tune papers.
- Reproduce: e5.csv rows of those layers, strengths 2-16.
- Checked: recomputed by caa-next (2026-10-30).
- Not measured: pushes below 46% of the hidden state at these layers.
- Tags: late layers, dose, recalled
- See also: internals.md 2026-10-31 push-share-of-state

### 2026-10-15 pilot-strong-push-breaks
- What was seen: in the strength sweep (mean and pca vectors, L24 and L32, 4-32x the natural norm), the share of answers identical to the no-push answer falls from 30-39% at 4x to 0% at 32x; at 32x, 70-81% of answers are no longer a clean list (12-16 names, mostly made up); no setting raised M on the 40 known papers above the no-push 0.10.
- Data: data/runs/steer/2026-10-15_qwen3-32b_v3_pilot_strength_c_low; 70 tune papers of split v2-pilot.
- Reproduce: the run's summaries.
- Checked: read in docs/discussions/analysis/README.md E3, not recomputed.
- Not measured: -
- Tags: pilot, dose
- See also: interventions.md 2026-10-26 late-layer-push-breaks
