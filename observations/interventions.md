# Interventions: what happens under a push or a patch

Steering vectors, random directions, dose, rescued and lost papers. Format and rules: [README.md](README.md).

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
