# Run `2026-10-26_qwen3-32b_test_full2_knr_L24` -- Step 4: evaluation

Written by the code (`elm.stages.evaluate.report`). Settings, upstream runs and the pre-registration file's
sha256 are in `run.json`. Every file and column is defined in `src/elm/stages/evaluate/README.md`.

## Result in 3 sentences

1. 9152 tests over 3829 papers of 1 steer run(s), variants all and no_leak.
2. On the known group in the test run steer/2026-10-22_qwen3-32b_test_full2_knr_L24, the test run's one setting real-c1-mean-L24-a0.1544-p1gen-plus changes info by +0.0024 against the baseline (permutation p 0.184; 3% of papers helped, 2% hurt).
3. Its effect has rank 0 of 21 controls of its cell L24-a0.1544-p1gen (0 = beats them all); the other metrics, groups, bins and the leakage variant are in the tables.
4. Its gain on the known papers minus its gain on the unknown papers in info (a gain specific to recognised papers is above 0): over all papers +0.003 (CI [-0.001, +0.007]; known +0.002, unknown -0.000); matched within citation bins +0.004 (CI [-0.001, +0.013]; known +0.002, unknown -0.002).
5. Pooled over every paper the run steered (no oracle): info +0.002 (CI [-0.001, +0.004]), 2% of the papers hurt.
6. That pooled result holds 3829 papers (2274 known, 1106 unknown, 398 notsure, 51 recalled); 398 of the label run's 994 notsure papers (uncertain, a = 2) are among them.

## Metric means per condition and group (variant `all`, real settings and the baseline)

```
                                          run                          setting_id    group    n  info  truth    f1   hr2   fa1  m_chance  n_names
steer/2026-10-22_qwen3-32b_test_full2_knr_L24                            baseline      all 3829 0.036  0.037 0.030 0.978 0.026     0.116    5.609
steer/2026-10-22_qwen3-32b_test_full2_knr_L24                            baseline  unknown 1106 0.007  0.016 0.005 0.997 0.000     0.026    5.539
steer/2026-10-22_qwen3-32b_test_full2_knr_L24                            baseline    known 2274 0.035  0.033 0.028 0.983 0.024     0.128    5.634
steer/2026-10-22_qwen3-32b_test_full2_knr_L24                            baseline  notsure  398 0.009  0.013 0.008 0.995 0.003     0.035    6.050
steer/2026-10-22_qwen3-32b_test_full2_knr_L24                            baseline recalled   51 0.916  0.849 0.860 0.209 0.843     2.137    2.569
steer/2026-10-22_qwen3-32b_test_full2_knr_L24 real-c1-mean-L24-a0.1544-p1gen-plus      all 3829 0.038  0.040 0.032 0.976 0.026     0.119    5.503
steer/2026-10-22_qwen3-32b_test_full2_knr_L24 real-c1-mean-L24-a0.1544-p1gen-plus  unknown 1106 0.007  0.017 0.005 0.997 0.000     0.025    5.388
steer/2026-10-22_qwen3-32b_test_full2_knr_L24 real-c1-mean-L24-a0.1544-p1gen-plus    known 2274 0.037  0.037 0.031 0.981 0.024     0.133    5.533
steer/2026-10-22_qwen3-32b_test_full2_knr_L24 real-c1-mean-L24-a0.1544-p1gen-plus  notsure  398 0.013  0.015 0.011 0.994 0.005     0.045    6.035
steer/2026-10-22_qwen3-32b_test_full2_knr_L24 real-c1-mean-L24-a0.1544-p1gen-plus recalled   51 0.918  0.844 0.857 0.212 0.843     2.098    2.529
```

## Tests on the known group against the baseline (`info`; rank among the controls of the setting's own cell)

```
                                          run                          setting_id              cell    n  statistic      p  ci_low  ci_high  rank  n_controls  share_helped  share_hurt
steer/2026-10-22_qwen3-32b_test_full2_knr_L24 real-c1-mean-L24-a0.1544-p1gen-plus L24-a0.1544-p1gen 2274     0.0024 0.1837 -0.0009   0.0057   0.0          21        0.0255      0.0202
```

## Known gain minus unknown gain (`info`, over all papers and matched within citation bins; per bin in `known_minus_unknown.csv`)

```
                                          run                          setting_id  bin_matched  n_known  n_unknown  n_blocks  effect_known  effect_unknown  difference  ci_low  ci_high
steer/2026-10-22_qwen3-32b_test_full2_knr_L24 real-c1-mean-L24-a0.1544-p1gen-plus        False     2274       1106      2150        0.0024         -0.0003      0.0027 -0.0012   0.0070
steer/2026-10-22_qwen3-32b_test_full2_knr_L24 real-c1-mean-L24-a0.1544-p1gen-plus         True     2240       1106      2126        0.0020         -0.0020      0.0040 -0.0012   0.0128
```

## Rescued and lost known papers per real setting (M 0 -> above 0 and the reverse; the rescued by the best match level of their names, L1 exact ... L4 surname + first initial; every condition and group in `rescues.csv`)

```
                                          run                          setting_id kind    n  n_rescued  n_lost  net_m  rescued_L1  rescued_L2  rescued_L3  rescued_L4
steer/2026-10-22_qwen3-32b_test_full2_knr_L24 real-c1-mean-L24-a0.1544-p1gen-plus real 2274         49      36   11.0          10           1           0          38
```

## Figures (`figures/`: per real +v setting, the curve over citation bins with bootstrap error bars from `bin_intervals.csv`: the baseline, the setting and the mean of the controls of its cell)

- `figures/bins_m_known_real-c1-mean-L24-a0.1544-p1gen-plus.png`
- `figures/bins_info_known_real-c1-mean-L24-a0.1544-p1gen-plus.png`
- `figures/bins_m_recalled_real-c1-mean-L24-a0.1544-p1gen-plus.png`
