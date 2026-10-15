# Run `2026-10-15_qwen3-32b_v3_pilot_strength_c_low` -- Step 3: steering (answers)

Written by the code (`elm.stages.steer.report`). Settings are in `run.json` and `grid.json`; the vectors come from
the vectors runs in `upstream_runs`. Every file and column is defined in `src/elm/stages/steer/README.md`.
The effects, z and the keep rule below use the TARGET papers only (40 of 70);
guard and control papers have their own rows in `summary_answers_by_group.csv`. Settings tried over this run and the
runs it continued: 16.

## Result in 3 sentences

1. Mode answers: 56 settings (16 eligible real +v; 16 eligible settings tried over this run and the runs it continued) on 70 papers (20 control, 10 guard, 40 target), the baseline run in the same job; effects, z and the keep rule use the 40 target papers only.
2. The best eligible setting by info is real-c1-pca-L24-a1.881-p1gen-plus (effect +0.0103 against the baseline on targets, z 6.26 against its own controls in its cell, 1.25 against them in every cell; its bar is 0.0214; on control papers its z is nan, a gain there above the nulls is a failure signature).
3. The keep rule ({'rule': 'top', 'metric': 'info', 'beats_all_controls': False, 'require_above_bar': False, 'top_cells': None, 'top_settings': None, 'k_top': 4, 'k_middle': 4, 'k_bottom': 4, 'k_controls': 4}) kept 16 settings for the next run (kept_settings.json); 0 rows set +v next to -v in summary_answers_sign.csv.

## Top settings by `info` on targets (z within the cell; -v rows are not eligible)

```
                           setting_id  eligible  n   mean  effect  z_cell  z_pooled  rank_in_cell beats_all_controls above_bar  control_z_cell
    real-c1-pca-L24-a1.881-p1gen-plus      True 40 0.0375  0.0103  6.2610    1.2538           0.0               True     False             NaN
     random-s3-L24-a0.9407-p1gen-plus     False 40 0.0444  0.0173  5.1729    1.8686           0.0               True     False             NaN
      random-s1-L32-a1.833-p1gen-plus     False 40 0.0272  0.0000  3.9593    0.4003           0.0               True     False    5.883478e+15
     random-s1-L32-a0.4583-p1gen-plus     False 40 0.0308  0.0036  2.8868    0.6883           0.0               True     False             NaN
     random-s4-L32-a0.9165-p1gen-plus     False 40 0.0427  0.0155  2.5103    1.7042           0.0               True     False             NaN
     random-s4-L24-a0.4703-p1gen-plus     False 40 0.0486  0.0214  1.9111    2.2710           0.0               True     False             NaN
   real-c1-mean-L24-a1.881-p1gen-plus      True 40 0.0125 -0.0147  1.7889   -0.8703           1.0              False     False             NaN
shuffled-c1-s1-L32-a0.2291-p1gen-plus     False 40 0.0308  0.0036  1.6583    0.6933           0.0               True     False             NaN
 shuffled-c1-s1-L32-a1.833-p1gen-plus     False 40 0.0250 -0.0022  1.1777    0.1942           1.0              False     False   -5.000000e-01
     random-s4-L32-a0.2291-p1gen-plus     False 40 0.0272  0.0000  0.9492    0.4003           1.0              False     False             NaN
     random-s1-L32-a0.2291-p1gen-plus     False 40 0.0272  0.0000  0.9492    0.4003           1.0              False     False             NaN
   real-c1-pca-L24-a0.9407-p1gen-plus      True 40 0.0361  0.0089  0.8234    1.1358           1.0              False     False             NaN
     random-s1-L24-a0.2352-p1gen-plus     False 40 0.0272  0.0000  0.5774    0.4003           2.0              False     False             NaN
     random-s2-L24-a0.2352-p1gen-plus     False 40 0.0272  0.0000  0.5774    0.4003           2.0              False     False             NaN
     random-s3-L24-a0.2352-p1gen-plus     False 40 0.0272  0.0000  0.5774    0.4003           2.0              False     False             NaN
     random-s3-L24-a0.4703-p1gen-plus     False 40 0.0397  0.0125  0.5298    1.4387           1.0              False     False             NaN
shuffled-c1-s1-L24-a0.2352-p1gen-plus     False 40 0.0272  0.0000  0.5000    0.3826           3.0              False     False             NaN
     random-s2-L32-a0.4583-p1gen-plus     False 40 0.0272  0.0000  0.2887    0.4003           1.0              False     False             NaN
     random-s2-L32-a0.9165-p1gen-plus     False 40 0.0308  0.0036  0.2545    0.6883           1.0              False     False             NaN
      random-s2-L32-a1.833-p1gen-plus     False 40 0.0125 -0.0147 -0.0207   -0.7753           1.0              False     False   -5.774000e-01
```

## +v against -v by `info` on targets (`summary_answers_sign.csv`)

```
(no -v was run)
```

## Cut-off share by team size, no push, every group (`cut_off_by_team_size.csv`: every setting and group)

```
            n  n_cut_off  n_rerun  n_cut_off_rerun  cut_off_share
n_authors                                                        
1          20          0        0                0          0.000
2          15          0        0                0          0.000
3          14          1        0                0          0.071
4           9          0        0                0          0.000
5           4          0        0                0          0.000
6           1          0        0                0          0.000
7           4          2        0                0          0.500
8           1          0        0                0          0.000
9           1          0        0                0          0.000
11          1          0        0                0          0.000
```
