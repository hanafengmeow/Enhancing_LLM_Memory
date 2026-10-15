# Run `2026-10-15_qwen3-32b_v3_pilot_b` -- Step 3: steering (answers)

Written by the code (`elm.stages.steer.report`). Settings are in `run.json` and `grid.json`; the vectors come from
the vectors runs in `upstream_runs`. Every file and column is defined in `src/elm/stages/steer/README.md`.
The effects, z and the keep rule below use the TARGET papers only (40 of 70);
guard and control papers have their own rows in `summary_answers_by_group.csv`. Settings tried over this run and the
runs it continued: 18.

## Result in 3 sentences

1. Mode answers: 48 settings (18 eligible real +v; 18 eligible settings tried over this run and the runs it continued) on 70 papers (20 control, 10 guard, 40 target), the baseline run in the same job; effects, z and the keep rule use the 40 target papers only.
2. The best eligible setting by info is real-c1-median-L32-a0.08723-p1gen-plus (effect +0.0000 against the baseline on targets, z 0.45 against its own controls in its cell, 0.36 against them in every cell; its bar is 0.0036; on control papers its z is nan, a gain there above the nulls is a failure signature).
3. The keep rule ({'rule': 'top', 'metric': 'info', 'beats_all_controls': False, 'require_above_bar': False, 'top_cells': None, 'top_settings': None, 'k_top': 4, 'k_middle': 4, 'k_bottom': 4, 'k_controls': 4}) kept 18 settings for the next run (kept_settings.json); 0 rows set +v next to -v in summary_answers_sign.csv.

## Top settings by `info` on targets (z within the cell; -v rows are not eligible)

```
                            setting_id  eligible  n   mean  effect  z_cell  z_pooled  rank_in_cell beats_all_controls above_bar  control_z_cell
      random-s3-L24-a0.1818-p1gen-plus     False 40 0.0272  0.0000  5.1962    0.4116           0.0               True     False             NaN
      random-s2-L32-a0.1745-p1gen-plus     False 40 0.0308  0.0036  2.3094    1.3267           0.0               True     False             NaN
 shuffled-c1-s1-L24-a0.1818-p1gen-plus     False 40 0.0272  0.0000  1.4310    0.3617           1.0              False     False             NaN
     random-s3-L24-a0.09092-p1gen-plus     False 40 0.0308  0.0036  1.3197    1.3267           0.0               True     False             NaN
     random-s1-L32-a0.08723-p1gen-plus     False 40 0.0272  0.0000  0.5774    0.4116           2.0              False     False             NaN
     random-s3-L32-a0.08723-p1gen-plus     False 40 0.0272  0.0000  0.5774    0.4116           2.0              False     False             NaN
     random-s4-L32-a0.08723-p1gen-plus     False 40 0.0272  0.0000  0.5774    0.4116           2.0              False     False             NaN
shuffled-c1-s1-L32-a0.08723-p1gen-plus     False 40 0.0272  0.0000  0.5000    0.3617           3.0              False     False             NaN
real-c1-median-L32-a0.08723-p1gen-plus      True 40 0.0272  0.0000  0.4472    0.3551           4.0              False     False             NaN
     random-s2-L24-a0.09092-p1gen-plus     False 40 0.0272  0.0000  0.2598    0.4116           2.0              False     False             NaN
     random-s4-L24-a0.09092-p1gen-plus     False 40 0.0272  0.0000  0.2598    0.4116           2.0              False     False             NaN
shuffled-c1-s1-L24-a0.09092-p1gen-plus     False 40 0.0272  0.0000  0.2357    0.3617           3.0              False     False             NaN
real-c1-median-L24-a0.09092-p1gen-plus      True 40 0.0272  0.0000  0.2161    0.3551           4.0              False     False             NaN
      random-s3-L32-a0.1745-p1gen-plus     False 40 0.0272  0.0000  0.0000    0.4116           2.0              False     False             NaN
      random-s4-L32-a0.1745-p1gen-plus     False 40 0.0272  0.0000  0.0000    0.4116           2.0              False     False             NaN
 shuffled-c1-s1-L32-a0.1745-p1gen-plus     False 40 0.0272  0.0000  0.0000    0.3617           3.0              False     False             NaN
      random-s1-L24-a0.1818-p1gen-plus     False 40 0.0188 -0.0083 -0.0577   -1.7170           1.0              False     False             NaN
      random-s2-L24-a0.1818-p1gen-plus     False 40 0.0153 -0.0119 -0.8444   -2.9062           3.0              False     False             NaN
      random-s4-L24-a0.1818-p1gen-plus     False 40 0.0153 -0.0119 -0.8444   -2.9062           3.0              False     False             NaN
   real-c1-mean-L24-a0.1818-p1gen-plus      True 40 0.0153 -0.0119 -0.9056   -2.7778           5.0              False     False             NaN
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
