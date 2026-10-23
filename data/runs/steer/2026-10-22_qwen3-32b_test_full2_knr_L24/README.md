# Run `2026-10-22_qwen3-32b_test_full2_knr_L24` -- Step 3: steering (answers)

Written by the code (`elm.stages.steer.report`). Settings are in `run.json` and `grid.json`; the vectors come from
the vectors runs in `upstream_runs`. Every file and column is defined in `src/elm/stages/steer/README.md`.
The effects, z and the keep rule below use the KNOWN papers only (2274 of 3829);
recalled and unknown papers have their own rows in `summary_answers_by_group.csv`. Settings tried over this run and the
runs it continued: 1.

## Result in 3 sentences

1. Mode answers: 22 settings (1 eligible real +v; 1 eligible settings tried over this run and the runs it continued) on 3829 papers (2274 known, 398 notsure, 51 recalled, 1106 unknown), the baseline run in the same job; effects, z and the keep rule use the 2274 known papers only.
2. The best eligible setting by info is real-c1-mean-L24-a0.1544-p1gen-plus (effect +0.0024 against the baseline on known papers, z 2.46 against its own controls in its cell, 2.46 against them in every cell; its bar is 0.0015; on unknown papers its z is -0.11, a gain there above the nulls is a failure signature).
3. The keep rule ({'rule': 'top', 'metric': 'info', 'beats_all_controls': False, 'require_above_bar': False, 'top_cells': None, 'top_settings': None, 'k_top': 4, 'k_middle': 4, 'k_bottom': 4, 'k_controls': 4}) kept 1 settings for the next run (kept_settings.json); 0 rows set +v next to -v in summary_answers_sign.csv.

## Top settings by `info` on known papers (z within the cell; -v rows are not eligible)

```
                           setting_id  eligible    n   mean  effect  z_cell  z_pooled  rank_in_cell beats_all_controls above_bar  unknown_z_cell
  real-c1-mean-L24-a0.1544-p1gen-plus      True 2274 0.0370  0.0024  2.4571    2.4571           0.0               True      True         -0.1059
    random-s17-L24-a0.1544-p1gen-plus     False 2274 0.0361  0.0015  1.7677    1.7677           0.0               True     False         -0.1096
    random-s12-L24-a0.1544-p1gen-plus     False 2274 0.0358  0.0011  1.4307    1.4307           1.0              False     False          1.5069
     random-s3-L24-a0.1544-p1gen-plus     False 2274 0.0354  0.0008  1.0581    1.0581           2.0              False     False         -1.6031
     random-s2-L24-a0.1544-p1gen-plus     False 2274 0.0353  0.0007  0.9764    0.9764           3.0              False     False          0.0374
     random-s4-L24-a0.1544-p1gen-plus     False 2274 0.0349  0.0003  0.6461    0.6461           4.0              False     False          0.9771
     random-s6-L24-a0.1544-p1gen-plus     False 2274 0.0348  0.0002  0.5196    0.5196           5.0              False     False         -0.2661
    random-s18-L24-a0.1544-p1gen-plus     False 2274 0.0346  0.0000  0.3606    0.3606           6.0              False     False         -0.9185
    random-s14-L24-a0.1544-p1gen-plus     False 2274 0.0346 -0.0000  0.3064    0.3064           7.0              False     False         -0.0945
     random-s1-L24-a0.1544-p1gen-plus     False 2274 0.0345 -0.0001  0.2915    0.2915           8.0              False     False          0.1899
    random-s13-L24-a0.1544-p1gen-plus     False 2274 0.0345 -0.0001  0.2220    0.2220           9.0              False     False         -0.4724
    random-s16-L24-a0.1544-p1gen-plus     False 2274 0.0344 -0.0002  0.1317    0.1317          10.0              False     False         -1.9856
    random-s19-L24-a0.1544-p1gen-plus     False 2274 0.0342 -0.0004 -0.0246   -0.0246          11.0              False     False          1.5511
    random-s20-L24-a0.1544-p1gen-plus     False 2274 0.0341 -0.0005 -0.0683   -0.0683          12.0              False     False          0.8016
    random-s10-L24-a0.1544-p1gen-plus     False 2274 0.0339 -0.0007 -0.2770   -0.2770          13.0              False     False          1.1528
     random-s5-L24-a0.1544-p1gen-plus     False 2274 0.0339 -0.0007 -0.3205   -0.3205          14.0              False     False         -0.0693
     random-s7-L24-a0.1544-p1gen-plus     False 2274 0.0335 -0.0011 -0.5953   -0.5953          15.0              False     False          0.1983
shuffled-c1-s1-L24-a0.1544-p1gen-plus     False 2274 0.0335 -0.0011 -0.6097   -0.6097          16.0              False     False          3.1108
    random-s11-L24-a0.1544-p1gen-plus     False 2274 0.0335 -0.0011 -0.6436   -0.6436          16.0              False     False          1.1623
    random-s15-L24-a0.1544-p1gen-plus     False 2274 0.0328 -0.0018 -1.3053   -1.3053          17.0              False     False         -2.6022
```

## +v against -v by `info` on known papers (`summary_answers_sign.csv`)

```
(no -v was run)
```

## Cut-off share by team size, no push, every group (`cut_off_by_team_size.csv`: every setting and group)

```
             n  n_cut_off  n_rerun  n_cut_off_rerun  cut_off_share
n_authors                                                         
1          533         17        0                0          0.032
2          789         33        0                0          0.042
3          691         37        0                0          0.054
4          536         35        0                0          0.065
5          379         43        0                0          0.113
6          269         35        0                0          0.130
7          199         36        0                0          0.181
8          120         31        0                0          0.258
9           85         23        0                0          0.271
10          62         14        0                0          0.226
11          41         10        0                0          0.244
12          34          9        0                0          0.265
13          22          7        0                0          0.318
14          18          8        0                0          0.444
15          10          5        0                0          0.500
16           8          3        0                0          0.375
17          11          7        0                0          0.636
18          10          3        0                0          0.300
19           7          2        0                0          0.286
20           5          3        0                0          0.600
```
