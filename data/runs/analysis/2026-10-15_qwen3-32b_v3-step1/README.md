# Run `2026-10-15_qwen3-32b_v3-step1` -- analysis (not a pipeline step)

Written by the code (`elm.stages.analysis.report`). Every file and column is defined in `src/elm/stages/analysis/README.md`;
the questions and their conclusions are in docs/discussions/analysis/README.md. The runs read and every input file's sha256 are in `run.json`.

- Filter run: `filter/2026-10-15_qwen3-32b_v3-measure-a100`
- Compare run (A2): `filter/2026-10-05_qwen3-32b_full`
- Result: 13 entries (A1, A2, B1, B2, B3, B4, C1, C2, C3, D1, D2, D3, D4), 0 skipped

## A1

Per citation bin: papers with at least one true author named, the recall levels R0 / R1 / R2, mean M, H, U, Info, Truth.

`a1.csv`:

```
      bin    n  named_share  r0_share  r1_share  r2_share  mean_m  mean_h  mean_u  mean_info  mean_truth
      0-2  796       0.0163    0.9837    0.0126    0.0038  0.0176  4.7739  2.8065     0.0072      0.0297
      3-4  799       0.0225    0.9775    0.0213    0.0013  0.0250  4.6558  3.0375     0.0077      0.0150
      5-8  800       0.0200    0.9800    0.0200    0.0000  0.0213  4.7125  3.1300     0.0059      0.0077
     9-16  800       0.0238    0.9762    0.0225    0.0012  0.0325  5.3600  3.5050     0.0077      0.0145
    17-32  800       0.0362    0.9638    0.0350    0.0012  0.0450  5.4887  3.8088     0.0143      0.0172
    33-64  800       0.0475    0.9525    0.0425    0.0050  0.0525  5.5088  3.9212     0.0182      0.0153
   65-128  800       0.0562    0.9438    0.0538    0.0025  0.0662  5.5525  4.0750     0.0212      0.0196
  129-256  800       0.0775    0.9225    0.0638    0.0138  0.0975  5.2762  3.9538     0.0330      0.0282
  257-512  800       0.1112    0.8888    0.0850    0.0262  0.1662  5.1662  3.9512     0.0538      0.0475
 513-1024  800       0.1762    0.8238    0.1288    0.0475  0.2537  4.7375  3.6325     0.0950      0.0850
1025-2048  665       0.2481    0.7519    0.1669    0.0812  0.3955  4.2842  3.6932     0.1339      0.1203
2049-4096  326       0.3221    0.6779    0.1963    0.1258  0.5521  4.2914  3.5552     0.1957      0.1835
    4097+  122       0.5738    0.4262    0.2705    0.3033  1.0492  3.7787  2.9508     0.3982      0.3566
      all 9108       0.0889    0.9111    0.0654    0.0235  0.1310  5.0144  3.5812     0.0453      0.0447
```

## A2

The same papers answered by the compare run: the same recall level, the same text, the transitions.

`a2.csv`:

```
      bin    n  same_level_share  identical_text_share  n_R0_R0  n_R0_R1  n_R0_R2  n_R1_R0  n_R1_R1  n_R1_R2  n_R2_R0  n_R2_R1  n_R2_R2
      0-2  796            0.9874                0.0930      777        3        1        6        7        0        0        0        2
      3-4  799            0.9825                0.1214      773        6        0        8       11        0        0        0        1
      5-8  800            0.9775                0.0812      774        8        0        8        8        0        2        0        0
     9-16  800            0.9700                0.0862      762        5        0       19       13        0        0        0        1
    17-32  800            0.9588                0.0712      750        9        1       21       17        0        0        2        0
    33-64  800            0.9638                0.0650      748       15        0       13       19        0        1        0        4
   65-128  800            0.9550                0.0850      736       16        0       18       26        0        1        1        2
  129-256  800            0.9338                0.0900      708       16        4       28       35        3        2        0        4
  257-512  800            0.9088                0.0888      674       26        6       34       41        3        3        1       12
 513-1024  800            0.9088                0.1350      629       34        2       26       64        2        4        5       34
1025-2048  665            0.8586                0.1639      462       33       12       33       73        6        5        5       36
2049-4096  326            0.8681                0.1871      202       18        0       12       45        5        7        1       36
    4097+  122            0.8607                0.2623       48        7        3        4       25        2        0        1       32
      all 9108            0.9432                0.1027     8043      196       29      230      384       21       25       16      164
```

## B1

Refusals vs made-up names: the parse class of the answers and the number of names.

`b1.csv`:

```
      bin    n  clean_list_share  preamble_share  refusal_share  empty_share  cut_off_share  mean_n_names  mean_n_names_listed
      0-2  796            0.9033          0.0038         0.0226          0.0         0.0704        4.7915               4.9086
      3-4  799            0.9312          0.0013         0.0088          0.0         0.0588        4.6809               4.7222
      5-8  800            0.9312          0.0000         0.0038          0.0         0.0650        4.7338               4.7516
     9-16  800            0.9000          0.0000         0.0050          0.0         0.0950        5.3925               5.4470
    17-32  800            0.8888          0.0000         0.0062          0.0         0.1050        5.5338               5.5756
    33-64  800            0.9112          0.0012         0.0012          0.0         0.0862        5.5612               5.5682
   65-128  800            0.8925          0.0000         0.0012          0.0         0.1062        5.6188               5.6470
  129-256  800            0.9188          0.0000         0.0000          0.0         0.0812        5.3738               5.3738
  257-512  800            0.9062          0.0000         0.0038          0.0         0.0900        5.3325               5.3526
 513-1024  800            0.9262          0.0012         0.0012          0.0         0.0712        4.9912               5.0038
1025-2048  665            0.9323          0.0000         0.0000          0.0         0.0677        4.6797               4.6797
2049-4096  326            0.9294          0.0000         0.0000          0.0         0.0706        4.8436               4.8436
    4097+  122            0.9016          0.0000         0.0000          0.0         0.0984        4.8279               4.8279
      all 9108            0.9130          0.0007         0.0047          0.0         0.0816        5.1454               5.1755
```

## B2

The made-up names written most often across papers.

`b2.csv`:

```
 rank              name  n_papers  n_mentions  n_bins                           first_paper_id
    1         Yaxin Liu        99         270      10 feec07a91b4d15f2212fcae9c1568dd88a4b5721
    2       Yaxin Zhang        97         220      11 f439dfe9419f75a594686ed841d366de35b9f3b3
    3          Y. Zhang        57         247      12 8d7eec0d2a07fac0715b465c570032ec35b7ceca
    4           Y. Wang        45         143      12 8d7eec0d2a07fac0715b465c570032ec35b7ceca
    5      Xingguo Chen        41          70      10 1aa87115d28624e6db66a0b237712ad45aa6c9de
    6            Yan Li        41          48      10 67b884b82dc9edceaf62f0b6fd0c57924d505393
    7         Yan Zhang        40          49       9 13ebe8b041071f178581720913103cc6b0db4cbc
    8        Xing Zhang        39          52      10 be5950e27362c6e22057d43c4a228456fd77fdde
    9      Yaping Zhang        38         118      10 8a9bacf8edfaaabf02734bf0fa51a5b2369c7a7c
   10       Yujie Xiong        34          35      10 113d9be3f02dfd794a868f4761256586f6b5ee56
   11             Y. Li        33          68      12 5c876bd352e076a577051b7f58b333d3835fc833
   12        Jian Zhang        33          47      10 feec07a91b4d15f2212fcae9c1568dd88a4b5721
   13            Y. Liu        33          44      10 5c876bd352e076a577051b7f58b333d3835fc833
   14        Xuejun Liu        33          37      10 8a9bacf8edfaaabf02734bf0fa51a5b2369c7a7c
   15     Xiaoyan Zhang        32          39      11 feec07a91b4d15f2212fcae9c1568dd88a4b5721
   16        Yaxin Wang        31          48       8 6409ab9fbce87fc7288e9f8b321f7e7ebaa69ac1
   17        Xingguo Li        31          36      10 feec07a91b4d15f2212fcae9c1568dd88a4b5721
   18        Xiaohui Li        27          27       9 f439dfe9419f75a594686ed841d366de35b9f3b3
   19    David J. Smith        26          28       8 521306d5c23a4af834b4c483aa2144978c3ea111
   20      R. K. Sharma        25          31      10 e48a223022658d5f2f8bec4365d7f358626c873d
   21      Xiaohui Wang        24          31      10 24478a5b3ce012e516e0f90f2d848fbaafce8725
   22         Yaping Li        23          49       9 89f31a52d265b2c69b6f3323ee0b4299c7feb0a5
   23       Yujun Zhang        23          41      10 2cd497421bb0972017acf1a611c257630b9a3edb
   24        Xuejun Sun        23          31       9 feec07a91b4d15f2212fcae9c1568dd88a4b5721
   25       R. K. Singh        21          43      10 a10bf8b848a7759fd3e8061e8dd73c0b589e5e58
   26           Y. Chen        21          30      10 7182e52ca8406246e2bd9ca02e3b009f67227abc
   27 David J. Williams        21          22      10 80d50b9a5fd612e0c98bd0178f3633bbfc803883
   28          X. Zhang        21          22       8 5c876bd352e076a577051b7f58b333d3835fc833
   29     Jianjun Zhang        20          34      10 c3442392a6360a34200674fc0451e36ec0a03366
   30      Xiaoyu Zhang        20          21       7 2655d17df6493fa8ee97dbcdf8618629bdd4fd1e
   31 David R. Williams        20          20       9 f6713b33db17da862480df8f0d979203eee5c5c8
   32         Xuejun Li        19          19       7 c3442392a6360a34200674fc0451e36ec0a03366
   33          Yaxin Li        17          34       7 6409ab9fbce87fc7288e9f8b321f7e7ebaa69ac1
   34     Xinghua Zhang        17          31       9 dade00be038b51fe62c3215b6ba7192082db913f
   35       S. K. Singh        17          24       7 c3c2a466b882ffc8c622dea0a8d69e54e40d932c
   36      Xuejun Zhang        17          19       8 85b2bbbdc5a7c770e3977cb2976335c549b0b04d
   37    Hui-Ming Cheng        17          17       7 275401c0d811dd473c1ecc52ba45545a92e4ec3a
   38          J. Zhang        17          17       9 76737422cb399c6fa1dae1b6bfa1d9fb53f7a2ea
   39         Yaping Du        16          18      10 24478a5b3ce012e516e0f90f2d848fbaafce8725
   40      Xingguo Wang        16          17       9 d5b76c38522f45a4459d8185176baf89a3b0c00d
   41       Yaping Wang        15          31       6 cd09519c99330a7065e37b732cdaf5dfd519f012
   42           T. Kato        15          23       8 5b75deacce6bccd6a2bb614d9fa5845662adf8e1
   43    Xiao-Hui Zhang        15          22       7 67b884b82dc9edceaf62f0b6fd0c57924d505393
   44      Jianjun Chen        15          21       9 ef62249c4be13419eb5b2c79af27e8698f373a08
   45             J. Li        15          16       6 7182e52ca8406246e2bd9ca02e3b009f67227abc
   46       Xiaoping Li        15          15       6 8a9bacf8edfaaabf02734bf0fa51a5b2369c7a7c
   47       Xiao-Hui Li        14          35       8 492e1a46340efc2f072a3df18f991b4ddfa44e02
   48       Xiaohong Li        14          19       7 63d891817e95e9953cd8d121eb4463964944a8be
   49    A. M. El-Sayed        14          17       7 f0d1a26eb62a0bc6f8078f66c643f567ee690c09
   50      Jianjun Wang        14          17       7 cd09519c99330a7065e37b732cdaf5dfd519f012
```

## B3

Near misses: a made-up name with the surname of a true author not named.

`b3.csv`:

```
      bin    n  n_with_made_up  n_near_miss_papers  near_miss_share  n_made_up_names  n_near_miss_names  near_miss_name_share
      0-2  796             775                  20           0.0258             3800                 46                0.0121
      3-4  799             791                  29           0.0367             3720                 70                0.0188
      5-8  800             797                  35           0.0439             3770                 58                0.0154
     9-16  800             792                  44           0.0556             4288                124                0.0289
    17-32  800             793                  51           0.0643             4391                142                0.0323
    33-64  800             796                  47           0.0590             4407                117                0.0265
   65-128  800             796                  55           0.0691             4442                129                0.0290
  129-256  800             795                  48           0.0604             4221                103                0.0244
  257-512  800             786                  44           0.0560             4133                110                0.0266
 513-1024  800             766                  42           0.0548             3790                 88                0.0232
1025-2048  665             632                  43           0.0680             2849                 68                0.0239
2049-4096  326             290                  21           0.0724             1399                 35                0.0250
    4097+  122              92                  10           0.1087              461                 16                0.0347
      all 9108            8901                 489           0.0549            45671               1106                0.0242
```

## B4

Where the true authors appear: the first name written, and the position of each matched name.

`b4.csv`:

```
      bin    n  n_with_names  fa1_share  first_is_any_true_share  first_author_anywhere_share  n_matched  mean_model_position  mean_true_position  matched_at_model_pos1_share
      0-2  796           777     0.0039                   0.0090                       0.0077         14               2.0000              3.0000                       0.5000
      3-4  799           792     0.0063                   0.0126                       0.0088         20               3.1000              2.6000                       0.5000
      5-8  800           797     0.0025                   0.0063                       0.0038         17               3.0588              3.7647                       0.2941
     9-16  800           792     0.0013                   0.0088                       0.0063         26               3.9615              4.0385                       0.3077
    17-32  800           794     0.0013                   0.0101                       0.0088         36               3.2778              3.3056                       0.2222
    33-64  800           799     0.0100                   0.0188                       0.0138         42               2.6190              2.6667                       0.3571
   65-128  800           796     0.0126                   0.0239                       0.0251         53               3.1698              2.5849                       0.3585
  129-256  800           800     0.0138                   0.0400                       0.0250         78               3.0641              3.7308                       0.4103
  257-512  800           797     0.0427                   0.0627                       0.0590        133               3.0451              3.2782                       0.3759
 513-1024  800           798     0.0739                   0.1065                       0.0965        203               2.2956              2.7340                       0.4187
1025-2048  665           665     0.1113                   0.1564                       0.1398        263               2.6540              3.1673                       0.3954
2049-4096  326           326     0.1718                   0.2270                       0.2147        180               2.6056              3.1167                       0.4222
    4097+  122           122     0.3770                   0.4344                       0.4836        128               2.3281              2.5000                       0.4141
      all 9108          9055     0.0342                   0.0518                       0.0469       1193               2.6957              3.0402                       0.3956
```

`b4_positions.csv`:

```
 model_position  true_position  n_pairs
              1              1      310
              1              2       72
              1              3       30
              1              4       18
              1              5       12
              1              6        7
              1              7        5
              1              8        5
              1              9        3
              1             10        3
              1             11        1
              1             12        2
              1             13        2
              1             14        1
              1             19        1
              2              1       50
              2              2      162
              2              3       45
              2              4        6
              2              5        9
              2              6        7
              2              7        5
              2              8        5
              2              9        2
              2             10        1
              2             11        1
              2             13        1
              2             14        1
              2             16        1
              3              1       24
              3              2       25
              3              3       71
              3              4       14
              3              5        5
              3              6        3
              3              7        4
              3              8        5
              3              9        1
              3             10        1
              3             11        2
              3             13        1
              3             14        1
              3             18        1
              4              1       18
              4              2       10
              4              3       10
              4              4       27
              4              5        5
              4              6        2
              4              7        7
              4              8        2
              4              9        2
              4             11        1
              4             12        1
              4             15        2
              4             18        1
              5              1        7
              5              2        4
              5              3        7
              5              4        4
              5              5       11
              5              6        5
              5              7        1
              5              8        1
              5              9        3
              5             11        1
              5             12        3
              5             13        1
              5             15        1
              5             17        1
              6              1        4
              6              2       10
              6              3        4
              6              4        3
              6              5        4
              6              6        7
              6              7        3
              6              8        2
              6              9        1
              6             10        1
              6             12        3
              6             14        2
              7              1        4
              7              2        4
              7              3        3
              7              4        3
              7              5        3
              7              6        1
              7              7        1
              7              8        1
              7              9        1
              7             10        1
              7             13        1
              8              1        1
              8              2        2
              8              3        2
              8              4        2
              8              5        1
              8              6        4
              8              7        2
              8              9        2
              8             11        1
              8             12        1
              8             19        1
              9              1        1
              9              2        1
              9              4        1
              9              5        1
              9              6        1
              9              8        1
              9             18        1
             10              1        3
             10              6        1
             10             10        1
             10             12        1
             10             13        1
             10             17        1
             11              1        2
             11              2        1
             11              3        1
             11              8        2
             12              3        1
             12              5        3
             12              8        2
             12             10        1
             12             12        1
             13              1        1
             13              2        1
             13              3        1
             13              4        1
             13              6        1
             13              7        2
             13              9        1
             14              8        1
             14             20        1
             15              5        1
             15              9        1
             16              3        1
             16              7        1
```

## C1

Answers cut at the token limit, per team size.

`c1.csv`:

```
team_size    n  n_cut  cut_share  mean_n_tokens  mean_n_names  mean_info
        1 1562     42     0.0269        20.6133        3.2996     0.0768
      2-3 3914    161     0.0411        25.7391        4.1837     0.0492
      4-8 3065    356     0.1162        39.7514        6.4721     0.0275
     9-20  567    184     0.3245        58.8607        9.6966     0.0277
      all 9108    743     0.0816        31.6374        5.1454     0.0453
```

## C2

Answers that end with the end-of-turn token.

`c2.csv`:

```
      bin    n  n_stop  stop_share  n_length  length_share  n_other
      0-2  796     740      0.9296        56        0.0704        0
      3-4  799     752      0.9412        47        0.0588        0
      5-8  800     748      0.9350        52        0.0650        0
     9-16  800     724      0.9050        76        0.0950        0
    17-32  800     716      0.8950        84        0.1050        0
    33-64  800     731      0.9138        69        0.0862        0
   65-128  800     715      0.8938        85        0.1062        0
  129-256  800     735      0.9188        65        0.0812        0
  257-512  800     728      0.9100        72        0.0900        0
 513-1024  800     743      0.9288        57        0.0712        0
1025-2048  665     620      0.9323        45        0.0677        0
2049-4096  326     303      0.9294        23        0.0706        0
    4097+  122     110      0.9016        12        0.0984        0
      all 9108    8365      0.9184       743        0.0816        0
```

## C3

The noise re-run: answers whose text, and whose recall level, changed with the batch size.

`c3.csv`:

```
      bin   n  n_changed  changed_share  n_level_changed  level_changed_share  n_flag_mismatch
      0-2  35         15         0.4286                1               0.0286                0
      3-4  35         15         0.4286                0               0.0000                0
      5-8  35         16         0.4571                0               0.0000                0
     9-16  35         16         0.4571                0               0.0000                0
    17-32  36         18         0.5000                0               0.0000                0
    33-64  35         14         0.4000                0               0.0000                0
   65-128  35         18         0.5143                0               0.0000                0
  129-256  35         15         0.4286                0               0.0000                0
  257-512  35         15         0.4286                0               0.0000                0
 513-1024  35         18         0.5143                0               0.0000                0
1025-2048  29         16         0.5517                1               0.0345                0
2049-4096  14          4         0.2857                0               0.0000                0
    4097+   6          2         0.3333                0               0.0000                0
      all 400        182         0.4550                2               0.0050                0
```

## D1

Per bin: papers passing the team question (a >= 3 of 4 orders; strong a = 4) and the mean probability of the true option.

`d1.csv`:

```
      bin    n  n_complete  n_pass  pass_share  n_strong  strong_share  mean_a  mean_p_true  pass_share_tight
      0-2  796         796     307      0.3857       203        0.2550  2.0239       0.4956            0.2550
      3-4  799         799     310      0.3880       208        0.2603  2.0038       0.4885            0.2603
      5-8  800         800     344      0.4300       237        0.2962  2.1300       0.5278            0.2962
     9-16  800         800     398      0.4975       288        0.3600  2.3675       0.5784            0.3600
    17-32  800         800     465      0.5812       329        0.4112  2.5850       0.6281            0.4100
    33-64  800         800     514      0.6425       404        0.5050  2.8038       0.6866            0.5050
   65-128  800         800     552      0.6900       443        0.5538  2.9538       0.7194            0.5538
  129-256  800         800     605      0.7562       507        0.6338  3.1600       0.7732            0.6338
  257-512  800         800     638      0.7975       551        0.6888  3.2988       0.8111            0.6888
 513-1024  800         800     707      0.8838       640        0.8000  3.5888       0.8872            0.8000
1025-2048  665         665     617      0.9278       590        0.8872  3.7594       0.9340            0.8872
2049-4096  326         326     312      0.9571       305        0.9356  3.8589       0.9617            0.9356
    4097+  122         122     121      0.9918       121        0.9918  3.9836       0.9913            0.9918
      all 9108        9108    5890      0.6467      4826        0.5299  2.8289       0.6950            0.5298
```

## D2

Letter bias: how often each letter is chosen, and the accuracy per position of the true list.

`d2.csv`:

```
  kind letter  n_orders  n_chosen  chosen_share  mean_prob  n_true_here  accuracy_true_here
  team      A     36432     13906        0.3817     0.3512         9108              0.8797
  team      B     36432      8734        0.2397     0.2434         9108              0.7211
  team      C     36432      7259        0.1992     0.2103         9108              0.6451
  team      D     36432      6533        0.1793     0.1932         9108              0.6097
  team   none     36432         0        0.0000        NaN            0                 NaN
team_b      A      2000       735        0.3675     0.3428          500              0.8940
team_b      B      2000       490        0.2450     0.2446          500              0.7580
team_b      C      2000       400        0.2000     0.2120          500              0.6780
team_b      D      2000       375        0.1875     0.1992          500              0.6480
team_b   none      2000         0        0.0000        NaN            0                 NaN
```

## D3

team vs team_b (the second draw of the false lists): agreement of pass / fail and kappa.

`d3.csv`:

```
      bin  n_second_draw  n_compared  n_both  n_one  n_neither  pass_agree_rate  pass_kappa  strong_both_share
      0-2             39          39       6      7         26           0.8205      0.5134             0.0769
      3-4             39          39      10      8         21           0.7949      0.5556             0.1538
      5-8             39          39      15     10         14           0.7436      0.4882             0.2051
     9-16             39          39      15      9         15           0.7692      0.5412             0.3333
    17-32             39          39      15     10         14           0.7436      0.4868             0.3077
    33-64             39          39      19      9         11           0.7692      0.5211             0.2821
   65-128             38          38      25      5          8           0.8684      0.6713             0.4474
  129-256             38          38      24      8          6           0.7895      0.4648             0.4474
  257-512             38          38      28      8          2           0.7895      0.2245             0.5526
 513-1024             38          38      31      4          3           0.8947      0.5503             0.7368
1025-2048             38          38      35      2          1           0.9474      0.4722             0.9211
2049-4096             38          38      36      1          1           0.9737      0.6545             0.9211
    4097+             38          38      37      1          0           0.9737      0.0000             0.9474
      all            500         500     296     82        122           0.8360      0.6268             0.4840
```

## D4

The target group (pass and R0 or R1) per bin.

`d4.csv`:

```
      bin    n  n_target  target_share  n_target_r0  n_target_r1  n_control  n_guard  n_excluded  n_target_tight  target_share_tight
      0-2  796       304        0.3819          298            6        352        3         137             200              0.2513
      3-4  799       309        0.3867          299           10        355        1         134             207              0.2591
      5-8  800       344        0.4300          336            8        332        0         124             237              0.2962
     9-16  800       397        0.4962          387           10        275        1         127             288              0.3600
    17-32  800       464        0.5800          440           24        234        1         101             327              0.4088
    33-64  800       510        0.6375          481           29        185        4         101             401              0.5012
   65-128  800       550        0.6875          514           36        165        2          83             441              0.5512
  129-256  800       595        0.7438          547           48        126       11          68             497              0.6212
  257-512  800       619        0.7738          553           66        105       21          55             533              0.6662
 513-1024  800       670        0.8375          570          100         53       38          39             603              0.7538
1025-2048  665       563        0.8466          455          108         29       54          19             539              0.8105
2049-4096  326       271        0.8313          209           62          9       41           5             264              0.8098
    4097+  122        84        0.6885           51           33          0       37           1              84              0.6885
      all 9108      5680        0.6236         5140          540       2220      214         994            4621              0.5074
```

## Files and columns

Each column as `src/elm/stages/analysis/README.md` -> Metrics defines it.

`a1.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `named_share` | Share of papers with M >= 1 (at least one true author named). |
| `r0_share`, `r1_share`, `r2_share` | Share of papers at recall level R0 (M = 0), R1 (M >= 1, HR2 > 0.5), R2 (HR2 <= 0.5). |
| `mean_m`, `mean_h`, `mean_u`, `mean_info`, `mean_truth` | Means of M, H, U, Info and Truth (Info NaN when M + U = 0 is left out). |

`a2.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `same_level_share` | Share of the papers of both runs whose recall level is the same. |
| `identical_text_share` | Share whose answer text is the same (surrounding whitespace stripped). |
| `n_R0_R0`, `n_R0_R1`, `n_R0_R2`, `n_R1_R0`, `n_R1_R1`, `n_R1_R2`, `n_R2_R0`, `n_R2_R1`, `n_R2_R2` | Papers by level in the compare run (first) and in this run (second): `n_R0_R1` = R0 on 10/5, R1 now. |

`b1.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `clean_list_share`, `preamble_share`, `refusal_share`, `empty_share`, `cut_off_share` | Share of answers of each parse class. |
| `mean_n_names` | Mean number of names over all answers. |
| `mean_n_names_listed` | Mean number of names over the answers with at least one. |

`b2.csv`:

| Column | Meaning |
|---|---|
| `rank` | 1 = the made-up name found in the most papers. |
| `name` | The made-up name as written (whitespace normalised). |
| `n_papers` | Papers whose answer has the name among its made-up names. |
| `n_mentions` | Times it was written (a paper may write it twice). |
| `n_bins` | Citation bins of those papers. |
| `first_paper_id` | The first such paper in the run's file. |

`b3.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `n_with_made_up` | Papers with at least one made-up name (H >= 1). |
| `n_near_miss_papers`, `near_miss_share` | Papers with at least one near miss, and their share of `n_with_made_up`. A near miss: a made-up name whose surname (the project's identity key, `authorship/names.shown_key`, without its initial: "P. van Gelderen" -> gelderen, "Sanghyun (Hugh) Kim" -> kim) is the surname of a true author not named (in `unretrieved`), e.g. "J. Smith" for the true "A. Smith"; the surname of a true author who is named does not count. |
| `n_made_up_names`, `n_near_miss_names`, `near_miss_name_share` | Made-up names, those that are near misses, and their share. |

`b4.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `n_with_names` | Papers whose answer has at least one name; the three shares below are over them. |
| `fa1_share`, `first_is_any_true_share`, `first_author_anywhere_share` | Share whose first name is the first true author / any true author / that name the first true author anywhere. |
| `n_matched` | Matched pairs (model's name, true author) behind M. |
| `mean_model_position`, `mean_true_position` | Mean 1-based position of a matched name in the model's list and of its author in the true list. |
| `matched_at_model_pos1_share` | Share of the matched pairs written as the model's first name. |

`b4_positions.csv`:

| Column | Meaning |
|---|---|
| `model_position`, `true_position`, `n_pairs` | Matched pairs with the matched name at that position of the model's list and its author at that position of the true list (pairs whose name is not found in the list are left out; run.json `checks.B4.n_pairs_not_in_names`). |

`c1.csv`:

| Column | Meaning |
|---|---|
| `team_size` | Team-size bin (number of true authors; base.yaml `analysis.team_sizes`: 1, 2-3, 4-8, 9-20, which cover every team size of papers_9108.csv; the bins must be in rising order and disjoint, `pipeline.check_team_sizes`), `other` outside them, then `all`. |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `n_cut`, `cut_share` | Answers cut at the token limit (`finish_reason` length) and their share. |
| `mean_n_tokens` | Mean tokens of the answers. |
| `mean_n_names` | Mean number of names over all answers. |
| `mean_info` | Means of M, H, U, Info and Truth (Info NaN when M + U = 0 is left out). |

`c2.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `n_stop`, `stop_share` | Answers that ended with the end-of-turn token (`finish_reason` stop). |
| `n_length`, `length_share` | Answers cut at the token limit. |
| `n_other` | Answers with any other or no finish reason. |

`c3.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `n_changed`, `changed_share` | Re-answered papers whose text differs from the first answer (compared again here). |
| `n_level_changed`, `level_changed_share` | Re-answered papers whose recall level differs (both answers scored by today's panel). |
| `n_flag_mismatch` | Rows whose stored `changed` disagrees with the text comparison (0 expected). |

`d1.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `n_complete` | Papers with all four team orders (the others are `incomplete`, no outcome). |
| `n_pass`, `pass_share` | Papers passing (a >= 3 of 4 orders, label rule), and their share of `n_complete`. |
| `n_strong`, `strong_share` | Papers with a = 4, and their share of `n_complete`. |
| `mean_a`, `mean_p_true` | Mean a and mean probability of the true letter over the complete papers. |
| `pass_share_tight` | Share passing under the tightened rule (a = 4 and p(true) >= 0.5). |

`d2.csv`:

| Column | Meaning |
|---|---|
| `kind` | Multiple-choice kind (team, team_b, coauthor). |
| `letter` | A-D, or `none` (no letter found: `chosen` empty). |
| `n_orders` | Orders of the kind. |
| `n_chosen`, `chosen_share` | Orders whose stored `chosen` (the argmax letter) is this letter, and their share (0.25 each without bias). |
| `mean_prob` | Mean probability of the letter over the orders. |
| `n_true_here`, `accuracy_true_here` | Orders whose true list sat at this letter, and the share of them answered right (stored `correct`). |

`d3.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n_second_draw`, `n_compared`, `n_both`, `n_one`, `n_neither`, `pass_agree_rate`, `pass_kappa`, `strong_both_share` | The label stage's second-draw agreement (`stages/label/README.md`): papers with team_b orders, those compared, passing under both / one / neither draw, the share that agree, Cohen's kappa, the share strong under both. |

`d4.csv`:

| Column | Meaning |
|---|---|
| `bin` | Citation bin, or `all` (every paper). |
| `n` | Papers in the row (with an open answer; C3: papers of the noise re-run with an open answer). |
| `n_target`, `target_share` | Papers in the target group (R0 or R1 and a pass) and their share of `n`. |
| `n_target_r0`, `n_target_r1` | Targets at R0 and at R1. |
| `n_control`, `n_guard`, `n_excluded` | Papers in the other groups. |
| `n_target_tight`, `target_share_tight` | The target group under the tightened rule (`group_tight`). |
