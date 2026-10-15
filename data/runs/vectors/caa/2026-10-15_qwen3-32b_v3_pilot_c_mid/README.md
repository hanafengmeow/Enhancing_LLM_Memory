# Run `2026-10-15_qwen3-32b_v3_pilot_c_mid` -- Step 2: steering vectors of method `c1`

Written by the code (`elm.stages.vectors.report`). Settings and upstream runs are in `run.json`; how the
method reads its states: `src/elm/stages/vectors/methods/`; the aggregations and the shuffled controls: `aggregation.py`;
the checks: `checks.py`. Every column is defined in `src/elm/stages/vectors/README.md` (Metrics).

## Result in 3 sentences

1. Vectors of method `c1` were built from 945 of 946 build papers (targets under `group_tight` in bins 33-64,65-128,129-256,257-512 of the build part; 1 skipped without false lists, 0 with fewer than usual, 0 with a list from the build + tune pool, 0 tokenisation fallbacks): aggregations ['mean', 'median', 'pca'] plus 10 label-shuffled controls, every vector stored at unit length with its natural norm in manifest.csv.
2. The false lists drawn from the build part only (build_pool) are recorded in build_false_lists.jsonl; leakage share of the build texts over the 5274 tune + test papers 0.160. The false lists lie on average 0.16 citation bins from their paper's own bin (at most 5; lists per distance {'0': 2468, '1': 317, '2': 36, '3': 8, '5': 6}). No wmean vector was built.
3. States of 766 tune papers (on their team items' lists) were kept for the separation check. Split-half cosine of the mean vector: real 0.60, shuffled 0.00.

## Files

| File | One row is |
|------|------------|
| `manifest.csv` | one vector file and one layer: `file`, `method`, `aggregation`, `kind` (real / shuffled), `seed`, `n_papers`, `group_column` and `bins` (the build targets the vector came from: the split column whose targets they are, and `all` or the citation bins), `layer`, `natural_norm` (the vector's length at that layer before it was scaled to 1; a shuffled vector's after its real component was removed) |
| `typical_norm.csv` | one layer: `typical_norm` (median hidden-state norm at the last prompt token and the generated positions, pooled: the unit of alpha), `last_prompt`, `generated`, `n_papers`, `n_positions` |
| `checks.csv` | one check at one layer: `check` (split_half / separation / cosine_aggregations / cosine_methods / cosine_top_bins / cosine_shuffled_real / cosine_layers), `method`, `aggregation`, `kind`, `seed`, `subset`, `layer`, `value`, `n`, `other` |
| `build_false_lists.jsonl` | one build paper: `paper_id`, `lists` (the false lists of its texts, shared format), `sources` (the papers they are the teams of), `bin_window`, `over_cap`, `et_al_mismatch` (how the real_team rule had to stretch), `pool_fallback` (`dev` when a list came from the build + tune pool because the build pool ran dry; see `run.json` -> `settings.negatives` for where the lists come from) |
| `diffs_c1.pt` | the build papers' differences, bf16 `[n_papers, n_layers, d]` with `paper_ids`, `skipped`, `n_fallback` (git-ignored) |
| `states_tune.pt` | the tune papers' `pos` and `neg` states (bf16) with `paper_ids` and `groups`, for the separation check |
| `vectors_mean.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_median.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_pca.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled1.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled10.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled2.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled3.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled4.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled5.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled6.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled7.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled8.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |
| `vectors_shuffled9.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |

Build papers: 946 (targets under `group_tight` in bins 33-64,65-128,129-256,257-512 of the build part), 945 of them with false lists and so in the vectors; tune papers with states: 766. The pool the false lists are drawn from is the whole build part of the split (every group and bin), whatever the selection, so every false list keeps its bin match.

## Natural norm per layer

```
file   vectors_mean.pt  vectors_median.pt  vectors_pca.pt  vectors_shuffled1.pt  vectors_shuffled10.pt  vectors_shuffled2.pt  vectors_shuffled3.pt  vectors_shuffled4.pt  vectors_shuffled5.pt  vectors_shuffled6.pt  vectors_shuffled7.pt  vectors_shuffled8.pt  vectors_shuffled9.pt
layer                                                                                                                                                                                                                                                                                 
0                0.013              0.028           0.252                 0.030                  0.034                 0.027                 0.027                 0.021                 0.019                 0.021                 0.017                 0.031                 0.024
4                0.038              0.053           0.603                 0.058                  0.061                 0.048                 0.075                 0.046                 0.051                 0.042                 0.041                 0.067                 0.057
8                0.059              0.083           0.719                 0.101                  0.102                 0.084                 0.114                 0.072                 0.091                 0.077                 0.082                 0.103                 0.083
12               0.098              0.184           1.062                 0.153                  0.160                 0.135                 0.163                 0.111                 0.129                 0.132                 0.125                 0.173                 0.135
16               0.168              0.278           1.525                 0.236                  0.193                 0.181                 0.218                 0.149                 0.160                 0.187                 0.164                 0.230                 0.169
20               0.919              1.012           2.877                 0.496                  0.278                 0.296                 0.413                 0.406                 0.231                 0.312                 0.320                 0.474                 0.289
24              17.274             16.885          15.031                 0.770                  0.475                 0.513                 0.690                 0.771                 0.486                 0.535                 0.644                 0.722                 0.592
28              20.475             19.985          19.254                 0.784                  0.479                 0.578                 0.730                 0.803                 0.505                 0.580                 0.658                 0.739                 0.636
32              18.420             18.002          17.653                 0.717                  0.440                 0.531                 0.681                 0.733                 0.459                 0.544                 0.600                 0.656                 0.577
36              16.346             15.956          16.134                 0.679                  0.436                 0.523                 0.637                 0.631                 0.422                 0.521                 0.534                 0.644                 0.565
40              18.728             18.237          13.021                 0.852                  0.723                 0.848                 0.952                 1.079                 0.743                 0.819                 0.677                 0.884                 0.868
44             104.019            103.628          63.188                 1.556                  1.435                 1.553                 2.041                 2.117                 1.439                 1.634                 1.851                 1.744                 1.537
48             200.179            201.483         133.164                 2.174                  2.658                 2.886                 3.839                 3.483                 2.542                 2.952                 2.945                 2.914                 2.481
52             336.183            334.589         149.732                 3.357                  4.087                 4.380                 6.389                 5.490                 4.160                 4.405                 4.401                 4.642                 3.937
56             508.821            505.817         185.404                 5.352                  6.585                 6.842                 9.907                 8.243                 6.466                 6.671                 6.829                 7.284                 5.967
60             694.552            685.947         228.512                 8.271                  9.600                10.292                14.052                11.694                 9.778                 9.530                10.266                10.941                 8.980
```

## Checks (mean / min / max over layers)

```
                                                                                            mean    min    max
check                aggregation kind     subset       other                                                  
cosine_aggregations  mean        real                  median                              0.843  0.187  1.000
                                                       pca                                 0.484  0.005  0.958
                     median      real                  pca                                 0.443 -0.610  0.956
cosine_layers        mean        real                  next layer                          0.820  0.422  0.968
                                 shuffled              next layer                          0.842  0.495  0.966
                     median      real                  next layer                          0.768  0.416  0.968
                     pca         real                  next layer                          0.681 -0.884  0.967
cosine_shuffled_real mean        shuffled after        mean                                0.000 -0.000  0.000
                                          before       mean                               -0.115 -0.962  0.948
cosine_top_bins      mean        real     top_bins     513-1024,1025-2048,2049-4096,4097+    NaN    NaN    NaN
separation           mean        real     tune_control                                     0.572  0.480  0.610
                                                       strong                              0.572  0.480  0.610
                                          tune_target                                      0.826  0.502  0.998
                                                       strong                              0.826  0.502  0.998
                                 shuffled tune_control                                     0.500  0.355  0.625
                                          tune_target                                      0.505  0.352  0.655
                     median      real     tune_control                                     0.589  0.520  0.640
                                          tune_target                                      0.836  0.511  0.998
                     pca         real     tune_control                                     0.544  0.385  0.610
                                          tune_target                                      0.758  0.396  0.998
split_half           mean        real     all                                              0.604 -0.602  1.000
                                          strong                                           0.604 -0.602  1.000
                                 shuffled all                                              0.005 -0.053  0.194
                                          strong                                           0.005 -0.053  0.194
                     median      real     all                                              0.712 -0.229  0.999
                     pca         real     all                                              0.485 -0.981  0.986
```

## Typical hidden-state norm per layer

```
 layer  typical_norm  last_prompt  generated  n_papers  n_positions
     0        26.578       23.503     26.929       200         6374
     1        41.543       32.519     41.984       200         6374
     2        50.484       35.893     51.043       200         6374
     3        58.197       42.351     59.218       200         6374
     4        67.987       48.346     69.049       200         6374
     5        80.168       53.745     81.919       200         6374
     6        90.988       60.391     93.204       200         6374
     7       110.535       73.147    111.795       200         6374
     8       121.842       82.271    123.294       200         6374
     9       135.917       88.256    137.155       200         6374
    10       143.456       96.176    144.592       200         6374
    11       146.017       98.516    147.233       200         6374
    12       149.474      102.646    150.739       200         6374
    13       155.597      105.582    156.598       200         6374
    14       160.394      108.419    161.507       200         6374
    15       165.221      112.653    166.228       200         6374
    16       169.716      116.170    170.614       200         6374
    17       173.538      115.964    174.604       200         6374
    18       176.812      122.588    177.869       200         6374
    19       179.579      125.152    180.745       200         6374
    20       180.301      128.749    181.655       200         6374
    21       185.540      139.152    186.596       200         6374
    22       187.704      146.189    188.914       200         6374
    23       188.776      151.571    189.751       200         6374
    24       190.909      163.916    191.714       200         6374
    25       197.808      168.526    198.887       200         6374
    26       206.512      177.863    207.359       200         6374
    27       215.683      170.833    216.565       200         6374
    28       219.472      171.550    220.595       200         6374
    29       227.131      177.792    228.409       200         6374
    30       217.945      178.943    219.000       200         6374
    31       212.490      189.170    213.438       200         6374
    32       211.385      181.921    212.142       200         6374
    33       222.918      184.798    223.822       200         6374
    34       223.236      186.616    224.057       200         6374
    35       219.440      182.916    220.234       200         6374
    36       215.536      188.507    216.249       200         6374
    37       208.095      183.409    208.871       200         6374
    38       202.813      180.200    203.633       200         6374
    39       201.616      192.528    202.220       200         6374
    40       206.073      194.806    206.771       200         6374
    41       207.136      195.790    207.718       200         6374
    42       206.914      197.375    207.515       200         6374
    43       206.792      205.606    207.137       200         6374
    44       211.341      217.366    210.611       200         6374
    45       224.304      263.812    223.709       200         6374
    46       237.795      277.376    236.608       200         6374
    47       259.065      305.488    257.605       200         6374
    48       279.628      349.472    277.598       200         6374
    49       311.396      350.935    309.448       200         6374
    50       356.477      403.260    354.653       200         6374
    51       426.499      412.534    427.782       200         6374
    52       512.942      481.367    515.706       200         6374
    53       613.229      541.051    616.312       200         6374
    54       749.922      649.517    752.928       200         6374
    55       862.724      794.087    866.255       200         6374
    56       964.123      935.528    965.535       200         6374
    57      1050.100     1047.840   1050.230       200         6374
    58      1120.160     1158.190   1118.330       200         6374
    59      1201.690     1264.940   1199.670       200         6374
    60      1307.300     1430.090   1303.280       200         6374
    61      1470.560     1669.690   1464.640       200         6374
    62      1839.420     2234.910   1828.360       200         6374
    63      1601.960     2353.240   1591.000       200         6374
```

## Code changes accepted

This run was continued across code commits whose differing files can change a run's rows in general; the user accepted each one with `--accept-code-change` (run.json `code_changes_accepted`, the same order):

- 2026-10-15T12:33:10: commit `51da00da4` -> `cd3bd10c9`, files `scripts/filter/run_local.py`, `scripts/gap/run.py`, `scripts/steer/run.py`, `scripts/vectors/build.py`, `src/elm/cli.py`, `src/elm/common/git/__init__.py`, `src/elm/common/git/git_cli.py`, `src/elm/common/git/publish.py`, `src/elm/common/provenance.py`, `src/elm/common/runs.py`, `src/elm/llm/loading.py`, `src/elm/stages/filter/measure/report.py`, `src/elm/stages/filter/measure/run.py`, `src/elm/stages/filter/pipeline.py`, `src/elm/stages/gap/candidates.py`, `src/elm/stages/gap/pipeline.py`, `src/elm/stages/gap/report.py`, `src/elm/stages/steer/pipeline.py`, `src/elm/stages/steer/report.py`, `src/elm/stages/vectors/aggregation.py`, `src/elm/stages/vectors/assemble.py`, `src/elm/stages/vectors/checks.py`, `src/elm/stages/vectors/diffs.py`, `src/elm/stages/vectors/pipeline.py`, `src/elm/stages/vectors/report.py`, `src/elm/stages/vectors/results.py`; reason: the GPU rows (diffs, states) were complete when the tail was OOM-killed at 51da00d; the tail is recomputed at the current code
