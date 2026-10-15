# Run `2026-10-15_qwen3-32b_v3_pilot_b` -- Step 2: steering vectors of method `c1`

Written by the code (`elm.stages.vectors.report`). Settings and upstream runs are in `run.json`; how the
method reads its states: `src/elm/stages/vectors/methods/`; the aggregations and the shuffled controls: `aggregation.py`;
the checks: `checks.py`. Every column is defined in `src/elm/stages/vectors/README.md` (Metrics).

## Result in 3 sentences

1. Vectors of method `c1` were built from 2327 of 2328 build papers (targets under `group_tight` in bins all of the build part; 1 skipped without false lists, 0 with fewer than usual, 0 with a list from the build + tune pool, 0 tokenisation fallbacks): aggregations ['mean', 'median', 'pca'] plus 10 label-shuffled controls, every vector stored at unit length with its natural norm in manifest.csv.
2. The false lists drawn from the build part only (build_pool) are recorded in build_false_lists.jsonl; leakage share of the build texts over the 5274 tune + test papers 0.242. The false lists lie on average 0.28 citation bins from their paper's own bin (at most 8; lists per distance {'0': 5604, '1': 1064, '2': 190, '3': 61, '4': 23, '5': 22, '6': 8, '7': 7, '8': 2}). No wmean vector was built.
3. States of 766 tune papers (on their team items' lists) were kept for the separation check. Split-half cosine of the mean vector: real 0.65, shuffled -0.08.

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

Build papers: 2328 (targets under `group_tight` in bins all of the build part), 2327 of them with false lists and so in the vectors; tune papers with states: 766. The pool the false lists are drawn from is the whole build part of the split (every group and bin), whatever the selection, so every false list keeps its bin match.

## Natural norm per layer

```
file   vectors_mean.pt  vectors_median.pt  vectors_pca.pt  vectors_shuffled1.pt  vectors_shuffled10.pt  vectors_shuffled2.pt  vectors_shuffled3.pt  vectors_shuffled4.pt  vectors_shuffled5.pt  vectors_shuffled6.pt  vectors_shuffled7.pt  vectors_shuffled8.pt  vectors_shuffled9.pt
layer                                                                                                                                                                                                                                                                                 
0                0.010              0.024           0.242                 0.011                  0.013                 0.015                 0.012                 0.011                 0.016                 0.011                 0.017                 0.014                 0.014
4                0.025              0.043           0.600                 0.026                  0.027                 0.040                 0.032                 0.031                 0.026                 0.037                 0.049                 0.026                 0.031
8                0.036              0.061           0.707                 0.050                  0.052                 0.062                 0.054                 0.056                 0.044                 0.063                 0.078                 0.051                 0.057
12               0.068              0.168           1.023                 0.077                  0.082                 0.098                 0.078                 0.095                 0.063                 0.094                 0.106                 0.081                 0.088
16               0.129              0.253           1.515                 0.097                  0.115                 0.126                 0.095                 0.126                 0.084                 0.112                 0.128                 0.108                 0.113
20               0.899              0.988           2.961                 0.163                  0.193                 0.191                 0.146                 0.186                 0.122                 0.162                 0.286                 0.145                 0.171
24              17.260             16.749          15.961                 0.339                  0.336                 0.365                 0.318                 0.327                 0.301                 0.289                 0.502                 0.360                 0.348
28              20.431             19.773          19.759                 0.360                  0.348                 0.368                 0.335                 0.361                 0.304                 0.297                 0.526                 0.379                 0.381
32              18.363             17.786          17.971                 0.326                  0.318                 0.336                 0.301                 0.340                 0.270                 0.269                 0.475                 0.337                 0.338
36              16.299             15.768          16.256                 0.301                  0.292                 0.347                 0.284                 0.332                 0.247                 0.250                 0.410                 0.309                 0.318
40              18.814             18.212          13.158                 0.368                  0.428                 0.598                 0.406                 0.474                 0.378                 0.502                 0.611                 0.452                 0.472
44             106.425            105.317          39.931                 0.840                  0.935                 1.067                 0.965                 1.047                 0.932                 1.117                 1.162                 0.996                 1.011
48             205.464            205.879          93.255                 1.734                  1.835                 1.993                 1.792                 2.203                 1.724                 1.888                 2.089                 1.741                 1.743
52             348.169            343.765         137.634                 3.061                  3.046                 3.264                 3.359                 3.698                 3.186                 2.973                 3.183                 2.707                 2.601
56             526.761            518.679         177.759                 5.047                  4.595                 5.108                 5.181                 5.755                 4.894                 4.709                 4.902                 4.173                 4.170
60             719.818            702.875         226.951                 7.885                  6.938                 7.604                 7.677                 8.663                 7.608                 7.133                 7.188                 6.073                 6.380
```

## Checks (mean / min / max over layers)

```
                                                                                            mean    min    max
check                aggregation kind     subset       other                                                  
cosine_aggregations  mean        real                  median                              0.850  0.421  1.000
                                                       pca                                 0.496  0.020  0.966
                     median      real                  pca                                 0.494 -0.294  0.966
cosine_layers        mean        real                  next layer                          0.818  0.392  0.968
                                 shuffled              next layer                          0.839  0.493  0.964
                     median      real                  next layer                          0.787  0.434  0.968
                     pca         real                  next layer                          0.715 -0.861  0.967
cosine_shuffled_real mean        shuffled after        mean                                0.000 -0.000  0.000
                                          before       mean                                0.006 -0.983  0.938
cosine_top_bins      mean        real     top_bins     513-1024,1025-2048,2049-4096,4097+  0.897  0.445  0.999
separation           mean        real     tune_control                                     0.569  0.490  0.610
                                                       strong                              0.569  0.490  0.610
                                          tune_target                                      0.834  0.493  0.998
                                                       strong                              0.834  0.493  0.998
                                 shuffled tune_control                                     0.504  0.385  0.630
                                          tune_target                                      0.485  0.270  0.678
                     median      real     tune_control                                     0.582  0.510  0.610
                                          tune_target                                      0.834  0.496  0.998
                     pca         real     tune_control                                     0.555  0.475  0.620
                                          tune_target                                      0.743  0.426  0.993
split_half           mean        real     all                                              0.648 -0.439  1.000
                                          strong                                           0.648 -0.439  1.000
                                 shuffled all                                             -0.079 -0.136  0.025
                                          strong                                          -0.079 -0.136  0.025
                     median      real     all                                              0.806 -0.036  1.000
                     pca         real     all                                              0.594 -0.699  0.996
```

## Typical hidden-state norm per layer

```
 layer  typical_norm  last_prompt  generated  n_papers  n_positions
     0        26.121       23.507     26.450       200         6508
     1        41.201       32.520     41.649       200         6508
     2        49.811       35.916     50.368       200         6508
     3        57.619       42.382     58.383       200         6508
     4        67.039       48.392     68.091       200         6508
     5        78.688       53.803     79.826       200         6508
     6        89.100       60.547     90.692       200         6508
     7       109.971       73.236    111.304       200         6508
     8       121.131       82.423    122.729       200         6508
     9       135.797       88.356    136.943       200         6508
    10       143.112       96.272    143.946       200         6508
    11       144.877       98.703    145.873       200         6508
    12       148.435      102.738    149.273       200         6508
    13       154.482      105.635    155.525       200         6508
    14       159.260      108.383    160.292       200         6508
    15       163.927      112.582    165.099       200         6508
    16       168.367      116.137    169.544       200         6508
    17       172.239      115.876    173.604       200         6508
    18       175.612      122.519    176.805       200         6508
    19       178.260      125.088    179.341       200         6508
    20       179.008      128.728    180.072       200         6508
    21       184.229      139.151    185.168       200         6508
    22       186.334      145.999    187.180       200         6508
    23       187.451      151.545    188.421       200         6508
    24       189.834      163.825    190.621       200         6508
    25       196.685      168.554    197.550       200         6508
    26       205.549      177.876    206.394       200         6508
    27       214.771      170.763    215.570       200         6508
    28       218.469      171.642    219.441       200         6508
    29       226.422      177.844    227.621       200         6508
    30       217.558      179.028    218.591       200         6508
    31       211.613      189.232    212.588       200         6508
    32       210.517      182.019    211.273       200         6508
    33       222.205      184.779    223.155       200         6508
    34       222.739      186.609    223.372       200         6508
    35       219.157      182.999    220.085       200         6508
    36       215.491      188.687    216.221       200         6508
    37       208.354      183.569    209.055       200         6508
    38       202.610      180.103    203.482       200         6508
    39       201.553      192.596    202.082       200         6508
    40       206.004      194.959    206.540       200         6508
    41       206.977      195.661    207.634       200         6508
    42       207.189      197.200    207.814       200         6508
    43       207.338      205.427    207.848       200         6508
    44       212.488      217.487    211.681       200         6508
    45       225.983      263.656    225.192       200         6508
    46       238.539      277.362    237.558       200         6508
    47       259.573      305.729    258.089       200         6508
    48       279.282      350.301    277.588       200         6508
    49       311.146      351.816    309.695       200         6508
    50       356.577      404.022    355.026       200         6508
    51       426.272      413.198    427.726       200         6508
    52       512.293      482.898    514.750       200         6508
    53       609.074      543.293    612.206       200         6508
    54       741.428      650.886    744.976       200         6508
    55       849.970      798.384    853.043       200         6508
    56       948.462      935.927    948.877       200         6508
    57      1033.119     1049.566   1032.077       200         6508
    58      1106.902     1145.878   1104.145       200         6508
    59      1194.548     1255.003   1192.035       200         6508
    60      1305.909     1419.753   1302.260       200         6508
    61      1474.442     1659.542   1468.866       200         6508
    62      1853.167     2216.500   1843.097       200         6508
    63      1654.080     2298.462   1639.647       200         6508
```
