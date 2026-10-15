# Run `2026-10-15_qwen3-32b_v3_pilot_c_low` -- Step 2: steering vectors of method `c1`

Written by the code (`elm.stages.vectors.report`). Settings and upstream runs are in `run.json`; how the
method reads its states: `src/elm/stages/vectors/methods/`; the aggregations and the shuffled controls: `aggregation.py`;
the checks: `checks.py`. Every column is defined in `src/elm/stages/vectors/README.md` (Metrics).

## Result in 3 sentences

1. Vectors of method `c1` were built from 642 of 642 build papers (targets under `group_tight` in bins 0-2,3-4,5-8,9-16,17-32 of the build part; 0 skipped without false lists, 0 with fewer than usual, 0 with a list from the build + tune pool, 0 tokenisation fallbacks): aggregations ['mean', 'median', 'pca'] plus 10 label-shuffled controls, every vector stored at unit length with its natural norm in manifest.csv.
2. The false lists drawn from the build part only (build_pool) are recorded in build_false_lists.jsonl; leakage share of the build texts over the 5274 tune + test papers 0.119. The false lists lie on average 0.32 citation bins from their paper's own bin (at most 8; lists per distance {'0': 1482, '1': 353, '2': 51, '3': 18, '4': 10, '5': 5, '6': 2, '7': 3, '8': 2}). No wmean vector was built.
3. States of 766 tune papers (on their team items' lists) were kept for the separation check. Split-half cosine of the mean vector: real 0.52, shuffled 0.01.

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

Build papers: 642 (targets under `group_tight` in bins 0-2,3-4,5-8,9-16,17-32 of the build part), 642 of them with false lists and so in the vectors; tune papers with states: 766. The pool the false lists are drawn from is the whole build part of the split (every group and bin), whatever the selection, so every false list keeps its bin match.

## Natural norm per layer

```
file   vectors_mean.pt  vectors_median.pt  vectors_pca.pt  vectors_shuffled1.pt  vectors_shuffled10.pt  vectors_shuffled2.pt  vectors_shuffled3.pt  vectors_shuffled4.pt  vectors_shuffled5.pt  vectors_shuffled6.pt  vectors_shuffled7.pt  vectors_shuffled8.pt  vectors_shuffled9.pt
layer                                                                                                                                                                                                                                                                                 
0                0.016              0.033           0.238                 0.031                  0.026                 0.034                 0.037                 0.025                 0.021                 0.029                 0.039                 0.026                 0.025
4                0.034              0.064           0.599                 0.063                  0.065                 0.067                 0.066                 0.057                 0.057                 0.057                 0.079                 0.051                 0.057
8                0.062              0.100           0.714                 0.108                  0.102                 0.108                 0.110                 0.114                 0.106                 0.105                 0.119                 0.097                 0.108
12               0.093              0.193           0.989                 0.188                  0.193                 0.184                 0.166                 0.156                 0.158                 0.157                 0.186                 0.132                 0.184
16               0.128              0.268           1.464                 0.247                  0.262                 0.241                 0.233                 0.207                 0.188                 0.195                 0.239                 0.168                 0.231
20               0.617              0.725           2.588                 0.394                  0.388                 0.343                 0.337                 0.313                 0.367                 0.260                 0.361                 0.247                 0.424
24              11.163             10.650           9.738                 0.689                  0.718                 0.744                 0.613                 0.574                 0.617                 0.605                 0.847                 0.605                 0.657
28              13.265             12.594          12.688                 0.708                  0.753                 0.774                 0.613                 0.615                 0.652                 0.643                 0.859                 0.656                 0.721
32              11.954             11.390          11.714                 0.644                  0.692                 0.687                 0.559                 0.575                 0.596                 0.576                 0.756                 0.563                 0.666
36              10.599             10.111          10.801                 0.599                  0.661                 0.640                 0.523                 0.531                 0.536                 0.541                 0.695                 0.512                 0.594
40              12.222             11.716           9.440                 0.970                  0.929                 1.036                 0.799                 0.793                 0.816                 0.958                 1.222                 0.712                 0.723
44              78.343             77.006          20.986                 2.258                  1.749                 2.207                 1.785                 1.593                 1.882                 1.936                 2.367                 1.860                 1.442
48             156.902            155.566          66.657                 3.650                  3.055                 3.731                 3.210                 3.082                 3.111                 3.583                 4.051                 3.612                 2.788
52             260.630            256.230         185.211                 5.115                  4.855                 5.588                 4.627                 4.998                 5.155                 5.436                 5.949                 5.595                 4.884
56             396.912            387.305         243.052                 7.517                  7.214                 8.860                 7.009                 7.696                 8.183                 8.397                 8.547                 8.568                 7.860
60             543.165            525.846         268.633                11.115                 10.524                12.616                10.363                11.147                12.293                12.486                11.920                12.366                11.464
```

## Checks (mean / min / max over layers)

```
                                                                                            mean    min    max
check                aggregation kind     subset       other                                                  
cosine_aggregations  mean        real                  median                              0.860  0.436  1.000
                                                       pca                                 0.494  0.010  0.951
                     median      real                  pca                                 0.494 -0.333  0.953
cosine_layers        mean        real                  next layer                          0.823  0.430  0.968
                                 shuffled              next layer                          0.844  0.520  0.964
                     median      real                  next layer                          0.771  0.441  0.967
                     pca         real                  next layer                          0.716 -0.934  0.966
cosine_shuffled_real mean        shuffled after        mean                               -0.000 -0.000  0.000
                                          before       mean                                0.048 -0.974  0.943
cosine_top_bins      mean        real     top_bins     513-1024,1025-2048,2049-4096,4097+    NaN    NaN    NaN
separation           mean        real     tune_control                                     0.572  0.490  0.605
                                                       strong                              0.572  0.490  0.605
                                          tune_target                                      0.830  0.484  0.998
                                                       strong                              0.830  0.484  0.998
                                 shuffled tune_control                                     0.512  0.410  0.630
                                          tune_target                                      0.505  0.350  0.640
                     median      real     tune_control                                     0.580  0.495  0.615
                                          tune_target                                      0.833  0.488  0.998
                     pca         real     tune_control                                     0.555  0.455  0.620
                                          tune_target                                      0.761  0.428  0.998
split_half           mean        real     all                                              0.521 -0.609  0.999
                                          strong                                           0.521 -0.609  0.999
                                 shuffled all                                              0.005 -0.056  0.071
                                          strong                                           0.005 -0.056  0.071
                     median      real     all                                              0.679 -0.199  0.999
                     pca         real     all                                              0.377 -0.764  0.976
```

## Typical hidden-state norm per layer

```
 layer  typical_norm  last_prompt  generated  n_papers  n_positions
     0        25.956       23.501     26.177       200         7593
     1        40.611       32.543     40.977       200         7593
     2        49.540       35.918     50.040       200         7593
     3        57.460       42.355     58.028       200         7593
     4        66.707       48.347     67.646       200         7593
     5        78.538       53.753     79.438       200         7593
     6        89.430       60.501     90.571       200         7593
     7       109.284       73.207    110.360       200         7593
     8       120.396       82.331    121.569       200         7593
     9       136.260       88.408    137.209       200         7593
    10       143.173       96.357    144.063       200         7593
    11       145.264       98.719    146.184       200         7593
    12       148.781      102.807    149.741       200         7593
    13       154.279      105.726    155.052       200         7593
    14       159.199      108.494    159.991       200         7593
    15       163.952      112.702    164.982       200         7593
    16       168.495      116.249    169.532       200         7593
    17       172.656      116.083    173.658       200         7593
    18       175.965      122.605    177.012       200         7593
    19       178.146      125.006    179.255       200         7593
    20       179.215      128.665    180.279       200         7593
    21       184.006      139.064    185.008       200         7593
    22       185.843      146.106    186.943       200         7593
    23       187.155      151.615    188.044       200         7593
    24       189.870      163.999    190.790       200         7593
    25       195.799      168.635    196.595       200         7593
    26       205.054      177.650    205.795       200         7593
    27       213.962      170.680    214.783       200         7593
    28       217.574      171.403    218.594       200         7593
    29       225.917      177.729    226.858       200         7593
    30       216.633      178.934    217.621       200         7593
    31       210.524      188.883    211.395       200         7593
    32       208.683      181.857    209.605       200         7593
    33       221.822      184.532    222.660       200         7593
    34       222.215      186.358    222.923       200         7593
    35       218.448      182.988    219.111       200         7593
    36       214.583      188.631    215.482       200         7593
    37       207.664      183.452    208.214       200         7593
    38       202.185      180.181    202.773       200         7593
    39       201.361      192.592    201.832       200         7593
    40       205.860      194.684    206.317       200         7593
    41       207.763      195.344    208.276       200         7593
    42       208.091      197.114    208.584       200         7593
    43       208.625      205.223    209.170       200         7593
    44       213.995      217.537    213.408       200         7593
    45       229.215      263.541    228.514       200         7593
    46       241.803      278.239    240.768       200         7593
    47       263.007      307.067    261.735       200         7593
    48       281.520      351.809    279.784       200         7593
    49       310.300      353.647    309.013       200         7593
    50       357.148      406.657    355.876       200         7593
    51       424.147      414.840    425.014       200         7593
    52       505.635      482.927    507.167       200         7593
    53       603.237      542.257    605.784       200         7593
    54       720.906      631.772    724.634       200         7593
    55       828.132      754.221    831.570       200         7593
    56       927.711      888.993    929.314       200         7593
    57      1014.506     1004.924   1014.846       200         7593
    58      1095.962     1123.552   1094.297       200         7593
    59      1191.455     1251.878   1189.578       200         7593
    60      1307.914     1432.302   1304.614       200         7593
    61      1490.027     1689.502   1483.705       200         7593
    62      1905.637     2290.699   1894.553       200         7593
    63      1732.377     2548.281   1716.957       200         7593
```
