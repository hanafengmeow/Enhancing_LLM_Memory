# Run `2026-10-18_qwen3-32b_full2_kn` -- Step 2: steering vectors of method `c1`

Written by the code (`elm.stages.vectors.report`). Settings and upstream runs are in `run.json`; how the
method reads its states: `src/elm/stages/vectors/methods/`; the aggregations and the shuffled controls: `aggregation.py`;
the checks: `checks.py`. Every column is defined in `src/elm/stages/vectors/README.md` (Metrics).

## Result in 3 sentences

1. Vectors of method `c1` were built from 3337 of 3337 build papers (known+notsure papers of the build part, column `group`, bins all; 0 skipped without false lists, 2 with fewer than usual, 0 with a list from the build + tune pool, 0 tokenisation fallbacks): aggregations ['mean', 'median', 'pca', 'wmean'] plus 10 label-shuffled controls, every vector stored at unit length with its natural norm in manifest.csv.
2. The false lists drawn from the build part only (build_pool) are recorded in build_false_lists.jsonl; leakage share of the build texts over the 5662 tune + test papers 0.285. The false lists lie on average 0.34 citation bins from their paper's own bin (at most 12; lists per distance {'0': 7968, '1': 1490, '2': 253, '3': 98, '4': 81, '5': 36, '6': 22, '7': 17, '8': 14, '9': 14, '10': 7, '11': 5, '12': 2}). wmean used tau 8.0 (effective papers 1987.4, 0 without a margin).
3. No tune states were kept and no checks were run (vectors.checks false).

## Files

| File | One row is |
|------|------------|
| `manifest.csv` | one vector file and one layer: `file`, `method`, `aggregation`, `kind` (real / shuffled), `seed`, `n_papers`, `groups`, `group_column` and `bins` (the build papers the vector came from: the split groups joined by `+`, the split column under which the known ones are known, and `all` or the citation bins), `layer`, `natural_norm` (the vector's length at that layer before it was scaled to 1; a shuffled vector's after its real component was removed) |
| `typical_norm.csv` | one layer: `typical_norm` (median hidden-state norm at the last prompt token and the generated positions, pooled: the unit of alpha), `last_prompt`, `generated`, `n_papers`, `n_positions` |
| `checks.csv` | one check at one layer: `check` (split_half / separation / cosine_aggregations / cosine_methods / cosine_top_bins / cosine_shuffled_real / cosine_layers), `method`, `aggregation`, `kind`, `seed`, `subset`, `layer`, `value`, `n`, `other` |
| `build_false_lists.jsonl` | one build paper: `paper_id`, `lists` (the false lists of its texts, shared format), `sources` (the papers they are the teams of), `bin_window`, `over_cap`, `et_al_mismatch` (how the real_team rule had to stretch), `pool_fallback` (`dev` when a list came from the build + tune pool because the build pool ran dry; see `run.json` -> `settings.negatives` for where the lists come from) |
| `vectors/caa/2026-10-18_qwen3-32b_full_knr/diffs_c1.pt` | the build papers' differences, read from that vectors run (its file, not copied here) |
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
| `vectors_wmean.pt` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |

Build papers: 3337 (known+notsure papers of the build part, column `group`, bins all), 3337 of them with false lists and so in the vectors; tune papers with states: 0. The pool the false lists are drawn from is the whole build part of the split (every group and bin), whatever the selection, so every false list keeps its bin match.

## Natural norm per layer

```
file   vectors_mean.pt  vectors_median.pt  vectors_pca.pt  vectors_shuffled1.pt  vectors_shuffled10.pt  vectors_shuffled2.pt  vectors_shuffled3.pt  vectors_shuffled4.pt  vectors_shuffled5.pt  vectors_shuffled6.pt  vectors_shuffled7.pt  vectors_shuffled8.pt  vectors_shuffled9.pt  vectors_wmean.pt
layer                                                                                                                                                                                                                                                                                                   
0                0.005              0.021           0.232                 0.012                  0.014                 0.010                 0.013                 0.011                 0.010                 0.010                 0.014                 0.018                 0.010             0.008
4                0.014              0.033           0.594                 0.019                  0.027                 0.025                 0.025                 0.024                 0.031                 0.026                 0.026                 0.038                 0.021             0.020
8                0.023              0.054           0.702                 0.041                  0.051                 0.052                 0.041                 0.043                 0.050                 0.047                 0.045                 0.054                 0.041             0.038
12               0.050              0.146           1.026                 0.071                  0.074                 0.077                 0.064                 0.074                 0.074                 0.069                 0.069                 0.072                 0.061             0.093
16               0.091              0.220           1.474                 0.095                  0.104                 0.109                 0.087                 0.095                 0.096                 0.094                 0.098                 0.092                 0.083             0.162
20               0.711              0.798           2.790                 0.150                  0.145                 0.162                 0.137                 0.170                 0.159                 0.141                 0.156                 0.179                 0.116             0.967
24              14.115             13.105          14.067                 0.264                  0.301                 0.258                 0.248                 0.281                 0.297                 0.250                 0.286                 0.301                 0.256            18.592
28              16.699             15.439          17.053                 0.291                  0.298                 0.275                 0.267                 0.289                 0.303                 0.270                 0.294                 0.330                 0.285            21.826
32              15.013             13.914          15.451                 0.272                  0.263                 0.244                 0.246                 0.263                 0.275                 0.247                 0.270                 0.292                 0.262            19.587
36              13.353             12.373          13.918                 0.259                  0.242                 0.253                 0.242                 0.254                 0.253                 0.226                 0.241                 0.267                 0.235            17.382
40              15.213             14.239          13.101                 0.329                  0.401                 0.349                 0.357                 0.345                 0.448                 0.357                 0.376                 0.446                 0.397            20.205
44              87.861             85.234          83.994                 0.690                  0.797                 0.775                 0.788                 0.767                 0.782                 0.743                 0.813                 1.123                 0.747           108.200
48             171.272            169.156         164.325                 1.182                  1.350                 1.375                 1.617                 1.528                 1.410                 1.170                 1.291                 1.929                 1.313           203.639
52             288.404            279.324         282.412                 2.061                  1.995                 2.140                 2.872                 2.354                 2.385                 1.952                 2.098                 3.497                 2.009           342.620
56             436.751            420.742         420.719                 3.124                  3.259                 3.301                 4.737                 3.759                 3.774                 3.180                 3.458                 5.666                 3.121           513.865
60             596.710            568.921         540.717                 4.608                  5.068                 4.804                 7.017                 5.504                 6.127                 5.032                 5.246                 8.468                 4.864           700.402
```

## Checks (mean / min / max over layers)

```
(no checks)
```

## Typical hidden-state norm per layer

```
 layer  typical_norm  last_prompt  generated  n_papers  n_positions
     0        26.155       23.509     26.445       200         6318
     1        41.107       32.509     41.464       200         6318
     2        49.774       35.883     50.387       200         6318
     3        57.403       42.346     58.201       200         6318
     4        66.544       48.334     67.288       200         6318
     5        78.222       53.757     79.041       200         6318
     6        88.213       60.523     89.696       200         6318
     7       108.196       73.223    109.310       200         6318
     8       119.653       82.287    120.971       200         6318
     9       134.986       88.384    135.812       200         6318
    10       142.142       96.336    143.025       200         6318
    11       144.223       98.703    145.164       200         6318
    12       147.854      102.737    148.881       200         6318
    13       153.636      105.625    154.646       200         6318
    14       158.631      108.419    159.392       200         6318
    15       163.498      112.655    164.492       200         6318
    16       168.095      116.250    168.970       200         6318
    17       171.938      116.037    172.920       200         6318
    18       175.247      122.714    176.253       200         6318
    19       177.870      125.322    178.857       200         6318
    20       178.660      128.841    179.748       200         6318
    21       183.892      139.211    184.879       200         6318
    22       185.924      146.214    186.875       200         6318
    23       187.105      151.589    188.287       200         6318
    24       189.575      164.113    190.669       200         6318
    25       196.542      168.717    197.290       200         6318
    26       205.115      177.873    206.099       200         6318
    27       214.571      170.916    215.591       200         6318
    28       218.614      171.607    219.924       200         6318
    29       226.025      177.841    227.382       200         6318
    30       216.981      179.083    218.075       200         6318
    31       211.261      189.458    212.098       200         6318
    32       209.469      182.324    210.317       200         6318
    33       221.853      184.862    222.691       200         6318
    34       222.081      186.775    222.970       200         6318
    35       218.305      182.997    219.199       200         6318
    36       214.151      188.660    214.992       200         6318
    37       207.120      183.458    207.903       200         6318
    38       201.815      180.279    202.617       200         6318
    39       201.166      192.563    201.725       200         6318
    40       205.803      194.604    206.395       200         6318
    41       207.406      195.317    208.065       200         6318
    42       207.248      197.135    207.862       200         6318
    43       207.494      205.382    208.015       200         6318
    44       212.466      217.226    211.729       200         6318
    45       226.705      263.411    225.843       200         6318
    46       239.315      277.096    238.237       200         6318
    47       260.359      305.608    258.881       200         6318
    48       279.817      350.017    278.211       200         6318
    49       309.523      351.564    307.887       200         6318
    50       354.197      403.763    352.709       200         6318
    51       423.612      412.679    425.003       200         6318
    52       509.320      482.951    511.365       200         6318
    53       607.965      544.082    611.486       200         6318
    54       733.673      643.553    737.714       200         6318
    55       844.040      776.826    847.935       200         6318
    56       945.854      921.599    947.004       200         6318
    57      1031.000     1026.720   1031.210       200         6318
    58      1107.770     1141.510   1106.130       200         6318
    59      1200.840     1251.780   1199.300       200         6318
    60      1313.640     1419.020   1310.560       200         6318
    61      1489.370     1659.240   1481.400       200         6318
    62      1879.240     2223.410   1866.930       200         6318
    63      1676.600     2368.640   1656.100       200         6318
```
