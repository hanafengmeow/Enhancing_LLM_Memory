# Run `2026-10-18_qwen3-32b_full2_knr` -- Step 2: steering vectors of method `c1`

Written by the code (`elm.stages.vectors.report`). Settings and upstream runs are in `run.json`; how the
method reads its states: `src/elm/stages/vectors/methods/`; the aggregations and the shuffled controls: `aggregation.py`;
the checks: `checks.py`. Every column is defined in `src/elm/stages/vectors/README.md` (Metrics).

## Result in 3 sentences

1. Vectors of method `c1` were built from 3446 of 3446 build papers (known+notsure+recalled papers of the build part, column `group`, bins all; 0 skipped without false lists, 2 with fewer than usual, 0 with a list from the build + tune pool, 0 tokenisation fallbacks): aggregations ['mean', 'median', 'pca', 'wmean'] plus 10 label-shuffled controls, every vector stored at unit length with its natural norm in manifest.csv.
2. The false lists drawn from the build part only (build_pool) are recorded in build_false_lists.jsonl; leakage share of the build texts over the 5662 tune + test papers 0.285. The false lists lie on average 0.34 citation bins from their paper's own bin (at most 12; lists per distance {'0': 8242, '1': 1527, '2': 260, '3': 103, '4': 82, '5': 36, '6': 22, '7': 17, '8': 14, '9': 15, '10': 8, '11': 6, '12': 2}). wmean used tau 8.0 (effective papers 1960.1, 0 without a margin).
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

Build papers: 3446 (known+notsure+recalled papers of the build part, column `group`, bins all), 3446 of them with false lists and so in the vectors; tune papers with states: 0. The pool the false lists are drawn from is the whole build part of the split (every group and bin), whatever the selection, so every false list keeps its bin match.

## Natural norm per layer

```
file   vectors_mean.pt  vectors_median.pt  vectors_pca.pt  vectors_shuffled1.pt  vectors_shuffled10.pt  vectors_shuffled2.pt  vectors_shuffled3.pt  vectors_shuffled4.pt  vectors_shuffled5.pt  vectors_shuffled6.pt  vectors_shuffled7.pt  vectors_shuffled8.pt  vectors_shuffled9.pt  vectors_wmean.pt
layer                                                                                                                                                                                                                                                                                                   
0                0.004              0.021           0.231                 0.014                  0.012                 0.011                 0.013                 0.014                 0.012                 0.016                 0.011                 0.013                 0.014             0.006
4                0.012              0.031           0.591                 0.030                  0.026                 0.022                 0.025                 0.024                 0.031                 0.032                 0.027                 0.022                 0.031             0.015
8                0.021              0.051           0.699                 0.048                  0.044                 0.037                 0.044                 0.043                 0.051                 0.048                 0.043                 0.041                 0.047             0.035
12               0.051              0.148           1.026                 0.063                  0.076                 0.068                 0.079                 0.070                 0.079                 0.065                 0.068                 0.065                 0.065             0.099
16               0.102              0.225           1.479                 0.076                  0.096                 0.083                 0.109                 0.093                 0.109                 0.087                 0.088                 0.083                 0.090             0.189
20               0.748              0.829           2.792                 0.102                  0.162                 0.134                 0.145                 0.146                 0.170                 0.172                 0.138                 0.122                 0.141             1.056
24              14.639             13.545          14.549                 0.223                  0.318                 0.344                 0.239                 0.298                 0.396                 0.294                 0.310                 0.277                 0.276            19.691
28              17.308             15.951          17.617                 0.238                  0.328                 0.363                 0.262                 0.340                 0.398                 0.289                 0.322                 0.295                 0.300            23.077
32              15.557             14.373          15.956                 0.221                  0.290                 0.328                 0.236                 0.320                 0.360                 0.264                 0.288                 0.273                 0.282            20.702
36              13.831             12.776          14.364                 0.220                  0.266                 0.288                 0.221                 0.299                 0.356                 0.265                 0.271                 0.253                 0.271            18.359
40              15.820             14.737          13.722                 0.328                  0.414                 0.389                 0.366                 0.468                 0.510                 0.369                 0.421                 0.346                 0.373            21.520
44              90.571             87.430          86.545                 0.896                  0.917                 0.790                 0.706                 0.936                 1.000                 0.832                 0.947                 0.641                 0.765           113.637
48             175.241            172.761         168.004                 1.588                  1.579                 1.329                 1.528                 1.624                 1.775                 1.732                 1.472                 1.217                 1.469           211.542
52             295.291            285.379         288.419                 2.760                  2.820                 2.208                 2.949                 2.618                 2.612                 3.122                 2.309                 2.039                 2.639           356.414
56             446.686            429.565         426.898                 4.534                  4.645                 3.444                 4.731                 4.396                 4.008                 5.056                 3.667                 3.158                 4.090           533.845
60             610.278            580.374         536.783                 6.840                  7.442                 5.182                 7.418                 6.815                 6.105                 7.505                 5.369                 4.723                 6.060           728.284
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
