# Run `2026-10-18_qwen3-32b_v3-candidates.shard4of4` -- gap (plan v3 step 1.5): unsteered log p of the candidate lists

Written by the code (`elm.stages.gap.report`). Settings are in `run.json`; the margins of plan v3 section 5 are computed from this file by the label stage.

## Result in 3 sentences

1. Under the open-question prompt the true first author has mean log p -16.57, the first authors of the false teams -23.94 (over all positions: -13.26 vs -19.58).
2. The true list is the likeliest of its 19.9 lists for 38.5% of the 2277 papers.
3. The model's own first name has mean log p -12.82; 0 candidates were tokenised apart from the prompt (fallback_join).

Rows: {'papers': 2277, 'rows': 55627} (expected {'papers': 2277, 'rows': 55627}) -> status: complete

## Files

| File | One line / row is |
|------|-------------------|
| `candidate_logp.jsonl` | one candidate of one paper |
| `bin_table.csv` | one citation bin (last row `all`) |

### Columns of `candidate_logp.jsonl`

| Key | Meaning |
|-----|---------|
| `paper_id` | The paper. |
| `kind` | `list`: a candidate author list (`candidate_index` 0 = the true list, 1-19 = the real teams of other papers, -1 = the first name the model wrote in the filter run); `author_first`: one true author alone as the first name (`candidate_index` = its position in the true list, 0 first). |
| `candidate_index` | See `kind`. |
| `text` | The candidate as written after the prompt: "initial. surname" names joined by "; ", at most 8 then "et al."; a single name carries the ";" that follows a first name when the true list has more than one name. |
| `n_names` | List positions of the candidate that got a span: at most 8 ("et al." is no name). |
| `truncated` | 1 if the list had more than 8 names, so it was written with "et al." and only its first 8 names got a span. |
| `token_ids`, `per_token_logp` | The candidate's tokens and log p of each given the prompt and the tokens before it. |
| `token_offsets` | `[start, end)` into `token_ids` for each name; the ";" after a name belongs to it, the space before a name to that name. |
| `per_name_logp` | `per_token_logp` summed over each name's span. |
| `fallback_join` | 1 if joining the candidate to the prompt changed the prompt's own tokens, so the candidate was tokenised apart. |

### Columns of `bin_table.csv`

Explained in the Metrics table of `src/elm/stages/gap/README.md`.

## Per-bin table

```
              n  n_lists  true_pos1_logp  false_pos1_logp  true_all_logp  false_all_logp  true_best_%  own_pos1_logp  n_fallback
bin                                                                                                                             
0-2         199   20.000         -19.966          -24.235        -17.449         -21.119       18.090        -14.201           0
3-4         199   20.000         -19.091          -23.774        -16.449         -20.475       22.613        -13.116           0
5-8         200   19.955         -18.346          -23.208        -15.472         -19.556       19.500        -12.422           0
9-16        200   19.990         -18.562          -23.610        -15.259         -19.446       24.000        -12.683           0
17-32       200   19.945         -16.934          -22.906        -14.023         -18.889       24.000        -12.808           0
33-64       200   19.910         -17.401          -23.468        -13.320         -18.845       37.000        -12.015           0
65-128      200   19.910         -16.717          -23.788        -12.988         -19.285       34.500        -12.267           0
129-256     200   19.835         -15.752          -23.688        -12.121         -19.187       44.500        -12.231           0
257-512     200   19.930         -14.474          -23.588        -11.099         -18.554       52.000        -13.227           0
513-1024    200   19.935         -14.079          -24.725        -10.523         -19.653       56.000        -12.890           0
1025-2048   167   20.000         -12.988          -25.540         -9.595         -20.304       72.455        -12.568           0
2049-4096    81   19.975         -11.894          -25.609         -7.939         -19.460       79.012        -13.955           0
4097+        31   19.935         -11.882          -26.852         -7.536         -21.086       90.323        -13.480           0
all        2277   19.946         -16.568          -23.945        -13.257         -19.579       38.516        -12.819           0
```

