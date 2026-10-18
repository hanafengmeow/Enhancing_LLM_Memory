# Run `2026-10-18_qwen3-32b_v3-candidates.shard2of4` -- gap (plan v3 step 1.5): unsteered log p of the candidate lists

Written by the code (`elm.stages.gap.report`). Settings are in `run.json`; the margins of plan v3 section 5 are computed from this file by the label stage.

## Result in 3 sentences

1. Under the open-question prompt the true first author has mean log p -16.43, the first authors of the false teams -23.83 (over all positions: -13.22 vs -19.42).
2. The true list is the likeliest of its 20.0 lists for 36.6% of the 2277 papers.
3. The model's own first name has mean log p -12.87; 0 candidates were tokenised apart from the prompt (fallback_join).

Rows: {'papers': 2277, 'rows': 55869} (expected {'papers': 2277, 'rows': 55869}) -> status: complete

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
0-2         199   19.990         -19.624          -24.083        -17.515         -20.745       17.588        -13.219           0
3-4         200   19.925         -19.238          -23.351        -16.697         -19.976       17.500        -12.993           0
5-8         200   19.985         -18.535          -23.759        -15.724         -19.805       18.000        -12.684           0
9-16        200   20.000         -18.341          -23.305        -15.020         -19.345       18.000        -13.295           0
17-32       200   20.000         -18.458          -23.126        -14.571         -18.815       26.000        -12.578           0
33-64       200   20.000         -15.935          -23.539        -12.858         -19.084       31.500        -12.193           0
65-128      200   19.870         -16.284          -23.390        -12.826         -18.728       34.000        -12.623           0
129-256     200   19.945         -15.234          -23.168        -12.357         -19.054       43.500        -11.986           0
257-512     200   19.915         -13.860          -23.560        -10.814         -18.791       50.500        -12.561           0
513-1024    200   20.000         -13.275          -24.144        -10.205         -19.209       59.500        -13.397           0
1025-2048   166   20.000         -13.895          -25.594         -9.352         -20.066       65.060        -13.588           0
2049-4096    82   19.988         -12.272          -26.289         -7.660         -19.702       82.927        -13.510           0
4097+        30   20.000         -12.013          -26.713         -7.574         -19.417       86.667        -14.984           0
all        2277   19.967         -16.430          -23.833        -13.223         -19.420       36.627        -12.869           0
```

