# Run `2026-10-18_qwen3-32b_v3-candidates.shard1of4` -- gap (plan v3 step 1.5): unsteered log p of the candidate lists

Written by the code (`elm.stages.gap.report`). Settings are in `run.json`; the margins of plan v3 section 5 are computed from this file by the label stage.

## Result in 3 sentences

1. Under the open-question prompt the true first author has mean log p -16.50, the first authors of the false teams -23.86 (over all positions: -13.27 vs -19.52).
2. The true list is the likeliest of its 20.0 lists for 38.6% of the 2277 papers.
3. The model's own first name has mean log p -12.83; 0 candidates were tokenised apart from the prompt (fallback_join).

Rows: {'papers': 2277, 'rows': 55649} (expected {'papers': 2277, 'rows': 55649}) -> status: complete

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
0-2         199   20.000         -20.731          -24.126        -17.934         -20.996       17.085        -13.136           0
3-4         200   19.955         -18.798          -23.461        -16.055         -19.744       17.500        -13.106           0
5-8         200   19.990         -18.941          -23.127        -16.020         -19.633       18.000        -13.231           0
9-16        200   19.990         -17.298          -23.620        -14.912         -19.898       25.500        -12.802           0
17-32       200   19.980         -17.684          -23.157        -13.859         -18.561       26.500        -11.979           0
33-64       200   20.000         -17.381          -23.497        -13.767         -19.087       28.500        -12.836           0
65-128      200   19.900         -16.665          -23.748        -13.096         -19.107       35.500        -12.370           0
129-256     200   19.990         -14.725          -23.334        -12.345         -19.300       43.500        -12.693           0
257-512     200   19.870         -14.106          -23.708        -11.169         -19.113       52.000        -12.908           0
513-1024    200   19.925         -13.723          -24.292        -10.231         -19.643       63.500        -12.463           0
1025-2048   166   20.000         -13.435          -25.026         -9.107         -19.484       77.108        -13.404           0
2049-4096    82   19.988         -12.401          -25.948         -7.936         -19.590       84.146        -13.852           0
4097+        30   20.000         -11.385          -28.496         -6.514         -20.140       86.667        -12.364           0
all        2277   19.964         -16.503          -23.859        -13.271         -19.517       38.560        -12.834           0
```

