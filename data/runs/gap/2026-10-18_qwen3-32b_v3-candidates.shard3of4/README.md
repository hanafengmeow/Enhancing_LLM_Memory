# Run `2026-10-18_qwen3-32b_v3-candidates.shard3of4` -- gap (plan v3 step 1.5): unsteered log p of the candidate lists

Written by the code (`elm.stages.gap.report`). Settings are in `run.json`; the margins of plan v3 section 5 are computed from this file by the label stage.

## Result in 3 sentences

1. Under the open-question prompt the true first author has mean log p -16.38, the first authors of the false teams -23.83 (over all positions: -13.19 vs -19.58).
2. The true list is the likeliest of its 20.0 lists for 38.7% of the 2277 papers.
3. The model's own first name has mean log p -12.96; 0 candidates were tokenised apart from the prompt (fallback_join).

Rows: {'papers': 2277, 'rows': 55459} (expected {'papers': 2277, 'rows': 55459}) -> status: complete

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
0-2         199   20.000         -19.633          -23.319        -16.925         -20.368       15.075        -13.029           0
3-4         200   20.000         -18.661          -22.960        -15.869         -19.522       17.000        -12.820           0
5-8         200   19.890         -18.518          -23.215        -15.288         -19.652       23.500        -13.237           0
9-16        200   20.000         -17.794          -23.934        -14.878         -19.771       23.500        -13.025           0
17-32       200   19.990         -17.287          -23.270        -14.424         -19.287       27.500        -12.814           0
33-64       200   20.000         -17.308          -23.706        -13.834         -19.243       31.500        -12.907           0
65-128      200   20.000         -15.772          -23.593        -12.842         -19.080       34.500        -12.619           0
129-256     200   19.945         -15.523          -23.337        -12.212         -18.972       43.000        -13.035           0
257-512     200   19.990         -14.408          -23.868        -11.366         -19.459       54.000        -12.622           0
513-1024    200   19.990         -13.545          -24.271        -10.171         -19.767       65.000        -13.331           0
1025-2048   166   20.000         -13.814          -25.588         -9.719         -20.289       71.687        -13.421           0
2049-4096    81   19.975         -12.139          -25.491         -8.272         -19.904       80.247        -12.247           0
4097+        31   20.000         -11.611          -28.555         -6.468         -19.329       90.323        -13.670           0
all        2277   19.982         -16.384          -23.833        -13.188         -19.580       38.691        -12.963           0
```

