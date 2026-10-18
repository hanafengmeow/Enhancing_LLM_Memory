# Run `2026-10-18_qwen3-32b_v3-candidates` -- gap (plan v3 step 1.5): unsteered log p of the candidate lists

Written by the code (`elm.stages.gap.report`). Settings are in `run.json`; the margins of plan v3 section 5 are computed from this file by the label stage.

## Result in 3 sentences

1. Under the open-question prompt the true first author has mean log p -16.47, the first authors of the false teams -23.87 (over all positions: -13.23 vs -19.52).
2. The true list is the likeliest of its 20.0 lists for 38.1% of the 9108 papers.
3. The model's own first name has mean log p -12.87; 0 candidates were tokenised apart from the prompt (fallback_join).

Rows: {'papers': 9108, 'rows': 222604} (expected {'papers': 9108, 'rows': 222604}) -> status: complete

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
0-2         796   19.997         -19.989          -23.941        -17.456         -20.807       16.960        -13.398           0
3-4         799   19.970         -18.947          -23.386        -16.267         -19.929       18.648        -13.008           0
5-8         800   19.955         -18.585          -23.327        -15.626         -19.661       19.750        -12.894           0
9-16        800   19.995         -17.999          -23.617        -15.017         -19.615       22.750        -12.952           0
17-32       800   19.979         -17.591          -23.115        -14.219         -18.888       26.000        -12.545           0
33-64       800   19.978         -17.006          -23.553        -13.445         -19.065       32.125        -12.487           0
65-128      800   19.920         -16.360          -23.630        -12.938         -19.050       34.625        -12.469           0
129-256     800   19.929         -15.308          -23.382        -12.259         -19.128       43.625        -12.486           0
257-512     800   19.926         -14.212          -23.681        -11.112         -18.979       52.125        -12.830           0
513-1024    800   19.962         -13.655          -24.358        -10.283         -19.568       61.000        -13.019           0
1025-2048   665   20.000         -13.532          -25.437         -9.444         -20.036       71.579        -13.244           0
2049-4096   326   19.982         -12.177          -25.836         -7.951         -19.664       81.595        -13.393           0
4097+       122   19.984         -11.723          -27.655         -7.023         -19.997       88.525        -13.624           0
all        9108   19.965         -16.471          -23.867        -13.234         -19.524       38.098        -12.871           0
```

