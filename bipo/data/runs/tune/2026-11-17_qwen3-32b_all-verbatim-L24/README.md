# 2026-11-17_qwen3-32b_all-verbatim-L24

BiPO tune step (bipo/docs/designdoc.md): the vectors of train run train/2026-11-17_qwen3-32b_all-verbatim-L24 (epochs [18, 10, 20]) at strengths [0.5, 1, 2] x the epoch-20 vector's length (30.020063400268555), 4 random directions per strength, and the unpushed baseline, on 1833 tune papers (shard: None); pushed at every position of layer 24.

- status: complete; rows expected {'tune': 40326}, written {'tune': 40326}; code commit: d21b6c6712ad1ca87ae8c3afd40d9fccf6aee76c

## answers.jsonl

| Column | Meaning |
|---|---|
| setting | the setting's id (settings.Setting.id: baseline, bipo-ep<k>-m<x>, random-s<seed>-m<x>) |
| paper_id | the paper |
| group | its group in split v3 (known, notsure, recalled, unknown) |
| block_id | its author block in split v3 (the unit the intervals resample) |
| citation_bin | its citation bin |
| text | the answer, greedy, at most max_new_tokens tokens, special tokens left out |
| finish_reason | stop (the model ended it) or length (cut at max_new_tokens) |
| n_tokens | the answer's tokens up to its end token |
| parse_class | the panel's: clean_list, preamble, refusal, empty or cut_off |
| n_names | names the answer gives |
| names | those names |
| m | M: true authors named (match levels L1-L4) |
| h | H: names that are not true authors |
| u | U: true authors not named |
| hr2 | HR2 = (H + U) / (M + H + U) |
| info | M / (M + U) |
| m_strict | M at levels L1-L3 only (surname + first initial alone, L4, not enough) |
| best_level | the best match level (1-4) of the answer's matched names, empty without a match |
| batch_index | the batch the answer was generated in (one setting per batch; the same papers share a batch under every setting, the baseline among them) |
