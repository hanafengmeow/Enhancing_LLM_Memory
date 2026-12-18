# 2026-12-18_qwen2.5-72b_comparative-k16-v2-top1-v1

popqa (popqa/docs/designdoc.md): the top1 pick of each PopQA text from the recognize run recognize/2026-12-18_qwen2.5-72b_comparative-k16-v2 (6 shards) (pool merge/2026-12-17_qwen2.5-72b_starts-first16, K 16), restored to every qid. Nothing is judged or scored here.

- status: complete; distinct question texts: None (limit None, shard None); rows expected None, written {'select': 14267}
- max_new_tokens None; batch_size None
- model: qwen2.5-72b (revision None); prompt None sha256 None
- experiment file: popqa/config/experiments/select_v1.yaml; code commit: f2250e65daba72cde46bf1f09a4e6098d9a494c9

## Columns

`predictions.jsonl` (.gz once complete), one row per PopQA question:

| Column | Meaning |
|---|---|
| qid | the PopQA question |
| text_id | its distinct question text (every qid of a text gets the text's pick) |
| method | binary (scheme A) or comparative (scheme B), from the recognize run; frequency: the same-pool control |
| k | the pool's forced starts |
| n_options | the options of the text's pool |
| option | the picked merge option number (null: empty pool) |
| text | the picked option as shown (the method's answer; null: empty pool) |
| normal | its normal form |
| top_score | its score (A: L_yes - L_no; B: votes / m; frequency: generations that wrote it / K) |
| n_tied | options sharing the top score |
| tie_broken | the top was an exact tie, broken by sha256 of [seed, text_id, normal] |
| guessed | B only: the pool tied at zero votes, so the pick is the digest's guess, not a recognition |
| empty_pool | the pool has no option: an empty prediction, scored zero |
| zero_vote | for a guess, all_abstain, abstain_and_failed or all_failed (select/policy.py); else null |
