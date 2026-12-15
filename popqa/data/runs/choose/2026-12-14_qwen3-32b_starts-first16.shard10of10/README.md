# 2026-12-14_qwen3-32b_starts-first16.shard10of10

popqa (popqa/docs/designdoc.md): the choice question over each text's options, in up to 8 orders. Nothing is judged or scored here.

- status: complete; distinct question texts: None (limit None, shard {'k': 10, 'n': 10}); rows expected {'choose': 14820}, written {'choose': 14820}
- max_new_tokens None; batch_size 64
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137); prompt choose_answer.txt sha256 c6cf27617246e2da65503723a99fa94000476b891b492e041d8f80c2bc8b45e3
- experiment file: popqa/config/experiments/choose_starts_first16.yaml; code commit: d216db6dcf50ffeeedb796f43cfb023599a00a13

## Columns

`choices.jsonl` (.gz once complete), one row per (distinct text, order):

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first question) |
| order | which order of its options (0 .. min(options, n_orders) - 1; the run's n_orders is in its settings) |
| shift | the rotation of the text's seeded base order this order is |
| shown | the option numbers (the merge run's) in the order shown |
| n_options | the options shown |
| batch_index | which batch asked it |
| max_new_tokens | this question's token limit: its longest option's tokens plus margin_tokens (a batch is generated to the largest limit of its questions, so an answer may run past its own) |
| text | what the model wrote, as written (an option, 'none', or anything else: read in evaluate) |
| token_ids | the written tokens, up to the end token |
| finish_reason | stop (the model ended) or length (cut at the batch's token limit) |
| stop_token_id | the end token written (null when cut) |
| n_tokens | len(token_ids) |
| forward_sum | log p of the written tokens plus the end-of-turn token after the question (one forward pass) |
| forward_mean | forward_sum / (n_tokens + 1) |
| score_tokens | the tokens the forward pass read |
| token_logps | the log p of every scored token, the end-of-turn token last |
