# 2026-12-09_qwen3-32b_greedy-all-smoke200

popqa (popqa/docs/designdoc.md): one greedy reply per distinct question text (the direct answer). Nothing is judged or scored here.

- status: complete; distinct question texts: 200 (limit 200, shard None); rows expected {'greedy': 200}, written {'greedy': 200}
- max_new_tokens 96; batch_size 128
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137); prompt open_question.json sha256 90f86c53d8205752b39f5e14e790332500e4b3d11806797204b330804ede9cc0
- experiment file: popqa/config/experiments/greedy_all.yaml; code commit: a784be5d2138a91aacfe6b5bcf7fca38b6e46235

## Columns

`greedy.jsonl` (.gz once complete), one row per distinct question text:

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first question, popqa.common.questions.texts); its reply belongs to every question with this text |
| batch_index | which batch answered it (0, 1, ...; batch_size texts each, in the run's text order) |
| text | the reply exactly as the model wrote it, special tokens left out, cut at the first end token |
| token_ids | the reply's token ids, up to its end token |
| finish_reason | stop (the model ended the reply) or length (cut at max_new_tokens) |
| stop_token_id | the end token the model wrote (null when cut) |
| n_tokens | the reply's tokens, up to its end token |
| forward_sum | log p of the reply's tokens plus the end-of-turn token after the open question (one forward pass) |
| forward_mean | forward_sum / (n_tokens + 1) |
| score_tokens | the tokens the forward pass read: the prompt, the reply and the end token |
| token_logps | the log p of every scored token in order, the end-of-turn token last |
