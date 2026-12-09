# 2026-12-09_qwen3-32b_greedy-prompt-combined-outside-smoke200

popqa (popqa/docs/designdoc.md): one greedy reply per distinct question text (the direct answer). Nothing is judged or scored here.

- status: complete; distinct question texts: 200 (limit 200, shard None); rows expected {'greedy': 200}, written {'greedy': 200}
- max_new_tokens 96; batch_size 128
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137); prompt open_question_combined_outside.json sha256 14740a9da5ace25a23baa82103f43cc2f0858b70da25cd63e5dd26854042bd76
- experiment file: popqa/config/experiments/greedy_prompt_combined_outside.yaml; code commit: 42ca6f22eb5802ccfbd46624e702b2cf64ed22d0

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
