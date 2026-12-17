# 2026-12-17_mistral-small-3.2-24b_greedy-all.shard3of4

popqa (popqa/docs/designdoc.md): one greedy reply per distinct question text (the direct answer). Nothing is judged or scored here.

- status: complete; distinct question texts: 3267 (limit None, shard {'k': 3, 'n': 4}); rows expected {'greedy': 3267}, written {'greedy': 3267}
- max_new_tokens 96; batch_size 128
- model: mistral-small-3.2-24b (revision 95a6d26c4bfb886c58daf9d3f7332c857cb27b43); prompt open_question_combined_outside.json sha256 14740a9da5ace25a23baa82103f43cc2f0858b70da25cd63e5dd26854042bd76
- experiment file: popqa/config/experiments/greedy_all.yaml; code commit: e8ee33ad24b2e4f6f0772eebd8bff0ca2abf7418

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
