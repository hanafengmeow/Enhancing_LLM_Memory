# 2026-12-17_mistral-small-3.2-24b_starts-all.shard20of20

popqa (popqa/docs/designdoc.md): the forced-start candidates of every distinct question text. Nothing is judged or scored here.

- status: complete; distinct question texts: 653 (limit None, shard {'k': 20, 'n': 20}); rows expected {'answer': 653}, written {'answer': 653}
- max_new_tokens 96; batch_size 32
- model: mistral-small-3.2-24b (revision 95a6d26c4bfb886c58daf9d3f7332c857cb27b43); prompt open_question_combined_outside.json sha256 14740a9da5ace25a23baa82103f43cc2f0858b70da25cd63e5dd26854042bd76
- experiment file: popqa/config/experiments/answer_starts_all.yaml; code commit: e8ee33ad24b2e4f6f0772eebd8bff0ca2abf7418

## Columns

`candidates.jsonl` (.gz once complete), one row per distinct question text:

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first question, popqa.common.questions.texts); its candidates belong to every question with this text |
| batch_index | which batch answered it (0, 1, ...; batch_size texts each, in the run's text order) |
| prompt_tokens | the open question's tokens in the chat template |
| candidates | the n_candidates candidates, most likely start first (columns below); candidate 0's start is the model's most likely first token unless that is a stop, special or white-space token (start.rank 1) |
| candidates[].candidate | its place, 0 = the most likely start |
| candidates[].start | the forced first token: {token_id, text, logp (its log p after the question), rank (its place among all tokens of the vocabulary, 1 = most likely)} |
| candidates[].text | the candidate as the model wrote it: the forced token and its greedy continuation, special tokens left out |
| candidates[].token_ids | the forced token and the generated tokens, up to the end token |
| candidates[].finish_reason | stop (the model ended the answer) or length (cut at max_new_tokens tokens in all) |
| candidates[].stop_token_id | the end token the model wrote (null when cut) |
| candidates[].n_tokens | len(token_ids) |
| candidates[].forward_sum | log p of token_ids plus the end-of-turn token after the open question (one forward pass) |
| candidates[].forward_mean | forward_sum / (n_tokens + 1) |
| candidates[].score_tokens | the tokens the forward pass read: the prompt, the candidate and the end token |
| candidates[].token_logps | the log p of every scored token in order, the end-of-turn token last |
