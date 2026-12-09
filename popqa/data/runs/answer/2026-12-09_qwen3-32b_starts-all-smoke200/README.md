# 2026-12-09_qwen3-32b_starts-all-smoke200

popqa (popqa/docs/designdoc.md): the forced-start candidates of every distinct question text. Nothing is judged or scored here.

- status: complete; distinct question texts: 200 (limit 200, shard None); rows expected {'answer': 200}, written {'answer': 200}
- max_new_tokens 96; batch_size 32
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137); prompt open_question.json sha256 90f86c53d8205752b39f5e14e790332500e4b3d11806797204b330804ede9cc0
- experiment file: popqa/config/experiments/answer_starts_all.yaml; code commit: a784be5d2138a91aacfe6b5bcf7fca38b6e46235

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
