# 2026-12-09_qwen3-32b_t10-n100-smoke200

popqa (popqa/docs/designdoc.md): n_samples sampled answers per distinct question text at one temperature. Nothing is judged or scored here.

- status: complete; distinct question texts: 200 (limit 200, shard None); rows expected {'sample': 20000}, written {'sample': 20000}
- max_new_tokens 96; batch_size 128
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137); prompt open_question.json sha256 90f86c53d8205752b39f5e14e790332500e4b3d11806797204b330804ede9cc0
- experiment file: popqa/config/experiments/sample_t10_n100.yaml; code commit: 2f4de536f4c59f86c48000de0f935829d56f4375

## Columns

`samples.jsonl` (.gz once complete), one row per (distinct text, sample index):

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first question, popqa.common.questions.texts); its samples belong to every question with this text |
| sample_index | which of the text's n_samples answers (0 .. n_samples-1) |
| batch_index | which batch drew it (0, 1, ...; batch_size rows each, rows in text order, then sample order) |
| batch_seed | the seed set before that batch's generate (sampling.batch_seed of the batch's first row: base seed, text id, sample index; run.json settings.seed_rule) |
| text | the answer exactly as the model wrote it, special tokens left out, cut at the first end token |
| finish_reason | stop (the model ended the answer) or length (cut at max_new_tokens) |
| n_tokens | the answer's tokens, up to its end token |
| token_ids | the answer's tokens (n_tokens of them), the end token left out |
| token_logp | the natural-log probability of each token in token_ids under the model's own next-token distribution (before the temperature), one number per token, in the shortest form that reads back as the same float32 |
| end_logp | the same for the end token the answer stopped at; null when it was cut at max_new_tokens |
