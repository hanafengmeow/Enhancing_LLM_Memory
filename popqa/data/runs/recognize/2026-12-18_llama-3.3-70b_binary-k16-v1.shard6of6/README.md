# 2026-12-18_llama-3.3-70b_binary-k16-v1.shard6of6

popqa (popqa/docs/designdoc.md): scheme A recognition (binary) of every option of each PopQA text's pool merge/2026-12-17_llama-3.3-70b_starts-first16 (K 16). Nothing is judged or scored here.

- status: complete; distinct question texts: 2178 (limit None, shard {'k': 6, 'n': 6}); rows expected {'recognize': 28685}, written {'recognize': 28685}
- max_new_tokens None; batch_size 64
- model: llama-3.3-70b (revision 6f6073b423013f6a7d4d9f39144961bfbfbc386b); prompt recognize_binary_v1.txt sha256 1e4f1a02a7b4b9486367a9c438e938fea0cb53b68d238c619c465f65bedabb52
- experiment file: popqa/config/experiments/recognize_binary_v1.yaml; code commit: 072fe98e7e39b178de5e2b7181403369ed699262

## Columns

`binary.jsonl` (.gz once complete), one row per option:

| Column | Meaning |
|---|---|
| question_id | the text id |
| candidate_id | the merge option number (also its place in the pool) |
| text | the option as shown |
| prompt_sha256 | sha256 of the rendered prompt's token ids (compact JSON) |
| label_ids | the token ids of each label, {yes, no} |
| token_logps | log p of each label token, {yes, no} |
| l_yes | log p of the whole Yes label |
| l_no | log p of the whole No label |
| score | l_yes - l_no |
| label_mass | exp(l_yes) + exp(l_no): a diagnostic only |
| top_tokens | [[id, text, prob], ...] at the first answer position |
| batch_index | which batch of the run wrote the row (append_batches: a resumed run answers cut batches again) |

`pools.jsonl.gz`, one row per distinct question text:

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first PopQA question) |
| qids | every PopQA qid with this question text (select restores the text's pick to each) |
| question | the question text |
| options | the pool: the merge run's options of the text, each {option, text, normal}; [] for an empty pool |
