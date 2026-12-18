# 2026-12-18_qwen2.5-72b_binary-k16-v1.shard5of6

popqa (popqa/docs/designdoc.md): scheme A recognition (binary) of every option of each PopQA text's pool merge/2026-12-17_qwen2.5-72b_starts-first16 (K 16). Nothing is judged or scored here.

- status: complete; distinct question texts: 2178 (limit None, shard {'k': 5, 'n': 6}); rows expected {'recognize': 28809}, written {'recognize': 28809}
- max_new_tokens None; batch_size 64
- model: qwen2.5-72b (revision 495f39366efef23836d0cfae4fbe635880d2be31); prompt recognize_binary_v1.txt sha256 1e4f1a02a7b4b9486367a9c438e938fea0cb53b68d238c619c465f65bedabb52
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
