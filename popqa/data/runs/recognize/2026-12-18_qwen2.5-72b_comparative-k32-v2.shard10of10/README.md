# 2026-12-18_qwen2.5-72b_comparative-k32-v2.shard10of10

popqa (popqa/docs/designdoc.md): scheme B recognition (comparative) of every option of each PopQA text's pool merge/2026-12-17_qwen2.5-72b_starts-all2 (K 32). Nothing is judged or scored here.

- status: complete; distinct question texts: 1306 (limit None, shard {'k': 10, 'n': 10}); rows expected {'recognize': 34731}, written {'recognize': 34731}
- max_new_tokens None; batch_size 64
- model: qwen2.5-72b (revision 495f39366efef23836d0cfae4fbe635880d2be31); prompt recognize_comparative_v2.txt sha256 d710093d160ed1510e522f20663798c0e211a488d3f940d52f4fb31591d24a07
- experiment file: popqa/config/experiments/recognize_comparative_v2.yaml; code commit: 072fe98e7e39b178de5e2b7181403369ed699262

## Columns

`windows.jsonl` (.gz once complete), one row per window:

| Column | Meaning |
|---|---|
| question_id | the text id |
| window | the window, 0 .. n-1 (grouping.schedule) |
| members | the pool places shown (= merge option numbers), in display order |
| shown | their texts as shown |
| prompt_sha256 | sha256 of the rendered prompt's token ids (compact JSON) |
| budget | the reply's token budget: the longest shown text or the reserved reply, plus the margin |
| text | the reply as decoded (stop token left out) |
| token_ids | the reply's tokens |
| token_logps | log p of each reply token |
| finish_reason | stop or length (the budget was hit: truncated) |
| status | valid, partial, abstain, empty, truncated, mixed or invalid (comparative.parse_reply) |
| picked | window positions of the exact matches |
| unmatched | fields matching no shown text |
| repeats | repeated fields |
| batch_index | which batch of the run wrote the row (append_batches: a resumed run answers cut batches again) |

`pools.jsonl.gz`, one row per distinct question text:

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first PopQA question) |
| qids | every PopQA qid with this question text (select restores the text's pick to each) |
| question | the question text |
| options | the pool: the merge run's options of the text, each {option, text, normal}; [] for an empty pool |
