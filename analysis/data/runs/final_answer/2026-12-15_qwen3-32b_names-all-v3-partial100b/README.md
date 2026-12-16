# 2026-12-15_qwen3-32b_names-all-v3-partial100b

analysis final_answer (analysis/src/analysis/final_answer/README.md): for every reply of the names question that holds more than "none" or one clean line of names, the paragraph a reader (a Claude subagent) judged to be the model's final answer. Read by the score analysis. CPU only; the true authors are never read.

- status: complete; model: qwen3-32b; choose runs: starts_choice:names-all-v3 (105 shards; read: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102])
- replies of those runs: 34704; read by a reader: 32 in 1 batch(es) of up to 100
- labels: {'a paragraph': 24, 'none': 8, 'cut_before_final': 0}
- scope: a reply is read by a reader unless, after a leading 'Answer:' is removed, it is empty, is 'none', or is one clean line of names: one paragraph (no line break), not a preamble or a refusal to the core's panel (classify), without the word 'none' and without any of ( ) :
- paragraphs: a paragraph is a line of the reply that is not blank, numbered from 1 (a line break ends a paragraph)
- the readers' instructions: analysis/config/prompts/final_answer_readers.txt (sha256 a711478b)
- experiment file: analysis/config/experiments/final_answer_names_all_v3_partial100b.yaml; code commit: dd6dd9921d98b4ffaa411f9d661550368a805e9b

## `labels.jsonl`, one row per reply read

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `order` | which of the paper's orders of the names question the reply answers (the choose run's order), from 0 |
| `finish_reason` | the reply's finish reason: stop, or length (cut at the token limit: its last paragraph is unfinished) |
| `n_paragraphs` | the reply's paragraphs: its lines that are not blank (common/replies.py, PARAGRAPH_RULE) |
| `text_sha256` | the sha256 of the reply as written (UTF-8): the score analysis refuses a label whose reply has another text |
| `final` | the reader's label: the number (from 1) of the paragraph that is the model's final answer, or "none" when its final answer is that it is sure of no name |
| `cut_before_final` | true when the reply was cut at the token limit before it gave the final answer it was leading up to; final is then the paragraph holding the names it had given |

## `readers.jsonl`, the readers' lines

| Column | Meaning |
|---|---|
| `item` | the item's number in the export (labels.jsonl row number, from 0) |
| `final` | as the reader wrote it |
| `cut_before_final` | as the reader wrote it |
