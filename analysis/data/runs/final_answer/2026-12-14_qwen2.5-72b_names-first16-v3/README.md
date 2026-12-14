# 2026-12-14_qwen2.5-72b_names-first16-v3

analysis final_answer (analysis/src/analysis/final_answer/README.md): for every reply of the names question that holds more than "none" or one clean line of names, the paragraph a reader (a Claude subagent) judged to be the model's final answer. Read by the score analysis. CPU only; the true authors are never read.

- status: complete; model: qwen2.5-72b; choose runs: starts_choice:names-first16-v3 (65 shards; read: all)
- replies of those runs: 36428; read by a reader: 2481 in 25 batch(es) of up to 100
- labels: {'none': 902, 'a paragraph': 1579, 'cut_before_final': 297}
- scope: a reply is read by a reader unless, after a leading 'Answer:' is removed, it is empty, is 'none', or is one clean line of names: one paragraph (no line break), not a preamble or a refusal to the core's panel (classify), without the word 'none' and without any of ( ) :
- paragraphs: a paragraph is a line of the reply that is not blank, numbered from 1 (a line break ends a paragraph)
- the readers' instructions: analysis/config/prompts/final_answer_readers.txt (sha256 efa2b659)
- experiment file: analysis/config/experiments/final_answer_names_first16_v3_72b.yaml; code commit: e69724dbe31c583ad7dc59198a30ab09ed94f633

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
