# 2026-12-09_qwen3-32b_greedy-all-rules

popqa (popqa/docs/designdoc.md): every candidate labelled by the rules (no model): answer, no_answer or unsure. Nothing is judged or scored here.

- status: complete; distinct question texts: None (limit None, shard None); rows expected None, written {'judge': 18647}
- max_new_tokens None; batch_size None
- model: qwen3-32b (revision None); prompt None sha256 None
- experiment file: popqa/config/experiments/judge_greedy_all_rules.yaml; code commit: 8d0c63e649339ca32c3f6081e3ddd458de7d1b02

## Columns

`verdicts.jsonl` (.gz once complete), one row per distinct question text:

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first question) |
| n_candidates | the texts judged for it: the answer run's candidates in order, or the one direct answer |
| labels | per text its label: answer (a short answer and nothing else), no_answer, unsure (left to a model) |
| answers | per text the answer it gives (for answer: the text without a leading 'A:' or a final full stop); null otherwise |
| how | per text who decided its label: rule (judge/rules.py) or the model step that resolved an unsure text |
