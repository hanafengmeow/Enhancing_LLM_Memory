# 2026-12-17_llama-3.3-70b_starts-all-subagent2

popqa (popqa/docs/designdoc.md): the labels of the judge run reviewed (judge/2026-12-17_llama-3.3-70b_starts-all-subagent), with the candidates of the review scope wide read by Claude subagents (review.py: flagged, what the rules could not settle; wide, the rule answers a list, a label, a leading phrase or a refusal word marks); review_answers.jsonl.gz holds the subagents' answer lines as written. Nothing is judged or scored here.

- status: complete; distinct question texts: None (limit None, shard None); rows expected None, written {'judge': 13068}
- max_new_tokens None; batch_size None
- model: llama-3.3-70b (revision None); prompt None sha256 None
- experiment file: popqa/config/experiments/judge_answer_all_subagent2.yaml; code commit: b35b49b4a03fb23c522b1e3dd6de310ed0f7b089

## Columns

`verdicts.jsonl` (.gz once complete), one row per distinct question text:

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first question) |
| n_candidates | the texts judged for it: the answer run's candidates in order, or the one direct answer |
| labels | per text its label: answer (a short answer and nothing else), no_answer, unsure (left to a model) |
| answers | per text the answers it gives, a list: for answer by the rules the text itself (without a leading 'A:' or a final full stop) or the answer after an echoed question's 'A:'; for answer by a subagent the answers it copied (several when the text gives several); empty for no_answer and unsure |
| how | per text who decided its label: rule (judge/rules.py) or subagent (judge/review.py: a Claude subagent read it) |
