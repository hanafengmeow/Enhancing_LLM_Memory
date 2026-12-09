# evaluate

The one step that reads the gold answers (CPU; popqa/docs/designdoc.md, evaluate): every question scored, the direct
answer (greedy) against the method's choice, on the main score (Mallen et al.'s rule) and the strict one, in the text
channel (the reply as written) and the answer channel (the short answer); per source and PopQA's long tail, the mean
difference with a bootstrap interval over blocks of questions sharing a subject or a text.

| File | What |
|---|---|
| `scoring.py` | the two scores of one reply, the gold strings cleaned |
| `method.py` | which option a written choice names (exact, contained, abstain, several, other) |
| `selector.py` | the order-free selector: the option whose candidates hold the best forward score (whole or per token); an option takes its best candidate's score, a tie goes to the option listed first (more candidates) |
| `tables.py` | one question's scores, the blocks, the summary |
| `pipeline.py` | `run_evaluate`: the upstream runs joined per question, the tables written |
| `results.py` | the file names, the summary's columns, the run's README |

Run: `python popqa/scripts/evaluate/run.py --exp evaluate_starts_all.yaml`.

## Metrics

| Column | Meaning |
|---|---|
| greedy_* / method_* (questions.jsonl) | main_text, strict_text, main_answer, strict_answer of the direct answer and of the method (tables.py) |
| greedy_text, greedy_resolved (questions.jsonl) | the direct reply as written; False while the judge left it unsure (its answer-channel scores are then null) |
| greedy_refusal, greedy_is_candidate0 (questions.jsonl) | the direct reply is a refusal; it equals the answer run's candidate 0 (the greedy start; null when the text has no candidate 0) |
| method_written, method_n_shown (questions.jsonl) | per answer of the method: the text it wrote (the option's own text when the question has one option and was not asked; null when it has none), and how many options it was shown |
| greedy_answer, greedy_answers (questions.jsonl) | the judge's first answer of the direct reply, and all its answers in order; main_answer counts any of them (the user, 2026-12-09: one score as the prior work's), strict_answer the first (designdoc Open 7) |
| method_how, method_order, method_option, method_position (questions.jsonl) | per answer of the method: how its text was read, its order, the option it names and that option's place |
| fwd_sum_*, fwd_mean_* (questions.jsonl) | the order-free selector by the candidates' whole / per-token forward score: the option it picks (option, text; null with no option) and its main_answer, strict_answer (selector.py) |
| summary.csv | group, side (method, fwd_sum, fwd_mean), metric, n, greedy, side_mean, diff, ci_low, ci_high (results.py); the selectors in the answer channel only |
| counts.csv | per group: refusal, unsure and candidate-0 shares of the direct answer; the method's kinds of answer |
| positions.csv | the place of the chosen option in the order shown, per number of options shown, each text once |
