# 2026-12-15_qwen3-32b_starts-first16

popqa (popqa/docs/designdoc.md): every question scored, the direct answer against the method's choice and against the order-free forward-score selectors (fwd_sum, fwd_mean). Nothing is judged or scored here.

- status: complete; distinct question texts: None (limit None, shard None); rows expected None, written {'evaluate': 19865}
- max_new_tokens None; batch_size None
- model: qwen3-32b (revision None); prompt None sha256 None
- experiment file: popqa/config/experiments/evaluate_starts_first16.yaml; code commit: d5be59f50ee30a751fe49338ecd8f331af609fa0

## Columns

`summary.csv` (.gz once complete), one row per group, side and metric:

| Column | Meaning |
|---|---|
| group | the questions: one source (popqa, popqa-disamb, entityqa, witqa), PopQA's 1,399 originals with s_pop < 100, or LongTailQA's set (its 939 unrewritten originals and 460 rewritten questions) |
| side | what is compared with the direct answer: method (the written choice) or the order-free selector, fwd_sum or fwd_mean (the option with the best forward score of its candidates, whole or per token; selector.py) |
| metric | main_text or main_answer (evaluate/scoring.py, tables.py: Mallen's rule in the text or the answer channel; the selectors have the answer channel only) |
| n | questions scored on both sides (the answer channel leaves out direct answers the judge left unsure) |
| greedy | the mean score of the direct answer |
| side_mean | the mean score of the side (the method: each question's mean over its orders) |
| diff | the side minus greedy, the mean over the questions |
| ci_low | the lower end of the bootstrap interval of diff (blocks of questions sharing a subject or a text) |
| ci_high | the upper end |

`counts.csv`, one row per group:

| Column | Meaning |
|---|---|
| group | as summary.csv |
| questions | the questions of the group |
| greedy_refusal | share of direct answers that are refusals (judge rules or 'none') |
| greedy_unsure | share of direct answers the judge left unsure (no answer channel for them) |
| greedy_differs_from_candidate0 | share of texts whose direct answer differs from the answer run's candidate 0 |
| method_exact | share of the method's answers (over its orders) read as exact (method.py) |
| method_contained | share of the method's answers (over its orders) read as contained (method.py) |
| method_abstain | share of the method's answers (over its orders) read as abstain (method.py) |
| method_several | share of the method's answers (over its orders) read as several (method.py) |
| method_other | share of the method's answers (over its orders) read as other (method.py) |
| method_single | share of the method's answers (over its orders) read as single (method.py) |
| method_no_options | share of the method's answers (over its orders) read as no_options (method.py) |

`positions.csv`, one row per (options shown, place):

| Column | Meaning |
|---|---|
| n_shown | options shown in the order |
| position | the chosen option's place (0 = first) |
| choices | choices naming an option at that place, each text counted once |
| share | of that n_shown's choices (with no position effect, 1 / n_shown) |

`questions.jsonl.gz`, one row per question (besides its fields from the reader):

| Column | Meaning |
|---|---|
| method_how / method_written / method_order / method_option / method_position / method_n_shown | per answer of the method (one per order, or one for a text with fewer than 2 options): how the written text was read, the text, the order, the option it names, that option's place in the order shown, the options shown |
| greedy_answer / greedy_answers | the judge's first answer of the direct reply / all its answers in order (main counts any of them) |
| greedy_refusal, greedy_is_candidate0 | the direct answer is a refusal; it equals the answer run's candidate 0 |
| greedy_* / method_* scores | main_text, main_answer (tables.py) |
| fwd_sum_* / fwd_mean_* | the order-free selector by the candidates' whole / per-token forward score (selector.py): the option it picks (option, text; null when the text has no option) and its main_answer |
