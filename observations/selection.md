# Selection: choosing among candidates

Counting, token probability, multiple choice over own lists or names, ties. Format and rules: [README.md](README.md).

### 2026-11-01 choose-order-recount
- What was seen: among the 3,297 papers (T=0.7, first 30 answers) with a single most frequent list written at least twice, that list stands first in first-written (list id) order in 21.4%; the mean of 1/n over the same papers (the chance of standing first in a random order) is 6.5%; in the seeded order of Step 3b (seed 42) it stands first in 6.9%.
- Data: gen_select/data/runs/group/2026-10-28_qwen3-32b_t07-p08-k20-first30; Step 3b's shuffle (gen_select/src/gen_select/choose/numbered.py, commit c8086e8).
- Reproduce: per paper, the list with the largest n_answers (unique, at least 2); its position in list id order and in the seeded order.
- Checked: recomputed by gen-select (2026-10-31, while revising Step 3b).
- Not measured: the same for persons in the names question.
- Tags: order, frequency, T=0.7
- See also: selection.md 2026-11-01 choose-first-written-order (its "chance about 3%" differs from the 6.5% here)

### 2026-11-01 choose-first-written-order
- What was seen: when the model's own distinct lists are listed in first-written order, the most frequent list stands first in 860 of 4,062 papers (21%; chance about 3%); the most written person falls in the first tenth of its third of the options in 3,232 of 8,738 papers (37%; chance 10%).
- Data: the Step 2 group run of gen_select on sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4 (first 30 answers, T=0.7); papers whose most frequent list appears at least twice.
- Reproduce: code-review's check of gen_select Step 3b (range 7c1d277..9a269c9).
- Checked: recomputed by code-review (2026-11-01).
- Not measured: -
- Tags: order, frequency, T=0.7
- See also: selection.md 2026-11-01 list-count-ties

### 2026-11-01 name-score-auc-per-person
- What was seen: per person (surname + first initial within a paper; 770,042 persons, 4,967 true), AUC of true vs made-up, pooled / within paper: count of answers naming the person 0.762 / 0.705; mean per-token probability 0.739 / 0.694; count with probability as tie-break 0.800 / 0.749. Per name occurrence (1,345,331, 2.6% true) the per-token probability gives 0.82 pooled, 0.674 within one answer.
- Data: gen_select/data/runs/sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4; first 30 answers, all 9,108 papers; the model's own log p, untempered.
- Reproduce: gen-select's scratch scripts person_count_vs_prob.py and name_logp_sum.py (outside the repo).
- Checked: recomputed by gen-select (2026-11-01).
- Not measured: real-but-misattributed names as a separate class.
- Tags: counting, token probability, AUC
- See also: internals.md 2026-10-22 e6-pre-post-name; selection.md 2026-10-26 minyan-selector-aucs

### 2026-11-01 list-count-ties
- What was seen: when lists are ranked by how many answers write them, the 4th and 5th lists tie in count for 93.0% of papers (T=0.7, k=30) and 99.4% (T=1.0, k=30).
- Data: the sample runs t07-p08-k20-shards4 and t10-nocut in gen_select/data/runs/sample/.
- Reproduce: gen-select's scratch script topk_counts.py (outside the repo).
- Checked: recomputed by gen-select (2026-11-01).
- Not measured: -
- Tags: ties, top k
- See also: selection.md 2026-11-01 top-list-per-100

### 2026-11-01 top-list-per-100
- What was seen: true authors per 100 papers (all 9,108, one list per paper, L1-L4) at T=0.7, k=30: greedy 13.1, one random answer 13.0, count rule top list 15.2, name-frequency rule 15.0, probability rule 16.3, best of the count rule's top 4 lists 23.2, best single answer 44.9. At T=1.0, k=50: count rule 16.3, best single answer 54.7.
- Data: the sample runs t07-p08-k20-shards4 and t10-nocut in gen_select/data/runs/sample/.
- Reproduce: gen-select's scratch script quick_k2.py (outside the repo; the Google Doc Result tab).
- Checked: recomputed by gen-select (2026-11-01).
- Not measured: the chance level of the best single answer; known papers alone.
- Tags: selection, ceiling
- See also: generation.md 2026-11-01 coverage-greedy-miss

### 2026-10-26 minyan-selector-aucs
- What was seen: counting how many of 50 samples name a candidate ranks a true candidate above a false one of the same paper with AUC 0.74 (top candidate true for 43%); asking "Is X an author?" (P(True)) 0.61 (31%); choosing among the top 4 + "none of these" picks a true author 58.9% vs 55.9% for the most frequent, saying "none" 30% of the time when none is true. Names in >= 3 of 20 samples: +8.0 true authors per 100 known test papers over the default answer, invented names 529 -> 167.
- Data: Minyan's slides 16-18 in the deck "Capstone-Research result"; her test split (6,374 papers; 4,271 known) and labels.
- Reproduce: her runs, not in our repo.
- Checked: their claim (Minyan).
- Not measured: on split v3 with our labels.
- Tags: counting, P(True), equal compute
- See also: selection.md 2026-11-01 name-score-auc-per-person
