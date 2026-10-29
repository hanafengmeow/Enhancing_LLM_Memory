# 2026-10-28_qwen3-32b_t10-nocut-first20

gen-select Step 2 (gen_select/docs/designdoc.md): each paper's sampled answers grouped into people and distinct author lists, the lists ranked by each rule. CPU only.

- status: complete; papers {'group': 9108}; sample run sample/2026-10-28_qwen3-32b_t10-nocut; first k = 20 answers per paper; rules ['count_then_names', 'name_frequency']
- experiment file: gen_select/config/experiments/group_t10_nocut_first20.yaml; code commit: 21b2ea629ed19afbc15aa3df2e5a27c2435d9cc2

## `groups.jsonl`, one line per paper

| Field | Meaning |
|---|---|
| paper_id | the paper |
| k | how many of the paper's answers were grouped (its first k sample indices) |
| no_name_samples | the sample indices of the answers that named nobody (a refusal, an empty answer): no list |
| lists | the distinct lists, one object each (LIST_FIELDS) |
| people | every person of the paper's answers, one object each (PERSON_FIELDS) |
| ranks | {rule: [list_id, ...]} the lists in the order of each ranking rule of the run (rankings/) |
| lists[].list_id | the list's number within the paper (0, 1, ... in the order first written) |
| lists[].people | its people (PERSON_FIELDS person numbers, sorted; a number twice = two names of one person in an answer) |
| lists[].samples | the sample indices of the answers that wrote it |
| lists[].n_answers | how many answers wrote it |
| lists[].first_sample | the first of them (the tie rule) |
| lists[].shown_text | the text of its answer that stopped by itself written most often (a tie: the earliest); when all were cut at the token limit, the earliest answer's names joined by '; ' |
| lists[].name_frequency | the mean, over its people, of the share of the k answers that name that person |
| lists[].mean_logp | the mean over its answers of their mean log p per token, end token included (rankings/probability.score); null without log p |
| people[].person | the person's number within the paper (0, 1, ... in the order first written; people.py, rule A) |
| people[].name | the person's first spelling, the one every later spelling was compared with |
| people[].spellings | {spelling as written: [sample indices]} |
