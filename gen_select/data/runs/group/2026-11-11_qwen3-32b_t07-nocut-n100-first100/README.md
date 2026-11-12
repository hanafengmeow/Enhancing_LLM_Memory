# 2026-11-11_qwen3-32b_t07-nocut-n100-first100

gen-select Step 2 (gen_select/docs/designdoc.md): each paper's sampled answers grouped into people and distinct author lists, the lists ranked by each rule. CPU only.

- status: complete; papers {'group': 9108}; sample run sample/2026-10-29_qwen3-32b_t07-nocut-n100; first k = 100 answers per paper; rules ['count_then_names', 'name_frequency', 'probability', 'total_probability']; people's rules ['answer_count', 'total_probability']
- experiment file: gen_select/config/experiments/group_t07_nocut_n100_first100.yaml; code commit: d467ea555604080115a1a87991d317bbf73706bc

## `groups.jsonl`, one line per paper

| Field | Meaning |
|---|---|
| paper_id | the paper |
| k | how many of the paper's answers were grouped (its first k sample indices) |
| no_name_samples | the sample indices of the answers that named nobody (a refusal, an empty answer): no list |
| lists | the distinct lists, one object each (LIST_FIELDS) |
| people | every person of the paper's answers, one object each (PERSON_FIELDS) |
| ranks | {rule: [list_id, ...]} the lists in the order of each ranking rule of the run (rankings/) |
| people_ranks | {rule: [person, ...]} the people in the order of each people's rule of the run (people_rankings/) |
| lists[].list_id | the list's number within the paper (0, 1, ... in the order first written) |
| lists[].people | its people (PERSON_FIELDS person numbers, sorted; a number twice = two names of one person in an answer) |
| lists[].samples | the sample indices of the answers that wrote it |
| lists[].n_answers | how many answers wrote it |
| lists[].first_sample | the first of them (the tie rule) |
| lists[].shown_text | the text of its answer that stopped by itself written most often (a tie: the earliest); when all were cut at the token limit, the earliest answer's names joined by '; ' |
| lists[].name_frequency | the mean, over its people, of the share of the k answers that name that person |
| lists[].mean_logp | the mean over its answers of their mean log p per token, end token included (rankings/probability.score); null without log p |
| lists[].total_logp | the log of the summed probability of its distinct answers, each the sum of its tokens' log p, end token included (rankings/total_probability.score); null without log p |
| people[].person | the person's number within the paper (0, 1, ... in the order first written; people.py, rule A) |
| people[].name | the person's first spelling, the one every later spelling was compared with |
| people[].spellings | {spelling as written: [sample indices]} |
| people[].n_answers | how many of the k answers name the person (an answer that names the person twice counts once) |
| people[].total_logp | the log of the summed probability of the distinct answers that name the person (rankings/total_probability.score); null without log p |
