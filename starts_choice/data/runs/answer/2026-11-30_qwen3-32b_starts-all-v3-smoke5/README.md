# 2026-11-30_qwen3-32b_starts-all-v3-smoke5

starts_choice, the answer step (starts_choice/docs/designdoc.md): per paper the pool's candidate answers (starts: the most likely distinct first answer tokens, each forced and continued greedily; ordinary: the stored samples) with their forward scores, the distinct author lists of each menu (the pool's first k candidates), and one numbered question per menu and order, its answer as written with the raw read-out. Nothing is parsed, picked or scored against the true authors here.

- status: complete; papers: 5; shard: None; limit: 5
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137)
- pool: starts, 32 candidates a paper, 96 tokens an answer; menus [8, 32]; prompt mc_choose_lists_v2.txt, 4 orders, 16 tokens a written answer; seed 42
- people: one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- lists: one list = the same multiset of people, name order ignored; shown as its answer that stopped by itself written most often (a tie: the earliest), or, when all were cut, the earliest answer's names joined by '; '
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98), starts_choice/config/prompts/mc_choose_lists_v2.txt (06878ce5)
- written: {'papers': 5, 'candidates': 160, 'lists': 197, 'questions': 40, 'menus_asked': 10, 'pool_tokens': 23922, 'forward_scorings': 160, 'question_prompt_tokens': 53052}
- experiment file: starts_choice/config/experiments/answer_starts_all_v3.yaml; code commit: e492bebc4280866832be977ed98f231c389ef371

## Columns

`candidates.jsonl.gz`, one row per paper and candidate:

| Column | Meaning |
|---|---|
| paper_id | the paper |
| pool | the pool: starts (the method) or ordinary (the comparator) |
| candidate | the candidate's place in its pool, from 0 (starts: the start's place by probability; candidate 0 is the model's greedy answer when its start has rank 1, that is unless the most likely token is white space or a stop token; ordinary: the sample index) |
| text | the candidate answer (starts: the forced first token and its greedy continuation; ordinary: the stored sample as generated) |
| finish_reason | stop (the model ended the answer) or length (cut at max_new_tokens) |
| prompt_tokens | tokens of the prompt this candidate was generated from (starts: the question and the forced token) |
| new_tokens | tokens generated for it, the end-of-turn token counted when the answer stopped by itself (starts: the forced token counted) |
| start | starts only: the forced first token {token_id, text, logp, rank} (logp: its log probability after the question; rank: its place in the whole vocabulary, 1 = the most likely); null for ordinary |
| sample_index | ordinary only: the stored sample's index in gen-select's sample run; null for starts |
| token_ids | starts only: the token ids the text is decoded from, the forced token first, then the generated ones up to the end-of-turn token (not included); null for ordinary (the stored samples hold no ids) |
| overhead_tokens | tokens of the pool's shared pass per paper (starts: the question, read once for the first-token probabilities; ordinary: 0) |
| forward_sum | log p(the text + the end-of-turn token | the open question), summed over tokens |
| forward_mean | the same per token |
| score_tokens | tokens of that scoring pass: the question, the text and the end-of-turn token |
| token_logps | the log p of every scored token in order: the text's tokens, then the end-of-turn token (forward_sum is their sum) |

`lists.jsonl.gz`, one row per paper, menu and distinct list:

| Column | Meaning |
|---|---|
| paper_id | the paper |
| pool | the pool |
| k | the menu: the pool's first k candidates (one of the experiment's menus) |
| list_id | the list's place among the menu's distinct lists, in the order first written, from 0 |
| people | the list's people, sorted: the people of the menu's candidates numbered in the order first written (shared_core.authorship.people); the same number twice = one person named twice |
| members | the candidates that wrote this list (their places in the pool): the same people, name order and spelling ignored |
| shown | the candidate the list is shown as: its most often written answer that stopped by itself (a tie: the earliest); when all were cut, the earliest |
| shown_text | that candidate's text, or, when all were cut, the earliest candidate's names joined by '; ' |
| option | the text a question shows for this list: the names of the shown answer on one line, joined by ', ' |

`questions.jsonl.gz`, one row per question asked (paper, menu, order):

| Column | Meaning |
|---|---|
| paper_id | the paper |
| pool | the pool |
| k | the menu the question is about |
| order | which of the menu's orders this is, from 0 |
| shift | the rotation of the menu's seeded base order: number i + 1 shows the base order's option (i + shift) mod n |
| shown | the list ids at the numbers 1..n: shown[x - 1] is the list_id behind number x |
| n_options | n, the lists shown |
| generated_text | the model's answer as written (greedy), special tokens left out; not parsed |
| finish_reason | stop (the model ended the answer) or length (cut at answer_max_new_tokens) |
| n_tokens | tokens of the written answer, up to the end-of-turn token (not counted) |
| token_ids | the token ids of the written answer |
| prompt_tokens | tokens of the question's prompt |
| first | the read-out of the answer's first position {digits: the log p of the tokens 0..9 in that order; end: the log p of the end-of-turn token; top: the 5 most likely tokens, {token_id, text, logp}} |
| second | per digit d that begins a two-digit number of the menu (key 'd', 10 * d <= n): the same read-out of the position after the prompt followed by d; empty for a menu of at most 9 lists |
