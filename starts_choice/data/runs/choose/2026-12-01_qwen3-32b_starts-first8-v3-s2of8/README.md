# 2026-12-01_qwen3-32b_starts-first8-v3-s2of8

starts_choice, the choose step (starts_choice/docs/designdoc.md): per paper one numbered question over all the paper's options (the lists run's), asked in up to n_orders rotations of a seeded order; per order the answer as written and the raw read-out of the positions a number is written at. Nothing is parsed, picked or scored against the true authors here.

- status: complete; papers: 1139; shard: {'k': 2, 'n': 8}; limit: None
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137)
- options: lists/2026-12-01_qwen3-32b_starts-first8-v3; prompt mc_choose_lists_v2.txt, 4 orders, 16 tokens a written answer; second position read after the leading digits; seed 42
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98), starts_choice/config/prompts/mc_choose_lists_v2.txt (06878ce5)
- written: {'papers': 1138, 'papers_not_asked': 1, 'questions': 4550, 'prompt_tokens': 2741924, 'second_position_passes': 0}
- experiment file: starts_choice/config/experiments/choose_starts_first8_v3.yaml; code commit: aa79db13cd8423524c8fb5b727f0a31548883814

## Columns

`questions.jsonl.gz`, one row per paper and order:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `order` | which of the paper's orders this is, from 0 |
| `shift` | the rotation of the paper's seeded base order: number i + 1 shows the base order's option (i + shift) mod n |
| `shown` | the options at the question's numbers 1..n: shown[x - 1] is the option number (lists run, options.jsonl) behind the number x |
| `n_options` | n, the options shown: every option of the paper |
| `generated_text` | the model's answer as written (greedy), special tokens left out; not parsed |
| `finish_reason` | stop (the model ended the answer) or length (cut at answer_max_new_tokens) |
| `n_tokens` | tokens of the written answer, up to the end-of-turn token (not counted) |
| `token_ids` | the token ids of the written answer |
| `prompt_tokens` | tokens of the question's prompt |
| `first` | the read-out of the answer's first position {digits: the log p of the tokens 0..9 in that order, end: the log p of the end-of-turn token, top: the 5 most likely tokens, each {token_id, text, logp}}; raw log probabilities over the whole vocabulary, nothing renormalised |
| `second` | per digit d of the run's second_digits (key 'd'; leading: each digit that begins a two-digit number of the question, 10 * d <= n, none for at most 9 options; all: every digit 1..9): the same read-out of the position after the prompt followed by d. What would follow a second digit (a third digit, the end) is never read |
