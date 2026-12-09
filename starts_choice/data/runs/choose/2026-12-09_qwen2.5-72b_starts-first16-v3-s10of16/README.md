# 2026-12-09_qwen2.5-72b_starts-first16-v3-s10of16

starts_choice, the choose step (starts_choice/docs/designdoc.md): per paper one numbered question over all the paper's options (the options run's: author lists of a lists run), asked in up to n_orders rotations of a seeded order; per order the answer as written, its tokens' log probabilities and the raw read-out of the positions a number is written at. Nothing is parsed, picked or scored against the true authors here.

- status: complete; papers: 569; shard: {'k': 10, 'n': 16}; limit: None
- model: qwen2.5-72b (revision 495f39366efef23836d0cfae4fbe635880d2be31)
- options: lists/2026-12-09_qwen2.5-72b_starts-first16-v3 (a lists run); prompt mc_choose_lists_v2.txt, 4 orders, at most 16 tokens a written answer; second position read after the leading digits; words read at the first position: []; seed 42
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98), starts_choice/config/prompts/mc_choose_lists_v2.txt (06878ce5)
- written: {'papers': 569, 'papers_not_asked': 0, 'questions': 2276, 'prompt_tokens': 2096008, 'second_position_passes': 2264, 'answers_cut': 0}
- experiment file: starts_choice/config/experiments/choose_starts_first16_v3_72b.yaml; code commit: 2272cad12d3f328bc426d8b88ce24cd796dca601

## Columns

`questions.jsonl.gz`, one row per paper and order:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `order` | which of the paper's orders this is, from 0 |
| `shift` | the rotation of the paper's seeded base order: number i + 1 shows the base order's option (i + shift) mod n |
| `shown` | the options in the order the question shows them: shown[x - 1] is the option number (options.jsonl of the run that gave the options: settings.options_run) at place x: behind the number x of the numbered question (a lists run), or the x-th name of the names question's line (a people run) |
| `n_options` | n, the options shown: every option of the paper |
| `generated_text` | the model's answer as written (greedy), special tokens left out; not parsed |
| `finish_reason` | stop (the model ended the answer) or length (cut at answer_max_new_tokens) |
| `n_tokens` | tokens of the written answer, up to the end-of-turn token (not counted) |
| `token_ids` | the token ids of the written answer |
| `token_logps` | the log p of each token of token_ids at the place the model wrote it (greedy: the most likely token there), raw over the whole vocabulary |
| `end_logp` | the log p of the end token the model wrote after the answer; null for an answer cut at answer_max_new_tokens |
| `prompt_tokens` | tokens of the question's prompt |
| `first` | the read-out of the answer's first position {digits: the log p of the tokens 0..9 in that order, end: the log p of the end-of-turn token, top: the 5 most likely tokens, each {token_id, text, logp}}; raw log probabilities over the whole vocabulary, nothing renormalised; with the run's first_words (not empty), also words: {word: the log p of the word's one token there} (the names question: none) |
| `second` | per digit d of the run's second_digits (key 'd'; leading: each digit that begins a two-digit number of the question, 10 * d <= n, none for at most 9 options; all: every digit 1..9): the same read-out of the position after the prompt followed by d. What would follow a second digit (a third digit, the end) is never read |
