# 2026-12-09_qwen2.5-72b_names-first16-v3-s25of65

starts_choice, the choose step (starts_choice/docs/designdoc.md): per paper one names question over all the paper's name spellings (a people run's options), shown on one line separated by '; ' and asked in up to n_orders rotations of a seeded order; per order the names the model wrote, as written, and its tokens' log probabilities. No position is read out. Nothing is parsed, picked or scored against the true authors here.

- status: complete; papers: 140; shard: {'k': 25, 'n': 65}; limit: None
- model: qwen2.5-72b (revision 495f39366efef23836d0cfae4fbe635880d2be31)
- options: people/2026-12-09_qwen2.5-72b_starts-first16-v3 (a people run); prompt mc_write_names_v2.txt, 4 orders, at most 512 tokens a written answer; seed 42
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98), starts_choice/config/prompts/mc_write_names_v2.txt (c354b244)
- written: {'papers': 140, 'papers_not_asked': 0, 'questions': 560, 'prompt_tokens': 585944, 'answers_cut': 100}
- experiment file: starts_choice/config/experiments/choose_names_first16_v3_72b.yaml; code commit: f01a44b72b851e1234782ef03b3ee55e6726b72c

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
