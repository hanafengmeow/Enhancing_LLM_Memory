# Critical notes

Known issues put aside so the main runs go first (the user, 2026-12-09: "我们先把重要的东西跑了 后面再解决小的问题").
Each item says what the issue is, why it matters, and what would resolve it. Delete an item when it is resolved.

## 1. The names question's prompt differs from gen-select's (2026-12-09)
- What: starts_choice's names question (choose_names_*_v3.yaml) is to use a changed prompt: the options are said to be
  in random order, and the model is told to choose only the names it is sure of (the user, 2026-12-09). gen-select's
  names question used `mc_choose_names.txt` without either sentence.
- Why it matters: the names-question numbers of starts_choice and of gen-select (M 0.274, H 9.58 per paper on all
  papers, observations/selection.md) are then not a like-for-like comparison of the candidate pools (forced starts vs
  samples): the prompt changed too.
- How to resolve: run one of the two pools with the other's prompt (a GPU run), or report the two as different
  prompts and compare each only with its own greedy baseline.

## 2. The judge step uses a stronger outside model (2026-12-09)
- What: starts_choice's judge step has Claude Sonnet 5.5 (OpenRouter) read each forced-start candidate and drop
  non-lists or pull the names out of a sentence. It sees the candidate texts only, never the title or the true authors.
- Why it matters: the method claims recall without outside help; a reviewer may ask whether the gain comes from the
  judge. On Qwen3-32B's 291,456 candidates it changed 0.8%: 1,209 dropped, 1,058 names pulled out of a sentence
  (judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55); the rest were used as written.
- How to resolve: a rule-based filter checked against the Sonnet labels on Qwen3-32B (CPU, no cost), then the same
  lists and choice built from the rule's output; report both. The user (2026-12-09): format cleaning, answer it when
  a reviewer asks.
