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

## 2. Scoring when one person is written in two spellings (2026-12-09)
- What: the names question shows every distinct spelling on its own line (the user, 2026-12-09), so the model may
  write one person twice, e.g. "J. D. Winefordner" and "John D. Winefordner". How such an answer is scored is not
  decided: counted once (as the greedy baseline's each-name-once scoring does), or otherwise.
- Why it matters: the person rule (shared_core.authorship.people.assign_people) merges spellings by surname and first
  initial, so it also merges different people: Karen L. Schmitz / Kathryn H. Schmitz, Tetsuo Imai / Toshio Imai
  (read on the lists runs lists/2026-12-01_qwen3-32b_starts-all-v3 and -first8-v3; 9.2% and 6.6% of their people have
  more than one spelling). Counting by that rule could count a true and a made-up name as one person.
- How to resolve: decide the scoring rule for written answers with two spellings of one surname, and check it on the
  greedy baseline's answers, so both sides are scored alike.
- Also to decide before the names question is scored (read of the smoke runs on 40 papers, 2026-12-09, scratch counts):
  (a) text beyond a name list: 35 of 480 Qwen2.5-72B answers and 2 of 480 Qwen3-32B answers add explanation, some ending
  with a "final answer" after a first, longer list (choose/2026-12-09_qwen2.5-72b_names-*-v3-s215of455, -s221of455);
  (b) answers that loop on a few names or copy half the line or more (11-21% of answers; the prompt asks for the surest
  name first, so a score over the first k names is possible); (c) answers cut at 512 tokens (0-21% by group and model);
  (d) a leading "Answer:" in some Qwen3-32B answers; (e) Qwen2.5-72B answers "none" for 19-25% of questions,
  Qwen3-32B for 0-4%.

## 3. A tune paper's true authors in a names prompt (2026-12-09)
- What: the first example of gen-select's names prompt (gen_select/config/prompts/mc_choose_names.txt), copied into
  starts_choice's names prompt v1, is "Why men are at higher risk for hepatocellular carcinoma?" (2012), a tune paper of
  split v3, shown with its true authors. starts_choice's prompt v2 replaces it (no example of v2 is in the input files).
- Why it matters: gen-select's names-question runs saw the answer of that one paper in every prompt.
- How to resolve: leave that paper out of gen-select's names-question results, or report it; one paper of 9,108.
- Also (code review, 2026-12-09): v2's first example answer, "Kaiming He; Xiangyu Zhang; Shaoqing Ren; Jian Sun", holds
  3 of the 4 true authors of "Faster R-CNN" (paper 424561d8, a recalled test paper, whose greedy answer already names
  all four), so the effect is about zero; a test pins this as the only input paper with more than two of its authors in
  an example answer.

## 4. Format flags keep some true lists out of the choice (2026-12-09)
- What: the lists step writes a list with a format flag apart (flagged.jsonl), never as an option (the user,
  2026-12-01). The comma_in_name flag also catches "..., Jr", which Qwen2.5-72B writes more often: 267 flagged lists
  against Qwen3-32B's 62; 29 of the 267 name a true author ("Lawrence F. Brass, Gregg L. Semenza, William G.
  Kaelin, Jr"). Over all flags, a flagged list names more true authors than every option of its paper in 26 papers
  (72B) and 40 (Qwen3-32B). (Independent check of lists/2026-12-09_qwen2.5-72b_starts-all-v3, 2026-12-09.)
- Why it matters: small, but it differs by model, and it drops true lists before the model can choose them.
- How to resolve: let a "Jr"/"Sr" suffix pass the comma flag, rebuild the lists runs and redo the choice, or report
  the loss per model.

## 5. The judge step uses a stronger outside model (2026-12-09)
- What: starts_choice's judge step has Claude Sonnet 5.5 (OpenRouter) read each forced-start candidate and drop
  non-lists or pull the names out of a sentence. It sees the candidate texts only, never the title or the true authors.
- Why it matters: the method claims recall without outside help; a reviewer may ask whether the gain comes from the
  judge. On Qwen3-32B's 291,456 candidates it changed 0.8%: 1,209 dropped, 1,058 names pulled out of a sentence
  (judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55); the rest were used as written.
- How to resolve: a rule-based filter checked against the Sonnet labels on Qwen3-32B (CPU, no cost), then the same
  lists and choice built from the rule's output; report both. The user (2026-12-09): format cleaning, answer it when
  a reviewer asks.
