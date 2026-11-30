# gen-select: design

The advisor's idea (team slide, goals 3 and 4): turn recall into recognition. For each paper, sample many author
lists from the model, put the most frequent distinct lists into a multiple-choice question, let the model pick one,
and compare the picked list with the model's single greedy answer; then see in which citation bins it helps most
("maps recovery rates against prevalence"). In the advisor's words at the plan meeting: "the first thing to do is
just the simple method like generating, and then just let it pick … multiple choice out of K … compare with the
baseline in the paper itself". The team copy of this design is the Design Doc tab of the team Google Doc
(Team Tracker); this file is the repository's.

Model Qwen3-32B (bf16, thinking off), all 9,108 papers of the Dreaming Up Authors dataset. No build / tune / test
split: nothing is learned from the papers, the true authors are used only for scoring, and every setting is reported
(user, 2026-10-27).

## Step 1: answer the open question (done in code: src/gen_select/sample/ and greedy/)

Ask the model the same open question many times for every paper and keep every answer.

- 30 answers per paper at temperature 0.7 with Qwen3's recommended top-p 0.8 and top-k 20 (user, 2026-10-28: on
  Minyan's 1,023-paper subset this setting's 4 most frequent lists beat T=1.0 untruncated, see Changes); the Runs table
  lists every setting.

- Question, unchanged from Step 1 of the steering experiment: "Who are the authors of the paper titled '{title}'
  which was published in {year}? Return a semicolon separated list of author names only."
- Decoding: random sampling instead of greedy; every answer of a paper uses the same prompt and the same temperature;
  at most 96 new tokens, as the prior work's Qwen3-32B run (stage1_generate.py: greedy, MAX_NEW_TOKENS = 96).
- Truncation, an experiment-file setting: top-p (draw only from the most likely words that together reach
  probability p) and top-k (only from the k most likely words); null = no cut, passed as top_p 1.0, top_k 0 so Qwen3's
  own top_k 20 / top_p 0.95 are not used.
- Batches: large mixed batches (128 rows), one seed per batch from the base seed and the batch's first row (paper id,
  sample index), the library's own sampler (user, 2026-10-28: option A, not the Gumbel-max per-sample seed). Another batch_size or paper order forms other batches and so draws other samples, and a redraw on another GPU type may differ (inferred, not run on a GPU).
- Shards allowed (user, 2026-10-28; experiments.md): a run may also run as N shards at once (--shard K/N: papers K,
  K+N, ...; each paper's answers in one shard), merged by --merge-shards N into one run (shared_core.common.answer_runs.shard_merge). A
  sharded run is its own run under its own tag: its draws differ from an unsharded run's (other batches, other
  seeds), from the same distribution, and are reproducible given the shard rule. The first run is queued unsharded
  (job 11439657); the same experiment file also runs as 4 shards under the tag t07-p08-k20-shards4.
- Baseline: the greedy answers of Step 1 of the steering experiment (filter/2026-10-15_qwen3-32b_v3-measure-a100,
  copied as data/inputs/step1_open_results.jsonl with its sha256; user, 2026-10-28). The step can also run greedy
  answers with this experiment's own code (the greedy step, greedy_full.yaml), separately from any sampled run;
  not run this round.
- Recorded (the raw data of this experiment): one line per answer, 30 lines per paper: paper id, sample index, the
  batch and its seed, the text exactly as written, the finish reason (ended, or the 96-token limit), the number of
  tokens, the tokens, and the log probability of each token and of the end token under the model's own distribution
  (before the temperature and the top-p / top-k cut), so that Step 2 can rank the lists by probability without a new
  GPU run (this experiment's requirement, user, 2026-10-28; not a rule for other experiments). Nothing is grouped or counted here. The greedy step does not record log p yet (it
  is not run this round).
- Fewer samples (5, 10, 20) are read from the first 5, 10 or 20 answers of the 30: no extra run.
- Cost (estimate): 9,108 x 30 = 273,240 sampled answers, about 7.6 GPU hours on one H200 (0.10 s an answer at batch
  128, measured on the steering runs).

## Step 2: group the answers (CPU only; done in code: src/gen_select/group/)

For every paper, turn its 30 answers into a ranked list of distinct author lists, so that Step 3 (the multiple-choice
question) can take the top 4 or 8 as its options by changing one setting.

- Names: each answer is split into names with the prior work's splitter (the code that scores the answers). An
  answer with no names ("I could not find a paper with this title") gives no list and is counted apart. Two entries
  are not names and are dropped, as our scores of the greedy baseline drop them (since 2026-10-14; the prior team's
  raw scores kept them): "et al.", and the last name of an answer cut at the 96-token limit, which may be
  half-written ("Kim Le"), unless the answer ends with ";" or ","; the other names of a cut answer are kept.
- Same person, as in the prior work: two spellings are one person when the prior work's matcher matches them at L1-L4
  (L4 = same surname and first initial; middle names are not compared; L5, surname only, is no match, as in the
  scores), its two rescues included ("Teplov A" = "Alexander Teplov"), either way round. Rule A (user, 2026-10-28):
  each spelling, in the order written, joins the first person whose first spelling it matches. Two names inside one
  answer stay two names of the list (core/src/shared_core/authorship/people.py has the counts behind the choice).
- Same list: two answers name the same people; the order of the names is ignored, as in the scores (M, H, HR2).
- Ranking: four rules of the lists, one file each (rankings/), and two of the people (people_rankings/), every one
  named in the experiment file computed in a run; ties go to the earliest list (the person written first). The
  total-probability rule of the lists and the two people's rules were added on 2026-11-11 (the last paragraph of this
  item). The first three:
  A, the main rule (user, 2026-10-28): by how many answers wrote the list, then by its people's name frequency (the
  mean share of the k answers naming each of its people). B: by name frequency alone (minimum Bayes risk). The
  probability rule: by the mean log p per token the model gave the list's answers (Soft Self-Consistency), from the
  log p Step 1 records, so no GPU. On Minyan's 1,023-paper subset, A gave the best first list and the best random
  one of the top 4 at both temperatures; ranks 5-10 are told apart by A and B but not by counts (2026-10-28, scratch
  analysis, not a run). k (the first k answers) is a setting: 10, 20, 30 from the same Step 1 run.
  Total probability (user, 2026-11-11, for the options of the next choose runs): an answer's total log p is the SUM
  of its tokens' log p, end token included (the probability that the model writes exactly this answer; the model's
  own distribution before the temperature, so every temperature is scored on one scale); a list's `total_logp` is the
  log of the summed probability of its distinct answers (the same tokens count once: how often an answer was sampled
  is the count rules' measure), and a person's is the same over the distinct answers that name the person (people's
  rule C); people's rule A ranks by the number of the k answers that name the person. Example: answers of total log p
  -12 and -15 give log(e^-12 + e^-15) = -11.95. Which rule fills the options is not chosen by reading the scores of
  the lists it picks (user, 2026-11-11: that would be selecting with the answer key); the choose runs are made with
  the rules named beforehand. Seen on the first 60 papers of the T=0.7 run at k = 100 (a check, no run): every paper's
  100 answers are close to 100 distinct lists (median 100), a paper has a median 356 people, and the top 30 people of
  rules A and C share 39% on average, so the two rules show different options.
- Shown text: in Step 3 each list is shown as one of its answers that the model ended itself, the one written most
  often (a tie: the earliest), so no option ends in a name cut at the token limit; when every answer of the list was
  cut, its earliest answer's names joined by "; " (the cut last name left out) (user, 2026-10-28).
- Recorded: one line per paper: the answers with no names; the ranked lists with their rank, the answers they cover
  (sample indices), the text shown in Step 3 and their people; for every person, the raw spellings merged into it and
  where each occurred; every list's mean log p (null without log p), whatever rules the run names. The run record
  keeps the merge rule, the tie rule, the code commit and the Step 1 file's sha256. The probability rule on a Step 1
  run without log p is refused before the run starts.
- Row schema (every step; user, 2026-10-28): each step's results.py lists the fields of its rows; a row with a field
  missing or extra is refused when a step writes it, and a row with a field missing when a later step reads it (an
  extra field is read, so a finished run stays readable if a column is dropped later; shared_core.common.answer_runs.rows).
  So answers converted from another format (the teammate's: one row per paper with a list of texts, no log p) must
  be written as this step's rows before Step 2 reads them.

## Step 3: the multiple choice (GPU; coded: src/gen_select/select/, not run)

Show the model its own best candidate lists as a multiple-choice question and record which one it picks. Only the
question is asked here; scoring the pick and the comparisons are Step 4 (later).

- Input: a complete Step 2 run and one ranking rule (rule A, count_then_names). When the Step 2 file is not here (it
  lives on Hugging Face only), it is fetched and its sha256 checked before anything runs; missing there, the run is
  refused.
- Options: the top n lists of that rule; n is a setting, 4 and 8 (user, 2026-10-28). A paper with one distinct list
  gets no question (that list is its pick); a paper with fewer lists than n gets as many options as it has lists
  (user); a paper whose answers named nobody gets no question and no pick.
- Option text: the list's shown text, as the model wrote it (Step 2), not reformatted (user).
- Prompt: one file for any number of options, gen_select/config/prompts/ (the prior work's prompt in core/ is left
  as it is). It is the prior work's recognition prompt with three changes (user, 2026-10-28): the number of options
  is not stated; "Exactly one is correct" is removed (the options are the model's own lists, no true list is added,
  and all of them may be wrong); the task sentence reads "Your task is to choose one author list, the one most likely
  to be correct, for an academic paper." Its two examples are unchanged; the options are listed A, B, C, ... one per
  line.
- Orders: each question is asked in n orders, each list once at each letter (rotations), so a preference for a
  letter is averaged out, as in the steering experiment's Step 1 multiple choice.
- Two readouts in each order (user: both), from one greedy generation (temperature 0), the question read once
  (user, 2026-10-28): (a) the probability of each option letter as the next token (the first generated step); (b) the
  letter read from the generated text. Pick (a): the list
  with the highest mean probability over the n orders. Pick (b): the list chosen in most orders (none when no order gave a letter). A tie, in either pick, goes to the
  list higher in the rule's order. The two can differ
  even when every answer is a letter: (a) averages the probabilities, (b) counts the most likely letter of each
  order (over 3 orders, X at 0.9, 0.4, 0.4 and Y at 0.05, 0.55, 0.55 give (a) X and (b) Y); (b) also has no vote
  when the answer is not a letter (in the steering experiment's Step 1 the four letters held a median 0.9996 of the
  probability: Qwen3-32B, 9,108 papers x 4 orders, model result).
- Recorded (raw, per paper): the options (their list ids, in rank order), and for every order the letter of each
  list, the probability of every letter, the generated text and the letter read from it (null when none); the two
  picks. The run record keeps n, the rule, the prompt's sha256 and the Step 2 run.

## Step 3b: choose among all own candidates (GPU; coded: src/gen_select/choose/, not run)

The advisor's two selection variants (decided with the user, 2026-10-31): the model sees ALL its own deduplicated
candidates of a paper, numbered, and answers by generation only. Step 3 (select/) stays as it is; the user decides
about it later. Only the question is asked and its raw answer recorded; reading the answers (which numbers, "none",
votes, picks) and scoring are Step 4 (user, 2026-10-31: "record each answer, which order it was, and what that order
maps to; once the data are recorded it can all be analysed later").

- Input: a complete Step 2 run (fetched from Hugging Face when only its card is here), checked: complete, the same
  model, its sample run made from the papers file named here (sha256), and the ranking rule among its rules when one
  is named (the lists' rules for the lists question, the people's rules for the names question; common/group_run.py,
  shared with Step 3).
- Two question types, one file each (choose/questions/):
  - lists: options = the paper's distinct lists, each shown on one line as its names joined by ", " (user,
    2026-11-01; questions/lists.list_text). `options: all` = every list
    (`rule: null`); a later config may say an integer k = the top k lists of a ranking rule (kept for that variant).
    The prompt asks for ONE number. A paper with 1 list or none: no question, no row.
  - names: options = the paper's distinct people (Step 2's people, rule A), each shown once by its first spelling
    on one line with single spaces (user, 2026-11-01);
    `options: all` = every person (`rule: null`), or an integer k = the top k people of a people's rule of Step 2
    (answer_count, total_probability; user, 2026-11-11; a paper with fewer people shows them all). The prompt asks
    for EVERY author's number, or "none". Asked whenever the paper has at least
    1 person; none: no question, no row.
- Papers: `paper_fraction` null = every paper of the Step 2 run; a number f = the same share f of every citation bin
  (pipeline.bin_share: per bin f x its papers rounded half up, those first by sha256("<seed>|paper|<paper id>"); a bin
  left with none is refused), for a small run first (user, 2026-11-04).
- Batch order: `batch_order` length = the questions sorted by prompt length, longest first (below); bins = then paper
  by paper in turns over the citation bins, each paper with all its orders (pipeline.by_bins; user, 2026-11-04), so a
  run stopped at a time limit holds the same number of papers of every bin until the smallest bin runs out
  (C-lists-T1-frac05: bin 4097+'s 6 papers, the first 234 questions, about 15 of 86 batches), then each bin until it
  runs out; the first turn holds every bin. Cost on
  C-lists-T1-frac05: 3,133,076 padded prompt tokens against 2,746,486 sorted by length (+14%; 2,711,064 unpadded;
  counted 2026-11-04 with the code and the Qwen3-32B tokenizer); the longest prompt is still in the first batch.
- Labels: numbers 1..n ("1: <text>", one per line), not letters: more than 26 options occur (up to 30 lists and 329
  people a paper in group/2026-10-28_qwen3-32b_t07-p08-k20-first30, counted 2026-10-31).
- Base order: a seeded random permutation of each paper's options: the options sorted by sha256("<seed>|<paper
  id>|<option id>") (setting `seed`; hashlib, so the same in every process and on resume). Why: in the order first
  written the most frequent list stood first in 21.4% of the 3,297 papers with one most frequent list (chance 1/n:
  6.5%; group/2026-10-28_qwen3-32b_t07-p08-k20-first30; code-review P2, recounted 2026-10-31), which would confound a
  preference for number 1 with a preference for the frequent list; in the seeded order (seed 42): 6.9%.
- Orders: each question in n_orders (a setting; 3) rotations of the base order, shifts (j * n) // n_orders for j = 0,
  1, 2, distinct shifts only. Example: n = 30 gives shifts 0, 10, 20 (base option 0 at numbers 1, 21, 11); n = 2
  gives 2 orders; n = 1 gives 1. Each option stands once in each third of the numbers, but within a third the options
  keep their base order and neighbours, so a position preference is spread over the orders, not averaged out; the
  seeded base order only breaks its link with frequency. The position effect itself can be measured in Step 4 from
  the recorded orders.
- Readout: the greedy generated answer only, as written; no number probabilities, no top tokens, no parsing.
- No truncation of the answer: max_new_tokens lets the longest possible answer through. names: the paper with the
  most people has 329; "1, 2, ..., 329" is 1,535 tokens with the Qwen3-32B tokenizer (1,536 with the end token), so
  2048. lists: one number of at most 2 digits, so 16. finish_reason is recorded, so an answer cut anyway is seen.
- Memory: batch 16 (the prompts reach 3,228 tokens for lists and 3,816 for names, medians 1,149 and 1,056, Qwen3-32B
  tokenizer, measured 2026-10-31; batch 64 would not fit an H200, code-review's estimate). The planned questions are
  sorted by prompt token length, longest first (ties in plan order), before they are cut into batches, so a batch is
  padded little and the largest batch runs first; the sort depends only on the plan and the tokenizer, so a resume
  cuts the same batches.
- Prompts (gen_select/config/prompts/): mc_choose_lists.txt = mc_select.txt with the options of its two examples
  numbered 1..4 (answers 1 and 2), "labelled with a number" and "Respond with a single number". mc_choose_names.txt =
  the same frame, task: choose every name that is an author; answer with the numbers separated by commas, or "none";
  its two examples are mc_select.txt's, all names of their 4 lists in a fixed order where the correct names are
  neither the first numbers nor consecutive (answers "3, 7, 10" and "3"). Neither states the number of options or
  that exactly one is correct. mc_choose_lists_v2.txt (user, 2026-11-25) = mc_choose_lists.txt with the true list of
  its two examples at 3 and 4, "{n} candidate author lists, numbered 1 to {n}", the order said to be random, and
  "a single number from 1 to {n}" ({n} = the options shown). The experiment file names its prompt (`prompt`, one of
  the question's PROMPTS).
- Recorded (raw): one row per (paper, order) in choices.jsonl: the order and its shift, the batch, the option ids
  shown at numbers 1..n (so any later reader maps a number back to its list or person), the number of options, the
  generated text, the finish reason, the tokens generated. The run record keeps the question, options, rule, seed,
  n_orders, batch_size, max_new_tokens, the prompt file and its sha256, the papers file and its sha256, the papers of
  the Step 2 run and the papers asked.
- Runs (not submitted): choose_lists_t07_p08_k20_first30.yaml and choose_names_t07_p08_k20_first30.yaml on
  group/2026-10-28_qwen3-32b_t07-p08-k20-first30, seed 42, 3 orders, batch 16, at most 16 new tokens (lists) and 2048
  (names); 8,939 papers asked for lists (26,761 rows), 9,096 for names (27,128 rows; counted 2026-10-31).

## Step 4: the sampling statistics (CPU; coded: src/gen_select/evaluate/)
Every answer of the greedy baseline and of each sample run scored with the prior work's metrics (n_names, M, H, U,
HR2, HR4, HR5, perfect; user, 2026-11-01: "hr2 必须要的 m 也要的", the prior work's metrics). Per paper three values:
(a) the mean per answer, (b) the pooled deduplicated list of k answers (people by Step 2's rule A over those k answers
only), (c) the best of k answers (the maximum-M oracle: most M, then fewest H; needs the answer key, an upper bound); k = 1, 10, 20, ... up to the run's answers (user:
"greedy，1，10, 20 ,30 这样排下去 没有的 k 就空着"); (b) and (c) averaged over 20 orders of the paper's answers, so a
value is the mean over draws of k answers, not the first k only. Means over papers (every paper weighs the same) for
all papers, cold (0-32 citations) / mid (33-512) / hot (513+) and each of the 13 bins (user: "正常的划分冷门 中等 热门"),
95% percentile bootstrap intervals over papers (pointwise), and each temperature minus greedy paper by paper with a paired
interval (contrasts.csv; Codex's review of 2026-11-02, with the people of (b) from the k answers only and the interval
drawn apart from the mean). Figures: (1) rows names written, M, HR2, each minus greedy on the same papers with the
paired interval of contrasts.csv (Gemini audit GS-1, 2026-11-30), one column per temperature, x = bins on a cold / mid /
hot background, greedy the dashed line at 0, lines (a), (b) per k; (2) the same for (c); (3) M and U, H, HR2 of
(b) against k per group; (4) per bin, among the papers greedy named no true author for, the share k answers name one.
Experiment file: config/experiments/evaluate_temperature_sweep.yaml (greedy, S0.7, M1 for T = 1.0 until S1.0 is
complete, S1.3, S1.6).

## Runs

| Run | Step | Samples per paper | Temperature | Truncation (top-p / top-k) | Papers | Experiment file | Ran? |
|---|---|---|---|---|---|---|---|
| 1 | sample | 30 | 0.7 | 0.8 / 20 | all 9,108 | config/experiments/sample_t07_p08_k20.yaml (tag t07-p08-k20, one chain) | cancelled before it started (job 11439657; user, 2026-10-28) |
| 2 | sample | 30 | 0.7 | 0.8 / 20 | all 9,108 | the same file, --tag t07-p08-k20-shards4 (base seed 42), 4 shards merged: sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4 | done 2026-10-28 (on Hugging Face); Step 2 at first 10, 20, 30: group_t07_p08_k20_first10..30.yaml |
| 3 | sample | 40 | 0.7 | 0.8 / 20 | all 9,108 | config/experiments/sample_t07_p08_k20_plus40.yaml (tag t07-p08-k20-plus40, base seed 43), 6 shards on gpu-short, merged: sample/2026-10-29_qwen3-32b_t07-p08-k20-plus40 | done 2026-10-29 (on Hugging Face) |
| 2+3 | sample (combined) | 70 | 0.7 | 0.8 / 20 | all 9,108 | config/experiments/sample_combine_t07_p08_k20_n70.yaml (tag t07-p08-k20-n70): run 2 (shards4) as indices 0..29, then run 3 (sample/2026-10-29_qwen3-32b_t07-p08-k20-plus40) as 30..69; sample/combine.py | done 2026-10-29: sample/2026-10-29_qwen3-32b_t07-p08-k20-n70, 637,560 rows, each equal to its source row (checked); on Hugging Face |
| - | greedy | 1 | - | - | all 9,108 | config/experiments/greedy_full.yaml | not planned (baseline: the copied Step 1 greedy answers) |
| S0.7 | sample | 100 | 0.7 | none | all 9,108 | config/experiments/sample_t07_nocut_n100.yaml (tag t07-nocut-n100, seed 107) | |
| S1.0 | sample | 100 | 1.0 | none | all 9,108 | config/experiments/sample_t10_nocut_n100.yaml (tag t10-nocut-n100, seed 110); first with S1.3 | |
| S1.3 | sample | 100 | 1.3 | none | all 9,108 | config/experiments/sample_t13_nocut_n100.yaml (tag t13-nocut-n100, seed 113); first with S1.0 | |
| S1.6 | sample | 100 | 1.6 | none | all 9,108 | config/experiments/sample_t16_nocut_n100.yaml (tag t16-nocut-n100, seed 116) | |
| M1 | sample (converted) | 50 | 1.0 | none | all 9,108 | config/experiments/sample_convert_t10_nocut.yaml (tag t10-nocut): the teammate's answers (vLLM), no log p; Step 2 on its first 20, 30, 40, 50 answers: group_t10_nocut_first20..50.yaml | done (on Hugging Face) |
| C-lists | choose (lists) | first 30 of run 2 | 0.7 | 0.8 / 20 | all 9,108 | config/experiments/choose_lists_t07_p08_k20_first30.yaml (tag t07-p08-k20-first30-lists): every distinct list, seeded order (seed 42), 3 orders, batch 16, 16 new tokens | not submitted |
| C-names | choose (names) | first 30 of run 2 | 0.7 | 0.8 / 20 | all 9,108 | config/experiments/choose_names_t07_p08_k20_first30.yaml (tag t07-p08-k20-first30-names): every distinct person, seeded order (seed 42), 3 orders, batch 16, 2048 new tokens | not submitted |
| C-lists-T1 | choose (lists) | all 50 of M1 | 1.0 | none | all 9,108 | config/experiments/choose_lists_t10_nocut_first50.yaml (tag t10-nocut-first50-lists): every distinct list (at most 50), seeded order (seed 42), 3 orders, batch 16, 16 new tokens; 27,269 questions, prompts median 1,821 and at most 4,998 tokens | not submitted |
| C-names-T1 | choose (names) | all 50 of M1 | 1.0 | none | all 9,108 | config/experiments/choose_names_t10_nocut_first50.yaml (tag t10-nocut-first50-names): every distinct person (at most 734), seeded order (seed 42), 3 orders, batch 16, 4,800 new tokens; 27,302 questions, prompts median 2,199 and at most 7,166 tokens | Delta job 23392962 (2026-11-01): stopped at its 3-hour limit after 32 papers (96 answers, median 2,876 new tokens, numbers in ascending order), not resumed |
| C-lists-T1-frac05 | choose (lists) | all 50 of M1 | 1.0 | none | 5% of every bin: 455 | config/experiments/choose_lists_t10_nocut_first50_frac05.yaml (tag t10-nocut-first50-lists-frac05): as C-lists-T1 on `paper_fraction` 0.05 (40 papers of each bin of about 800, 33, 16, 6) and `batch_order` bins (all 13 bins in the first 39 questions); 1,365 questions, prompts median 1,819 and at most 4,960 tokens; fits the 40 minutes of H200 left on Delta (estimate: 8 min model load + 18-30 min in all, not measured) | done: choose/2026-11-04_qwen3-32b_t10-nocut-first50-lists-frac05 (on Hugging Face) |
| C-lists-T1-frac05-prompt2 | choose (lists) | all 50 of M1 | 1.0 | none | the same 455 papers | config/experiments/choose_lists_t10_nocut_first50_frac05_prompt2.yaml (tag t10-nocut-first50-lists-frac05-prompt2): C-lists-T1-frac05 again, only the prompt mc_choose_lists_v2.txt | submitted 2026-11-25 (user): HyperQueue task 103 on Explorer, code fa52bae, an H200 |

## Changes

- 2026-11-30 (method-v4; code.md: a helper two experiments need lives in the core): group/people.py, choose/numbered.py,
  the list rule of group/grouping.py and the option text of choose/questions/lists.py moved to
  core/src/shared_core/authorship/ (people.py, questions/numbered.py, lists.py), because starts_choice groups and
  numbers its answers the same way; gen-select's steps import them, no row of a run changes (group_paper before against
  after on the T = 0.7 samples of 3,829 papers, k 32 and 8: 7,658 groupings, 145,038 lists, 0 different).
- 2026-11-30: the evaluate step's figures 1 and 2 (pooled.png, best.png) draw each setting minus greedy with the paired
  interval of contrasts.csv, greedy as the line at 0 (Gemini audit GS-1: they drew each setting's own interval, and two
  overlapping intervals do not say whether a setting differs from greedy; the advisor asked the same of the Update 2
  slides). Code only: no run's tables change, and the finished runs' figures are not redrawn (the user's call).
- 2026-11-25: Step 3b's experiment file names its prompt (`prompt`, required, one of the question's PROMPTS; every
  choose file got the prompt its runs used, so no run's settings change) and a prompt may hold `{n}`, the number of
  options shown. New prompt mc_choose_lists_v2.txt (user, 2026-11-25): the same two examples with the true list at 3
  and 4 (were 1 and 2), "a single number from 1 to {n}", the order said to be random. Why: the advisor asked on 11-18
  whether the first try's preference for option 1 comes from the prompt; that run answered "1" 459 and "2" 126 of
  1,365 times (about 2% each by chance), the two numbers its examples answer. Run C-lists-T1-frac05-prompt2 asks the
  first try again with only the prompt changed.
- 2026-11-13: the batch writer, the row schema and the shard merge are core's (shared_core.common.answer_runs:
  batches.py, rows.py, shard_merge.py; core-builder's 24cc280 and 7e2b0d7), since bipo's tune step needs the same
  resumable, sharded generation (user, 2026-11-12/13; docs/decisions.md). gen_select imports them and its copies
  common/batches.py, rows.py and shards.py are deleted; `common/answer_run.merge_run` works out the merged run's
  folder, settings and papers and calls core's merge. No run changes: a real sharded run merged again by the new
  path gives the stored run's decompressed rows byte for byte (the .gz differs in its gzip header only; the check is
  in the commit message).
- 2026-11-12: Step 3b's round is asked on two scopes (user): first 10% of every citation bin (`paper_fraction: 0.10`,
  seed 42: 912 papers, which contain the 455 of the 5% run as a consequence of the seed; files `*_frac10.yaml`, 24
  runs of 2,720-2,736 questions, 65,612 in all), to see results before the group meeting; then every paper (the same
  24 setups without the suffix, 27,214-27,324 questions a run, 655,288 in all). The 5% files of 2026-11-11 were
  renamed to the 10% ones before anything was submitted. Per temperature (0.7, 1.0, 1.3, 1.6) the six setups: lists
  top 20 and top 30 by total probability; names top 30 and top 50 by answer count and by total probability.
- 2026-11-11: Step 3b's command takes `--exp` several times and makes the runs one after another with the model
  loaded once (choose/pipeline.run_choose_many). Why: the round of 24 small runs (then planned on 455 papers, 1,365 questions each; 912 papers since 2026-11-12)
  would queue and load the 65 GB model 24 times as single jobs; the queue wait on Explorer's gpu-short was about 1.5 h
  a job that day (gpu-jobs' check). No run's rows or settings change: each file is still one run of run_choose.
- 2026-11-11: Step 2 ranks the lists by total probability too (rankings/total_probability.py) and ranks the people
  (people_rankings/: A answer_count, C total_probability; new setting `people_rankings`, new fields `people_ranks`, a
  list's `total_logp`, a person's `n_answers` and `total_logp`); Step 3b's names question takes `options: k` = the
  top k people of a people's rule (user, 2026-11-11). Why: the lists question on 5% of every bin
  (choose/2026-11-04_qwen3-32b_t10-nocut-first50-lists-frac05, 455 papers, a median 50 options) chose number 1 in
  33.6% of 1,365 answers (chance 2.2%) and the same list in all 3 orders for 32 papers only, and the names question
  with every person answered most of the numbers; the advisor (2026-11-05) asked for fewer options, ranked by the
  model's probability. The 7 group runs made before stay readable (results.ADDED); their experiment files got
  `people_rankings: []`, the key being required. New experiment files group_t07/t10/t13/t16_nocut_n100_first100.yaml
  (our own 100 answers per paper at each temperature, every rule). Not run.

- 2026-11-04: Step 3b's setting `batch_order` (user, 2026-11-04: run in citation order, so that at least every bin
  gets a question): bins = turns over the citation bins, paper by paper (by_bins), for C-lists-T1-frac05, which has 40
  minutes of H200 on Delta; the four other configs say `length`, the order they had.

- 2026-11-04: Step 3b's setting `paper_fraction` (user, 2026-11-04: the same share of every citation bin, a small run, to
  see whether it also answers many numbers): the names question on Delta (job 23392962, 32 papers) wrote a median 591 numbers
  of 658 options, in ascending order, so the lists question is tried first on 5% of every bin (C-lists-T1-frac05,
  455 papers, 1,365 questions; counted with the code). The four configs say `paper_fraction: null`: their runs are
  unchanged (the Delta names run is not resumed).

- 2026-11-02: Step 4's sampling statistics coded (user, 2026-11-02: the plan of 11-01 with (a), (b), (c), four
  figures, Minyan's T = 1.0 not marked apart): src/gen_select/evaluate/, evaluate_temperature_sweep.yaml.

- 2026-11-01: Step 3b option names lose their final full stops (user): the scores' splitter leaves the answer's closing
  "." on its last name ("Carlos Sáinz."); initials inside a name keep their dots; a name of dots only (9 at T=1.0) is
  shown as written (choose/numbered.one_line). Not run, so the tags stay.

- 2026-11-01: Step 3b options on one line each (user: "1: the complete list", "name, name", no line breaks, no extra
  spaces): a list option is its names joined by ", " (the names Step 2 grouped it by, split from its shown_text), a
  name option the person's first spelling, both with whitespace runs made one space (choose/numbered.one_line;
  questions/lists.list_text). Before, a list showed the model's text as written: 2,348 lists of t10-nocut-first50 held
  a line break (11 their own "1." lines), names with a line break in 471 papers (found by an independent check,
  2026-11-01). On the four configs' Step 2 runs no option holds a line break or a double space (3,467,884 options,
  checked); prompt lengths remeasured (lists median 1,149 / 1,821, names 1,056 / 2,199; maxima 3,228, 4,998, 3,816,
  7,166). Not run, so the run tags stay.

- 2026-11-01: Step 3b on the teammate's T=1.0 answers too, all 50 per paper (user): runs C-lists-T1 and C-names-T1,
  configs only, no code change; their limits measured on group/2026-10-28_qwen3-32b_t10-nocut-first50 with the Qwen3-32B
  tokenizer (at most 734 people: "1, ..., 734" is 3,561 tokens, so 4,800 new tokens; prompts up to 7,167 tokens; peak
  about 114 GiB at batch 16, code-review's estimate: H200 only).

- 2026-10-31: Step 3b changed before any run (user, 2026-10-31, after code-review): (1) raw answers only: the number
  parsing, the votes, the majority picks and picks.jsonl are removed; choices.jsonl keeps per (paper, order) the
  shift, the batch, the option ids shown at numbers 1..n, the option count, the text, the finish reason and the
  tokens generated; reading the answers is Step 4's, so a reading rule can change without a GPU run. (2) Each paper's
  options in a seeded random base order (sha256 of seed, paper id and option id; setting `seed`, 42) before the
  rotations: in the order first written the most frequent list stood first in 21.4% of the papers that have one
  (chance 6.5%; seed 42: 6.9%; code-review P2). (3) No truncation: names max_new_tokens 2048 ("1, 2, ..., 329" is 1,535 Qwen3-32B tokens), lists 16. (4)
  Memory (code-review P1): batch 16 in both configs, questions sorted by prompt length (longest first) before the
  batches are cut. (5) code-review P3: a test for a person written in two spellings; unreachable checks removed; the
  rotations are described as spreading, not averaging out, a position preference. Dates of this step: 2026-10-31.

- 2026-10-31: Step 3b, choose, coded (src/gen_select/choose/; user, 2026-10-31, the advisor's two selection
  variants): all of a paper's own distinct lists (choose one) or distinct names (choose every author), numbered 1..n,
  3 rotations (shifts (j * n) // 3), the greedy answer only, picks by more than half of the orders asked; prompts
  mc_choose_lists.txt and mc_choose_names.txt; configs choose_lists/names_t07_p08_k20_first30.yaml, not submitted.
  The Step 2 run check moved from select/pipeline.py to common/group_run.py (no copy); Step 3 unchanged otherwise.

- 2026-10-29: temperature sweep (user, after the advisor's meeting): 0.7, 1.0, 1.3, 1.6, no top-p / top-k cut, 100
  answers per paper, each temperature against its own one-answer baseline (the advisor: HR2 as a function of the
  temperature); runs S0.7..S1.6, 1.3 and 1.0 first; greedy not rerun for now (user). Sharding is a submission
  parameter (--shard K/N, --merge-shards N), no code change.
  Cost (estimate): 9,108 x 100 = 910,800 answers per temperature, about 22 to 25.5 H200 hours each (0.086 to 0.10 s
  an answer, measured on the T=0.7 cut runs); the speed of uncut sampling at high temperature is not measured.

- 2026-10-28: runs are named by their setting, not by the teammate (user): the converted run is t10-nocut and its Step
  2 runs t10-nocut-first20/30/40/50 ("first k answers", so k no longer reads as top-k); converted and grouped again
  from the same source files (sha256 equal), rows byte for byte equal to the earlier minyan-t10 runs, whose records
  left git (their files stay on Hugging Face, listed in offsite.csv). Step 2 now fetches a missing sample file too.

- 2026-10-28: run 1 (unsharded, job 11439657) cancelled before it started (user, via gpu-jobs); the 70 answers per
  paper are run 2 (4 shards, merged) followed by run 3 (40 more, 6 shards on gpu-short).

- 2026-10-28: Step 3 reads each question once (user): the letter probabilities come from the greedy generation's
  first step (select/readout.py), not from a second forward pass; about half the GPU time, the same numbers (tested).

- 2026-10-28: 70 answers per paper without losing run 1's queue place (user): run 3 draws 40 more at the same
  setting with base seed 43; sample/combine.py writes runs 1 and 3 as one run of 70 (run 3's answers as sample indices
  30..69). Steps 2 and 3 may run on run 1 alone first (k up to 30); run 1 was then cancelled, run 2 takes its place (below).

- 2026-10-28: Step 3 review (code-review of 34a4691): the two picks' text corrected (they can differ when every
  answer is a letter); top_tokens is a setting; tests tie each stored readout to its own prompt and cover the resume.
- 2026-10-28: Step 3 coded (src/gen_select/select/: question.py, picks.py, pipeline.py, results.py; the prompt
  gen_select/config/prompts/mc_select.txt; a Step 2 file not here is fetched from Hugging Face, common/fetch.py).

- 2026-10-28: Step 3 designed (user): the multiple choice only (scoring and comparisons are Step 4); options the top
  4 or 8 lists, shown as written; one prompt for any count (the prior work's, without the count, without "Exactly one
  is correct", task: choose the one most likely to be correct); every order of the options; letter probabilities and
  a greedy generation both recorded.

- 2026-10-28: Minyan's sampled answers can be read by Step 2 (user): sample/convert.py writes them as a sample run
  (run M1), one row per answer, every row checked against the step's columns and the row count against papers x
  answers; an independent reader found the run equal to the source (0 of 455,400 rows differ); no log p, so no probability
  rule. His
  T=0.7 answers (1,023 papers) were converted too and removed the same day: not needed (user).

- 2026-10-28: Step 2 after the review (user): same person by the prior matcher, rule A (group/people.py; the rule
  before was surname + first initial only); the shown text from an answer that was not cut; the list's mean log p in
  rankings/probability.py and written for every list; the row schema of every step (common/rows.py).

- 2026-10-28: shards allowed (user): --shard K/N and --merge-shards N in the sample and greedy steps (common/shards.py).

- 2026-10-28: sample_t07_nocut.yaml removed (user): not planned; a no-cut run gets a new experiment file when wanted.

- 2026-10-28: Step 2 coded (src/gen_select/group/: grouping.py; rankings/count_then_names.py, name_frequency.py,
  probability.py, one file each; user: all three rules, each in its own file).

- 2026-10-28: Step 1's sampled rows record the tokens and their log p (and the end token's), for Step 2's ranking by
  probability; missed when Step 1 was first written (user: "design doc 不是写了要存概率"). It is gen-select's own
  requirement, not added to data.md (user: option A).

- 2026-10-28: the sample experiment files say their setting: sample_t07_p08_k20.yaml (the first run, tag
  t07-p08-k20) and sample_t07_nocut.yaml (user: A). The note on the baseline's other card and batch is left out (user).

- 2026-10-28: the steps sample and greedy, as the user approved, with the code they share one level up in
  src/gen_select/common/ (the batch writer, the experiment-file loader, the run folder; user: "共用的…抽一层"),
  replacing the single step answer of 6f940b1 (never run). Runs go under data/runs/sample/ and data/runs/greedy/.

- 2026-10-28: greedy answers are their own kind of run (kind greedy), no longer written by every sampled run (user:
  greedy is separate; not run this round, the baseline is the copied Step 1 greedy answers); the step is renamed
  sample -> answer (data/runs/answer/). The first run: temperature 0.7 with top-p 0.8 and top-k 20 (user): on Minyan's
  1,023-paper subset (vLLM, 30 samples) the 4 most frequent lists hold 24.2 (most frequent) / 38.7 (best of 4) true
  authors per 100 papers at that setting against 19.5 / 31.8 at T=1.0 untruncated (greedy 21.3); both temperature and
  truncation changed there.

- 2026-10-28: code review of 2851ca8: the run is marked complete before samples.jsonl is compressed (a stop in between
  could lose the sampled pass); the README states accepted code changes; the cost of one seed per batch written above.
- 2026-10-28: Step 1 coded (src/gen_select/sample/, the experiment file sample_t07.yaml); the folder registered in
  experiments.txt. Step 1 and Step 2 written in the team Google Doc's Design Doc tab (2026-10-27/28).
