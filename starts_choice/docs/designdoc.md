# starts_choice: design (as decided and as built)

The current design only: what each step builds, from what, what it writes, who reads it, and what is fixed. Every
change adds one line to "Changes" at the end, in the same commit as the change. Numbers say which run they come from.

## What and why

The project's goal: a model holds long-tail facts it cannot recall. Stated for any fact (subject, relation, answer):
the model is asked the question, and its one greedy answer is wrong although the model would recognise the true
answer. The testbed is authorship: subject = a paper's title and year, relation = "written by", answer = the list of
authors.

The method needs no knowledge of the answer and trains nothing. It is applied to every question alike, before any
answer is written; it never checks whether the greedy answer is right:

1. **Forced answer starts.** Read the model's probabilities for the first token of the answer. Take the 32 most likely
   tokens that differ as text. Force each one as the first token and let the model complete the answer greedily. This
   gives 32 candidate answers; the first is the model's greedy answer.
2. **The model's own choice.** Of the candidates that are author lists, group those that name the same people into one
   list. Show the distinct lists as the numbered options of one question and let the model write the number of the
   list it takes to be the paper's author list.

The question this run answers: over the whole dataset, long tail included, does the list the model chooses among its
own forced-start answers name more true authors than its greedy answer, and more than the list it chooses among as
many ordinary samples?

## Where it came from

The study `routes` of `experimental/` (runs `routes/2026-11-17_qwen3-32b_known-tune-all-bins` and `-read`;
observations/selection.md, routes-all-bins-known-tune). On the 566 known tune questions of split v3 (Qwen3-32B), the
choice among the first 8 forced starts returned +0.118 true authors per question more than the greedy answer (95%
interval +0.079 to +0.162; greedy 49 true authors in all, the choice 116), with as many made-up names; the choice
among 8 ordinary samples (T = 0.7) returned +0.083 (+0.046 to +0.122); starts minus ordinary +0.035 (-0.007 to
+0.080). The pool of 32 starts held 381 true identities over 238 questions, the pool of 8 held 224 over 153; a choice
among more than 8 was never asked. That study's question had at most 8 lettered options, 2 option orders, the options
rewritten "initial. surname", and returned the option with the highest averaged letter probability.

The design below replaces it (the user, 2026-11-30): every paper, 32 starts, and three steps: the model generates,
the candidates are judged, the model chooses among its own lists (gen-select's grouping, numbered question and prompt,
the orders kept apart, raw rows only).

## The steps (the user, 2026-11-30)

| Step | Who | What | State |
|---|---|---|---|
| 1. answer | the model, GPU | per paper the 32 forced-start answers and their forward scores, stored; nothing else | coded; this document's "Step answer" |
| 1b. greedy | the model, GPU; `src/starts_choice/greedy/` (2026-12-18) | per paper one real greedy answer to the open question, generated on its own (never forced start 0), with its token ids, each token's log probability (teacher-forced pass), their sum and mean; the forced starts' question, decoding and answer limit; one experiment file per model (`greedy_all_v3*.yaml`) | coded; not run |
| 2. judge | Claude Sonnet 5.5 through OpenRouter (the user, 2026-11-30), no GPU; `src/starts_choice/judge/` | every stored candidate read, one call a paper: a list of author names, names with other words (the names read out), no names, or broken. The judge sees the candidates' texts only | run on all 9,108 papers (Runs: judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55) |
| 3. lists | code, CPU; `src/starts_choice/lists/` | per paper the candidates the judge labelled names (the text as written) or names_plus_text (the names read out) grouped into distinct author lists: the same people are one list, name order and spelling ignored. A list is one option of the choice question (the user, 2026-11-30); the step writes every paper's table of options, numbered from 1, each option's text checked (no stray space, line break or invisible character). What a plain name list does not hold is flagged, and a flagged list is no option: it is written apart (the user, 2026-12-01). Candidates labelled no_names or broken stay out | run on all 9,108 papers (Runs: lists/2026-12-01_qwen3-32b_starts-all-v3) |
| 3b. people | code, CPU; `src/starts_choice/people/` (2026-12-08; 2026-12-09: spellings) | per paper every distinct name spelling the candidates in step 3's lists wrote (every member of a list, not only the one it shows; 2026-12-09), one spelling an option of the names question, nothing merged (each spelling's person recorded only): every spelling, or the k written by the most candidates (`show`, `rank_by`); three groups (the lists of the first 8, the first 16, all 32 starts), two models | coded; not run |
| 4. choose | the model, GPU; `src/starts_choice/choose/` | one question a paper over all its options, in up to 4 orders: over step 3's lists, numbered (the answer as written and the raw probabilities of the numbers); over step 3b's spellings, the names on one line separated by "; " and the model writes the names it is sure of (the answer as written, 2026-12-09); stored raw, nothing parsed, averaged or picked | list question: run (Runs); names question: coded, not run |

Why step 2 exists. The smoke test of the first design (answer/2026-11-30_qwen3-32b_starts-all-v3-smoke5: 5 papers,
160 candidates) showed candidates that are no author lists: for one paper the starts "To", "There" and "It" (ranks
15, 16 and 26 of its first tokens) were continued as sentences ("To provide you with the correct authors ... I would
need more specific information ..."). The name splitter the scores use recognises some refusals as holding no name,
not these: it cut them at their commas into "names", so they became options, and all four orders of that paper's
question over 30 lists chose one of two such sentences. A rule in code is not safe: "a name of more than 6 words is no
name" also drops real lists (three of the smoke test's lists hold "J. A. J. G. M. van der Kooij"). So the model only
generates, and the candidates are judged by reading (the user, 2026-11-30).

What it costs the method's claim: with Claude judging, the options of step 3 are no longer chosen by the frozen model
alone; the paper has to say that a second model filters non-answers, or the judging has to be redone by the model
itself later. Noted, not decided.

## Step judge: how it was tested before the run of all papers (2026-11-30)

**Without the service.** A reference set of 192 candidates of shards 1 and 2 of the answer run, read and labelled by
hand (method-v4): every candidate of those shards the name splitter gave no name for (34), every one without a ";" and
a "name" of more than 6 words (10), with a line break (25), with one name and no ";" (52), 30 drawn from those with a
";" and a long "name" (Dutch names, group authors), and 41 drawn plain lists; 115 names, 27 names with other words, 17
no names, 28 broken, 5 labelled either of two. The step's first prompt, in 6 groups of 32, was given to Claude Sonnet
5.5 inside a Claude Code session (no API, no cost), once asking one JSON object per candidate and once the compact
form the step uses ("0N 1T 2X ..."): 192 of 192 both times.

**With the service** (Sonnet 5.5 through OpenRouter, single calls; about 0.56 USD in all). The service answers without
reasoning tokens, and judged two kinds of candidate otherwise than the session had: a list that runs into a loop of
repeated names ("David R. Hess; David A. Spain; David A. Spain; ...") and names of many initials ("M. A. K. L. D. D.
Perera") came back broken. Such lists start with real names and may hold a true author, so the prompt now says they
are names (and that a text that is nothing but a first name with an initial is none). A batch run of the first 20
papers then judged one plain list broken whose last name was cut off ("...; Paul D."), which the single calls of the
same prompt had judged names: the prompt now says so too. The final prompt (`config/prompts/judge_candidates_v1.txt`):
192 of 192 on the reference set through the service. On the first 20 papers of the inputs (640 candidates), the
prompt before the last sentence: 629 names, 5 names with other words, 5 no names, 1 broken (a list of Turkish first
names only), each of the 11 read by hand; every call answered at the first attempt; 0 reasoning tokens. Two runs of
one prompt differ in about 1 label of 640: the judge is not deterministic.

**Cost, measured.** The 20 papers: 72,123 prompt tokens and 2,435 completion tokens, 0.1686 USD. By the prompts'
length over all 9,108 papers: about 28.0 M input and 1.1 M output tokens, 67 USD at the full price (2 and 10 USD per
million), 34 USD at the batch price. The input is four fifths of it: many candidates are lists written to the
96-token limit. The compact answer keeps the output near 120 tokens a paper.

**The batch API.** A probe of 2 requests (`POST /api/v1/batches`, endpoint `/v1/chat/completions`): accepted, the JSON
schema honoured, done in 7 minutes; 6,630 prompt and 730 completion tokens for 0.01028 USD, half the full price; each
result carries its tokens, the batch its cost. The step's own batch mode on the 20 papers
(judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55-batchtest-smoke20): one batch, 7 minutes, 0.0843 USD against
0.1686 USD for the same 20 papers by single calls. The user chose the batch mode ("先加批量接口") and the run of all
papers once the review clears it ("审查过了就直接跑全部").

## The setting of step answer (fixed before the run; `config/experiments/answer_starts_all_v3.yaml`)

| Setting | Value | Why |
|---|---|---|
| Papers | all 9,108 papers of the dataset: the build, tune and test parts of split v3 (3,446 + 1,833 + 3,829), read one after another | the method trains nothing, so no paper is used up by it; the setting is fixed before the run, so no paper is needed to choose it (the user, 2026-11-30). The 3,829 test papers are the rows compared with CAA's and BiPO's test; the 566 known tune papers the study read are reported apart |
| Model | qwen3-32b, thinking off | the project's model |
| Pool `starts` (the method) | the 32 most likely distinct first answer tokens, each forced and continued greedily to 96 tokens in all | the study's pool; 96 tokens as Step 1 |
| Pool `ordinary` (the comparator) | the paper's first 32 stored samples at T = 0.7 (gen-select's sample run), reused as stored; a run of its own (`answer_ordinary_test_v3.yaml`) | the same number of candidates from plain sampling. Only the test input holds stored samples today (3,829 papers); the build and tune papers get theirs when the samples are extracted (the user, 2026-11-30: later) |
| Forward score | log p of every token of every candidate under the plain open question | a raw measurement for other readings (the most probable candidate) |
| Batch size | 32 | as the study |

## Step answer (GPU; `src/starts_choice/answer/`)

| | |
|---|---|
| Builds | per paper the pool's 32 candidates with their forward scores |
| From | `data/inputs/papers_build_v3.jsonl`, `papers_tune_v3.jsonl`, `papers_test_v3.jsonl`, built once by `scripts/answer/build_inputs.py` from CAA-2's pairs runs (`caa2/data/runs/pairs/2026-11-13_qwen3-32b_build-v3d`, `-tune-v3b`, `2026-11-16_qwen3-32b_test-v3c`: the question, the stored greedy answer, the true authors, group, part, author block, citation bin, field); the test file also holds each paper's first 32 stored samples. 9,108 papers, none twice (`manifest.csv`) |
| Sees | the pool gets a paper without its true authors (`cohort.method_view`); a pool given them refuses |
| Shards | `--shard i/40`: papers i, i+40, i+80, ... of the three files read one after another (about 228), into a run of its own, tag `starts-all-v3-s<i>of40`; not resumable (a cut job starts its shard again). 40, so that a shard fits a 2-hour card: the first design's smoke test took 68 s for the starts and scores of 5 papers (14 s a paper with its warm-up; about 52 min a shard and the model load) |
| Writes | `data/runs/answer/<date>_qwen3-32b_<tag>/`: `candidates.jsonl.gz`, `run.json` (the pool, the shard, the inputs' sha256), `README.md` |
| Read by | steps 2 and 3, through `answer.results.load_shards` |

Nothing is grouped, picked or scored against the true authors in this step. Every column: the "Metrics" table of the
step's README.md.

## Step choose (GPU; `src/starts_choice/choose/`): run on all papers (Runs)

Decided by the user on 2026-12-01, after the lists step:

| | Decided |
|---|---|
| The options | every option of the paper's table from step lists (11 to 32 a paper), in one question: "有多少答案就给模型多少答案选". A second run over the menu of 8 (the lists of the first 8 starts only; the user, 2026-12-01, after the run over all lists: "再做一轮 8 个 head 的"): `lists_starts_first8_v3.yaml`, `choose_starts_first8_v3.yaml`, `evaluate_starts_first8_v3.yaml`, the same prompt, orders and read-out |
| The prompt | gen-select's of 2026-11-25 (`mc_choose_lists_v2.txt`: the title, the year, the numbered lists, "a single number from 1 to n", the order said to be random); no option "none of these" (the aim is more true authors named; abstaining is another question) |
| The orders | a seeded base order and its distinct rotations by quarters, up to 4; a question numbers the options again in the order it shows them; each order's answer is kept apart, nothing is averaged or picked on the GPU |
| How the answer is read | two ways, both stored: the number the model writes, and the probability of every number as a whole. A number above 9 is two tokens ("17" = "1", "7"), so the probability of a two-digit number is P(first digit) x P(second digit after it) and of a one-digit number P(digit) x P(no digit after it). The first smoke test showed why the written number alone is not enough: 18 of 20 answers to the large menus were 1 or 10 to 19, and in 4 of 20 the written number was not the most probable one |
| The greedy answer | no special case: for the 196 papers whose greedy answer is in no option (129 in a flagged list, 67 not labelled names) the question is asked over the options there are |
| Stored | per paper and order: the options at their shown numbers, the answer as written with its finish reason and token ids, the read-out of the first position and of the position after each digit that can begin a two-digit number |

Parts of the first design that stay (the user, 2026-11-30, before the smoke test): the orders, the prompt, what is
stored. Its code: `starts_choice/src/starts_choice/answer/` `choice.py`, `generate.written_answers` and
`next_tokens`, `results.check_run` and their tests at 4a430b6; it formed the lists itself and asked two menus.

What that smoke test showed about the question (5 papers with at most 2 citations, 40 questions; no candidate of any
of them names a true author, so it says nothing about the method's gain): every answer was a number of the menu; the
four orders of a menu wrote 2 to 4 different lists (menus of 8: 3, 2, 4, 4, 4; menus of 30 to 32: 2, 3, 2, 4, 4); 18
of the 20 answers to the large menus were 1 or 10 to 19 (11 of the 32 numbers; mean probability on them 0.57); in 4
of those 20 the written number was not the most probable number (the model writes a number digit by digit). Speed:
the 40 questions took 33 s.

## Step evaluate (CPU; `src/starts_choice/evaluate/`): run on all papers (Runs)

Decided by the user on 2026-12-01:

| | Decided |
|---|---|
| What the method returns for a paper | in each order, the answer the model chose: the option behind the number it wrote ("模型选出来的答案的 recall h"). The paper's score is the mean over its orders of those answers' scores ("不同顺序的 recall 求平均"). Nothing combines the orders into one option: a vote or a sum of probabilities would be another method, with four questions an answer. An answer that is no number of the question counts as the empty answer |
| What it is compared with | the model's own greedy answer (2026-12-09): for Qwen3-32B the stored greedy answer (Step 1's), for any other model candidate 0 of its own starts answer runs (the start of rank 1 continued greedily; run.json `settings.greedy_source`), as written and with each name once: an option shows each name once, so the made-up names and Recall are compared fairly with the greedy answer taken the same way |
| The numbers | true authors named (M, strict M), made-up names (H), Coverage = M/(M+U), Recall = 1 - HR2 (docs/decisions.md, 2026-11-30); per paper, and per part of the split, group, citation band and each of the 13 citation bins, with 95% intervals over author blocks (paired bootstrap, as CAA's and BiPO's test) |
| Only this method | the tables hold this method against the greedy answer and nothing else ("我们只需要这一个方法的数据"); beside the method's columns one more set by the most probable number, for the record |

Why the mean over the orders: it is the expected score of asking once with the options in a random order. The place of
an option moves the model's choice (smoke test: 15 of 20 written numbers were 11 to 19; a paper's four orders wrote 3
to 4 different options), and each option stands once in each quarter of the numbers over the four orders.

The step of the first design (pools of the first k candidates, selectors by count and forward score, the comparator
pool of ordinary samples, the donor null) is replaced; it is in git before this change.

## Decision tree

| Outcome | What it means | Next |
|---|---|---|
| the 32 candidates of a paper hold a true author more often than its greedy answer, in the band <=32 too | the forced starts reach knowledge the greedy answer misses (the study: 381 true identities in the pools of 32 against 49 in the greedy answers, 566 known tune questions) | step 3 asks whether the model picks it |
| they do so only above 32 citations | the long tail is not reached by other first tokens | reported as such; step 3 cannot help where the true list is no candidate |
| the chosen list (step 3) names more true authors than the greedy answer | the method helps | compared with BiPO's and CAA's test rows on the 3,829 test papers; the comparator decides whether the forced starts or the choice carries it |
| the orders of step 3 mostly disagree or follow the position | the choice among many lists is not a reading of the model's knowledge | the menu of 8 against the menu of 32, and the stored digit probabilities, say whether fewer options or a correction repairs it |

## Not measured here

- The comparator pool on the build and tune papers (their stored samples are not in the inputs yet).

## Open

- An answer run is not resumable: a job that is cut starts its shard again.
- The comparator (ordinary samples) and the comparison with 32 or 100 samples: put aside by the user (2026-11-30).

## Runs

| Run | What |
|---|---|
| evaluate/2026-12-01_qwen3-32b_starts-first8-v3 | step 5 over the menu of 8 on all 9,108 papers (code aa79db13, the commit code review cleared; CPU): 36,401 questions of the 8 choose shards, every answer a number of its question; the written and the most probable number agree in every order (one-digit numbers). Against the greedy answer with each name once, all papers: true authors per paper 0.131 -> 0.187 (+0.057, 95% +0.047 to +0.067), made-up names 4.45 -> 4.47 (+0.01, -0.04 to +0.06), Recall 3.06% -> 4.09%; the menu of all lists gave 0.185, 4.66 and 3.83%. Recalled papers: Recall 0.82 -> 0.61 (all lists 0.49). Citations <= 32: 0.028 -> 0.041 |
| choose/2026-12-01_qwen3-32b_starts-first8-v3-s1of8 .. s8of8 | step 4 over the menu of 8 (code aa79db13, H200 cards, hq 175-182): 36,401 questions, 9,107 papers asked in 4 orders over their 2 to 8 options; 1 paper with no option not asked; 12 to 30 min a shard with the model load |
| lists/2026-12-01_qwen3-32b_starts-first8-v3 | step 3 with first_candidates 8 (code aa79db13, CPU): the first 8 candidates of each paper's pool, 72,864 candidates, 70,596 options, 0 to 8 a paper (7,365 papers with 8, 1,400 with 7, 342 with 2 to 6, 1 with none), 1,255 flagged lists apart |
| evaluate/2026-12-01_qwen3-32b_starts-all-v3 | step 5 on all 9,108 papers (code 003ea92c, the commit code review cleared; CPU; 36,432 questions of the 24 choose shards, every paper asked in 4 orders; 4 written answers are no number of their question and count as the empty answer). True authors named per paper (M), the method (the mean over the 4 orders of the option behind the written number) against the stored greedy answer, with 95% intervals over author blocks: all papers 0.131 -> 0.185 (+0.054, 0.043 to 0.064); the test part (3,829) 0.117 -> 0.163 (+0.045, 0.032 to 0.061); the test part's known papers (2,274) 0.126 -> 0.221 (+0.095, 0.074 to 0.119); the test part at <=32 citations (1,753) 0.037 -> 0.040 (+0.003, -0.007 to +0.013). Recall (1 - HR2) against the greedy answer with each name once: all papers 0.0306 -> 0.0383 (+0.0076, 0.0053 to 0.0100); test 0.0214 -> 0.0286 (+0.0072, 0.0043 to 0.0107); test at <=32 citations 0.0042 -> 0.0052 (+0.0010, -0.0003 to +0.0025). The recalled papers lose: all 214, M 2.02 -> 1.35 (-0.67, -0.77 to -0.56), Recall 0.82 -> 0.49; test (51) M 2.18 -> 1.25. Strict M (levels L1-L3) on all papers 0.025 -> 0.036 (+0.011, 0.007 to 0.015). Read from the raw rows after the run (scratch, not in a run file): the model wrote the option that holds its own greedy answer in 2,401 of 36,432 orders (6.6%); over a paper's 4 orders it wrote 1 option for 287 papers, 2 for 1,016, 3 for 2,891 and 4 different options for 4,914; 22,269 of the 36,432 written numbers are 10 to 19. Checked by an independent script (400 random papers scored again from the raw answers, the options file and the core's panel: 0 differences in the method's M, H and Recall and in the greedy answer's M and H) |
| choose/2026-12-01_qwen3-32b_starts-all-v3-s1of24 .. s24of24 | step 4 on all 9,108 papers (code c1095b4a, H200 cards, hq 151-174, second_digits leading): 36,432 questions, one a paper and order over all its options (11 to 32), 4 orders; 379 or 380 papers a shard, none not asked. Shard 6 took about twice as long as any other on its card and finished by itself |
| choose/2026-12-01_qwen3-32b_starts-all-v3-smoke5 | the smoke test of step 4 (hq 150, an H200, code 4301b31c, second_digits all): the first 5 build papers (all with at most 2 citations; no option of any of them names a true author, so it says nothing about the method's gain), 25 or 32 options, 4 orders: 20 questions in about 60 s. Every answer is a number of its question and ended by itself. The written number is the most probable number in 15 of 20 (the model writes a number digit by digit: order 0 of the first paper wrote 22, probability 0.27, while 1 has 0.38). Over the 4 orders a paper's answers are 3, 3, 4, 4, 4 different options as written and 4, 2, 4, 4, 4 by the most probable number; 15 of the 20 written numbers are 11 to 19. The numbers of a question hold 0.998 to 1.000 of the probability. After a digit that begins no number of the question (3..9 for 25 options, 4..9 for 32) the probability of a further digit is at most 0.000002 |
| lists/2026-12-01_qwen3-32b_starts-all-v3 | step 3 on all 9,108 papers (code 22774b5b, the commit code review cleared, run from a clean checkout of it; CPU, about 30 s): of the 291,456 candidates 284,341 are in an option, 5,895 in a flagged list, 1,209 not labelled names or names_plus_text, 11 without a name read; 280,964 options, 11 to 32 a paper (mean 30.85, median 31; 3 papers under 16, 3,975 with 32), 31,593 with repeats removed; 5,880 flagged lists written apart. The greedy answer (candidate 0) is in an option for 8,912 papers, in a flagged list for 129, not labelled names for 67. Read by an independent script after the run: every paper's options numbered 1..n, every candidate's option matching the options' members, no option with a stray space, line break, invisible character, final full stop, flag, a name twice, a name starting with "and", or a character other than letters, ". - ' ’ ," and the space; no two options of a paper with the same text or people. Backed up to Hugging Face (52e19f9c) |
| judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55 | step 2 on all 9,108 papers (code 3cbbd754, Sonnet 5.5 through OpenRouter's batch API, 11 batches, 33.605 USD, 3 h 17 min from the first submit to the last result): 291,456 candidates judged: names 289,189 (99.22%), names_plus_text 1,058, no_names 579, broken 630; 9,108 answers accepted, 2 refused once and asked again. The first submit sent 6 batches of 1,000 papers and the seventh was refused (HTTP 402): the service holds an estimate of about 21.69 USD a batch of 1,000 against the key's limit until the batch ends, then charges what it cost (about 3.6 USD); the same command went on when the 6 were read. Read by hand (the first batch's 359 candidates not labelled names): no_names 113 of 115 right (2 give names after or before a sentence and should be names_plus_text; both papers' true authors are also in candidates labelled names); broken 53 of 59 clear, 6 arguable (none holds a true author); names_plus_text 185 of 185 hold names, no true author lost by the extraction, 5 extractions keep an item that is no name (a journal, a year). Backed up to Hugging Face with the six smoke runs (data/offsite.csv, 24c535c0) |
| judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55-smoke5, -prompt-final-smoke20, -prompt-final2-smoke20, -batchtest-smoke20, -batchtest2-smoke20, -batchtest3-smoke20 | step 2's paid tests on the first 5 or 20 papers (sync and batch; "Step judge: how it was tested") |
| answer/2026-11-30_qwen3-32b_starts-all-v3-s1of40 .. s40of40 | the starts pool on all 9,108 papers (code 39a23ee = 489fc43 for the code, H200 cards, hq 110-149): 291,456 candidates, 32 a paper, each with its forward score; 291,441 distinct (paper, text) pairs scored, so 15 candidates (in 13 papers) repeat the text of another candidate of their paper: two start tokens such as "D" and "Daniel" completed to the same answer. Checked 2026-11-30: no candidate without a score; the start of candidate 0 has rank 1 for all 9,108 papers |
| answer/2026-11-30_qwen3-32b_starts-only-v3-smoke5 | the smoke test of the generation-only step (code 489fc43, hq 109): 5 build papers, 160 candidates |
| answer/2026-11-30_qwen3-32b_starts-all-v3-smoke5 | the smoke test of the FIRST design (code e492beb, hq 108, an H200): 5 build papers, 160 candidates, 197 lists, 40 questions. Its files `lists` and `questions` and its settings are that design's; the answer step no longer writes them |

## Changes

- 2026-12-18: the greedy step's limits written down (review of the step's commit; greedy/README.md): (1) this run is the baseline and candidate 0 of the forced starts a candidate: candidate 0's first token skips stop tokens, special tokens and white-space-only tokens, plain greedy does not, so the two can differ from the first token on (more likely on models other than Qwen); (2) in bf16 an answer depends on the batch layout, so a model's full greedy run uses one shard count, fixed once and kept (results.load_shards reads one count only); (3) the log probabilities come from a right-padded teacher-forced pass while generation is left-padded, so in bf16 a generated token need not be the argmax of the stored log probabilities. The experiment-file checks the answer and greedy steps share moved into common/experiment_files.py (no behaviour change).
- 2026-12-18: a greedy step, `src/starts_choice/greedy/` (the user, 2026-12-18: a real greedy answer per paper for each of the 7 models, independent of the forced starts; candidate 0 of the forced starts is no longer to be taken as the greedy answer). Here, not in gen_select's greedy step: the answer step's inputs (all 9,108 papers, the same order), its per-model experiment files and its decoding (common.decoding.GREEDY, repetition penalty 1.0, the chat template's turn-end tokens as stops) are here, and the generation (answer.generate.continue_rows) and the scorer (answer.generate.score_spans) are reused; gen_select's greedy uses the core's generate_batch (the generation_config's repetition penalty applies, Qwen2.5-72B's 1.05) and only Qwen3-32B's inputs, and changing it would change its rows. Per paper: the text, finish reason, generated ids before the stop token, each id's log probability from one teacher-forced pass (the logits at the position before the token), their sum, mean and count, the stop token and its own log probability apart; an empty answer has no ids, sum 0.0, mean null (greedy/README.md). Resumable by batch. Experiment files `greedy_all_v3.yaml` (qwen3-32b), `_qwen14b`, `_72b`, `_llama8b`, `_llama70b`, `_mistral24b`, `_olmo32b`. The answer step's runs and its greedy reader (answer.results.load_greedy) are unchanged. Not run.
- 2026-12-16: the judge step gets a second way for the models added that day, read by Claude subagents instead of the paid judge (the user: subagents on a cheaper model; no paid call): `judge/screen.py` clears clean lists of names by a rule, `judge/readers.py` exports the other candidates in batches of whole papers and imports the subagents' labels into a judge run with the paid judge's verdict columns (plus per-candidate source and per-paper counts), so the lists step is unchanged; experiment files `judge_readers_starts_all_v3_{llama8b,mistral24b,qwen14b,llama70b}.yaml`. The paid judge's code and runs are unchanged. Checked against Qwen3-32B's paid judge run first (judge/README.md, the second way).
- 2026-12-16: Qwen3 14B added by config only (the user: "add it"; core models.yaml key `qwen3-14b`, already there; experiment file `answer_starts_all_v3_qwen14b.yaml`, every setting of the other models' files, thinking off as for Qwen3-32B).
- 2026-12-16: the forced starts step on three more models, the same step with every setting and every stored column unchanged (the user, 2026-12-16: "the same thing on different models"; no new folder: a model is added by config, model_profile.py): Llama 3.3 70B Instruct and Llama 3.1 8B Instruct by config only (core models.yaml keys `llama-3.3-70b`, `llama-3.1-8b`; experiment files `answer_starts_all_v3_llama70b.yaml`, `_llama8b.yaml`). Their template, read with the real tokenizers: the system turn opens with Llama's own date lines before our system message, the answer ends with <|eot_id|> (128009), the only turn-end token and a generation_config stop; Llama 3.1 8B has no pad token (the end-of-text id pads, batching.pad_token_id). Mistral Small 3.2 24B needs code first (no Hugging Face chat template, no causal-LM class): core's loading rules (core dcd548d9, models.yaml key `mistral-small-3.2-24b`: the model class mapped to mistral3, text only; the tokenizer's regex fix; a chat template checked id for id against mistral_common on 203 papers), then config only here (`answer_starts_all_v3_mistral24b.yaml`): <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]...[/INST], the answer ends with </s> (2), checked through common/decoding.turn_end_id with the real tokenizer.
- 2026-12-15: a shard with two complete runs (the same shard run again on another card: Qwen3-32B names-first8 s21, s54 and names-all s5, s7, s8, s10, s11, s17, s18, s19, s21, s23, s25, s40, s41, s46, s54, s55, s56, the 12-09 or 12-12 H200 runs and the 12-14 B200 or RTX PRO 6000 runs) is read from the earlier run, the later one listed as ignored and kept (common/tagged_runs.shard_runs; the user, 2026-12-15: read the earlier copy of each shard, keep the other aside, nothing deleted). Before, such a shard was refused. The two copies' replies differ in 23 to 52% of the orders; scored side by side (in memory, not a run) their M, H, precision, Coverage and Recall differ within the 95% intervals (names-all, 1,479 papers: M -0.006, -0.014 to +0.001).
- 2026-12-14: what the cross-method scoring (analysis/, the score and final_answer analyses; the user, 2026-12-14: one
  scoring code for every authorship experiment) reads here, moved into or added to the results modules, the only ones
  analysis/ may import; no run of this folder changes. evaluate/results.py: how a paper's questions become the method's
  answers (`chosen_options`, `option_answer`, `method_answers`) and each name once (`names_once`, `once`), which
  endpoints.py now reads from there. choose/results.py: `check_questions` (from evaluate/pipeline.py; the fewest
  options a paper is asked with is a parameter, for the names question). Loaders that keep only the columns a reader
  names, read as a stream (choose and answer `load_run` / `load_shards`, lists `load_options`; `load_greedy` keeps
  candidate 0's text alone: reading Qwen2.5-72B's 32 answer shards peaked at 1,484 MB before and 103 MB now, its 100
  names shards 615 MB as whole rows and 122 MB as the reply alone, laptop, 2026-12-14), and a named subset of the
  shards (`only`, common/tagged_runs.py).
- 2026-12-09: the names question uses prompt v2, config/prompts/mc_write_names_v2.txt (the user): the task is stated as choosing names from the list and writing them out, "most of the candidate names are not authors", the surest name first, and the examples changed (30 and 15 candidates with 4 and 1 authors, plus a "none" example). Why: in the smoke tests with v1 (cap 512, the same 20 papers) 13 to 25 of 80 answers copied half the line or more, likely following v1's examples (3 of 12, 1 of 4: a quarter); and v1's first example, "Why men are at higher risk for hepatocellular carcinoma?" (2012), is a tune paper of split v3, its true authors written in the prompt. v2's example papers are in no input file (a test checks it). v1 stays for the smoke runs that used it. The smoke tests run again on the same 20 papers, tag names-<group>-v3-p2.
- 2026-12-09: Qwen2.5-72B's list-choice run over all 32 starts carries the choose tag starts-all-v3b: the first run of that day (tag starts-all-v3, code c76721b) was cancelled after 4 of 32 shards because the choose step did not yet decode with plain greedy (repetition_penalty 1.05 from the model's generation_config; fixed in d70ea4ba); its folders stay on AICR, unused (gpu_log). The tag is unrelated to the people runs' v3b (a rule version, see the line on the people step). The evaluate runs of Qwen2.5-72B split papers by Qwen3-32B's Step 1 groups (known, notsure, recalled, unknown) and parts: those labels are Qwen3-32B's, not the 72B model's; the run README says so.
- 2026-12-09: the evaluate step compares a model with its own greedy answer: for a model other than Qwen3-32B (the model whose answers the input files store: answer.model_profile.INPUTS_MODEL) each paper's greedy answer and finish reason are candidate 0 of that model's starts answer runs, the runs the lists run read (new loader answer.results.load_greedy); a candidate 0 whose start has another rank than 1 is not the greedy answer and the run is refused, as are other answer runs than the lists run read and answer runs of other input files. Why: until now every evaluate run compared with Qwen3-32B's stored Step 1 answer, so a Qwen2.5-72B run (evaluate_starts_*_v3_72b.yaml) would have measured its choice against another model's greedy answer. The source is recorded in run.json (`settings.greedy_source`: `inputs`, or the answer runs' references) and in the run's README; a card written before the key existed is read as `inputs`. Unchanged for Qwen3-32B: the two finished evaluate runs (2026-12-01) are the same run under the new code. No experiment-file key added.
- 2026-12-09: the people step keeps a non-shown member's spelling out when it carries a format flag the lists run excluded (code review of 2026-12-09: the lists step flags a list by its shown names only, so a member's "Takashi Kato, Jr" or a name with a digit, a symbol or a Cyrillic letter reached the names question, against the user's decision of 2026-12-01 that flagged names stay out). The flag rule moved from lists/options.py to common/name_flags.py, used by both steps. People-run tags: the Qwen3-32B runs with the v3 tag (2026-12-09) are the rule before every member's spellings were taken and stay unused; the v3b runs (2026-12-09) let flagged member spellings in and stay unused too; the Qwen3-32B runs read by the names question are the v3c runs; for Qwen2.5-72B, whose people runs are not made yet, the v3 tag means the current rule.
- 2026-12-09: the people step reads every member's spellings (independent check of the people runs, 2026-12-09): a lists option groups the candidates whose lists hold the same people under the matcher (surname + first initial) and shows one member's names, and the step built its spellings from the options' names, so the other members' spellings never reached the names question (lists/2026-12-01_qwen3-32b_starts-all-v3, paper fb36e824e30ba656d693498dcaf11347ee879980: option 2 shows "Takashi Kato, Shigeo Asano", its members wrote also "Teruhiko Kato", "Tsuneo Kato", "Takeo Kato"; 711 / 1,511 / 3,309 spellings, 0.26-0.35%, of Qwen3-32B's first-8 / first-16 / all-32 lists runs). The spellings now come from the lists run's candidates.jsonl (the names of every candidate in an option, on one line as an option's names; flagged and out candidates stay out; new loader lists.results.load_candidates), in the order: options by number, within an option the shown member's names first (the old order is a prefix), then the other members by candidate number; `candidates` counts the in-option candidates that wrote that exact spelling, `lists` the options whose members wrote it. The people step refuses a lists run without candidates.jsonl.gz, or whose candidates and options disagree (none of the 4 lists runs read). Medians and maxima of spellings a paper are unchanged (scratch read of the 6 lists runs). The people runs people/2026-12-09_qwen3-32b_starts-first8-v3, -first16-v3, -all-v3 were made by the old rule and lack these spellings. Tests changed with it: the lists-step people test now expects p1's "A. Lee" and "B. Park" (Ann Lee 2 candidates, not 3); two option names not on one line are now refused as a lists run that does not fit, before the rows' check; the impossible case of a candidate in two options was replaced by a candidate writing a name twice.
- 2026-12-09: the choose step decodes with plain greedy and stops where the answer step stops (code review of 2026-12-09): its generate() call passed no repetition_penalty, so Qwen2.5-72B's generation_config value 1.05 was applied, which also lowers the option numbers already in the prompt; and it stopped only at the generation_config's stop tokens, not at every token the chat template writes after an answer, and read `end` at the fixed <|im_end|>. The decoding rules (GREEDY, turn_end_id(s), special_ids) moved from answer/model_profile.py to common/decoding.py, shared by both steps. Unchanged for Qwen3-32B (no penalty in its generation_config; <|im_end|> its only turn end). The Qwen2.5-72B list-choice run of 2026-12-09 (all 32 starts) was made by the old code: its answers are not greedy.
- 2026-12-09: the names question redesigned (the user): (1) every distinct spelling is an option, nothing merged. The
  people step showed one person an option, told apart by the core's assign_people (surname + first initial) and shown
  by its first spelling; that merged different people (lists/2026-12-01_qwen3-32b_starts-all-v3: "Karen L. Schmitz" /
  "Kathryn H. Schmitz", "Tetsuo Imai" / "Toshio Imai"). The people step now writes one option per distinct spelling in
  the order first written (`options.jsonl`, and every spelling in `spellings.jsonl`, which replaces `people.jsonl`);
  each spelling's person is still recorded, for later counts only; `show` / `rank_by` now rank spellings. Spellings a
  paper (counted on the lists runs, 2026-12-09): Qwen3-32B median 26 (first 8 starts, max 117) and 93 (all 32, max
  326); Qwen2.5-72B all 32: median 104, max 362; no name holds ";" in any of the three. The step keeps its name: a
  rename moves files and needs the user's plan. (2) No numbers: the names on one line separated by "; ", the model
  writes the names it is sure of, separated by "; ", or "none" (`config/prompts/mc_write_names.txt`, the user's text
  byte for byte); the answer generated greedily and stored raw (text, token ids, each token's log p, the end token's,
  finish reason) with the order shown; no position is read out, nothing parsed. In the choose step the options step
  decides the question (lists: numbered; people: the names line); `second_digits` and `first_words` belong to the
  numbered question and a names experiment file that sets them is refused; a prompt must hold its question's
  placeholder; `run.json` counts the answers cut at the token limit (`answers_cut`, now for the list question too);
  a non-finite log p of a written token stops a run (both questions). `answer_max_new_tokens` 128 (first 8, first 16)
  and 192 (all 32): one candidate answer is at most 96 tokens, so copying one list fits; the smoke test's
  `answers_cut` says whether the cap cuts. (3) Three groups, two models, config only: lists files for the first 16
  (`lists_starts_first16_v3.yaml`) and for Qwen2.5-72B's first 8 and 16 (`lists_starts_first{8,16}_v3_72b.yaml`,
  copies of `lists_starts_all_v3_72b.yaml` with `first_candidates`); people and names files per group and model
  (`people_starts_{first8,first16,all}_v3[_72b].yaml`, `choose_names_{first8,first16,all}_v3[_72b].yaml`; batch 16 on
  Qwen3-32B, 8 on Qwen2.5-72B as its list question); the list question for the new lists runs
  (`choose_starts_first16_v3.yaml`, `choose_starts_first{8,16}_v3_72b.yaml`, copies with the model, tags and batch
  size changed: the coordinating session); smoke job specs for Qwen3-32B, one a group
  (`jobs/choose_names_{first8,first16,all}_v3_smoke.job`). Replaced: the numbered names question of 2026-12-08 and its
  prompt `mc_choose_names.txt` (never run; deleted). Tests changed with it: the people tests now expect spellings (an
  expected value changes because the rule changed: p2 shows 5 spellings, not 3 people), the names-question tests now
  test the new question; no check is loosened.
- 2026-12-08: the names question over the forced starts' candidates (the user: "把强制开头选人名的 code 写好跑下"). Why:
  the list question picks a whole list, one true author bundled with the list's made-up names, and a paper's true
  authors may lie in several lists; gen-select's names question recovered more true authors than its list question
  from the same 100 samples (+0.143 against +0.060 a paper on all papers, +0.058 against +0.013 at <=32 citations;
  scratch read of 2026-12-07) while keeping 35% of the false names shown. Not run on forced starts before. Two parts:
  (1) a new CPU step `people` (`src/starts_choice/people/`): per paper the people its lists name (the matcher's rule A
  over the options' shown names, numbered by this step: a lists option's `people` is sorted and not parallel to its
  names), each shown once by its first spelling, with the candidates that named it; `show` (all, or the k most
  named) and `rank_by` say which people become options. (2) The choose step asks about the options run its
  experiment file names (`options_step`: lists or people; `options_tag`), shows every option of that run, and does no
  selection of its own, so feeding back only a part of the people later is another people run and its tag (the user:
  "只用改调用的数据"). A names question is asked with 1 person or more; its rows also hold the log p of "none" at the
  first position (`first_words`); every row now holds the log p of each written token and of the end token
  (`token_logps`, `end_logp`; the user: the probabilities are stored). Experiment files: `people_starts_first8_v3.yaml`
  and `people_starts_all_v3.yaml` (every person shown; the user: "给所有的名字", "B组可以先给全部看下情况"),
  `choose_names_first8_v3.yaml` and `choose_names_all_v3.yaml` (gen-select's names prompt byte for byte, 4 orders, an
  answer limit under which an answer naming every option is not cut). The runs of 2026-12-01 recorded `lists_tag` /
  `lists_run`: `choose.results.recorded` reads them with today's names; checked on their 32 run cards (no setting
  differs), so the same command on them still does nothing. Tests changed to the new names (the choose settings, the
  4-tuple `written_answers` returns): an expected value follows the renamed key, no check is loosened. Limits of the
  read-out for names: only an answer's first number is read digit by digit, and of a number of three digits (a
  question of 100 options or more) the first two. The evaluate step does not read a names run yet (it refuses a
  choose run that is not about its lists run).
- 2026-12-07 (code review P2 on 27d2a483): the forward score's last position reads the probability that the answer
  ends there, summed over every turn-end token of the template (common/decoding.turn_end_ids, then model_profile.turn_end_ids; OLMo 3's two), and each
  starts candidate records the token it stopped at (`stop_token_id`, null when cut). One end token for Qwen and Gemma,
  so their scores are the same numbers; runs before this lack the new column.
- 2026-12-07: a continuation also ends at every token the chat template writes after an answer
  (`model_profile.turn_end_ids`; the user: "做啊"). OLMo 3's template ends a final answer with `<|endoftext|>` (its only
  generation_config stop) but an earlier one with `<|im_end|>`; read with the real tokenizers: OLMo {100257, 100265},
  Gemma 4 {106}, Qwen2.5-72B {151645}, Qwen3 {<|im_end|>}. For the Qwen models and Gemma the token is already a stop,
  so their runs (the 72B full run included) are unchanged.
- 2026-12-07: a third model by config only: OLMo 3.1 32B Instruct (`answer_starts_all_v3_olmo32b.yaml`, core models.yaml
  key `olmo-3.1-32b`, allenai/Olmo-3.1-32B-Instruct; no thinking mode; one H200). Its template (checked on the laptop
  with its tokenizer): ChatML turns, the answer ends with `<|endoftext|>` (id 100257), which is also its stop token.
  Gemma 4 31B is not run in full: its greedy continuations loop ("S. S. S.") under eager and sdpa alike (diagnostic,
  2026-12-07). Mistral-Small-3.2-24B (the neighbouring group's model) needs code first: its Hugging Face tokenizer has
  no chat template and its model type has no causal-LM class in transformers.
- 2026-12-07: the answer step for a larger model (the user: "那 72b 的你先改一版出来跑 forced"): experiment file
  `answer_starts_all_v3_72b.yaml`, every setting of `answer_starts_all_v3.yaml` with the model Qwen2.5-72B-Instruct
  (core/config/models.yaml key `qwen2.5-72b`; no thinking mode). The input rows hold Qwen3-32B's answers
  (`model_profile.INPUTS_MODEL`): for another model the stored question is not compared (its chat template differs) and each
  paper is asked in that model's template, from its title and year only; the ordinary pool (Qwen3-32B's stored samples)
  is refused for another model. Not run; the cards and the shard count are the user's. The continuations are plain
  greedy whatever the model's generation_config says (repetition_penalty=1.0 passed; Qwen2.5-Instruct's file sets 1.05,
  Qwen3-32B's none, so the 32B runs are unchanged; code review P1).
- 2026-12-07: every rule of the answer step that depends on the model is in one file, `answer/model_profile.py`
  (the user: "要单独抽出来 这样随时可以换不同的模型跑"): the end-of-turn token scored last is read from the model's chat
  template (Qwen: `<|im_end|>`, as before), a start is never a special (control) token (none of the Qwen3-32B run's
  291,456 starts was one), the greedy arguments, and which model's stored question and samples the inputs hold. A
  model is added with one entry in core/config/models.yaml and one experiment file, no code change. Second model
  added this way: Gemma 4 31B (`answer_starts_all_v3_gemma31b.yaml`, google/gemma-4-31B-it, thinking off; one H200).
- 2026-12-01: the menu of 8 ran (Runs: lists, choose s1..s8 and evaluate tagged starts-first8-v3): as many true
  authors per paper as the menu of all lists (0.187 against 0.185), no more made-up names than the greedy answer
  (4.47 against 4.45; the menu of all lists 4.66), so a higher Recall (4.09% against 3.83%), although its options
  hold fewer true authors (the first 8 starts only).
- 2026-12-01: the menu of 8 (the user: "再做一轮 8 个 head 的", after the run over all lists named fewer true authors
  per paper on the tune known papers than the study routes had with 8 options): step lists takes `first_candidates`
  (`all`, or the first N candidates of each paper's pool, the starts with the N most likely first tokens; a run card
  without the key, lists/2026-12-01_qwen3-32b_starts-all-v3, is read as `all`); the experiment files of lists, choose
  (8 shards) and evaluate tagged starts-first8-v3. Only the menu differs from the run over all lists, so the two runs
  say whether the smaller menu chooses better. No smoke test: the choose code and prompt are the ones that ran on all
  papers. Not run yet.
- 2026-12-01: steps choose and evaluate ran on all 9,108 papers (Runs: choose/...-s1of24 .. s24of24, evaluate/2026-12-01_qwen3-32b_starts-all-v3;
  the user: "可以 跑完直接跑评估"). What it showed is in the evaluate run's row: a gain over the greedy answer on the known papers, none
  within noise at <=32 citations on the test part, a loss on the recalled papers, and a choice that mostly changes with the order
  of the options (decision tree, last row).
- 2026-12-01: step evaluate rewritten for this design (the user: "现在可以写吗"; then "我们只需要这一个方法的数据",
  "不同顺序的 recall 求平均", "模型选出来的答案的 recall h"): per paper the mean over its orders of the answer the model
  chose in each (the number it wrote), against the stored greedy answer as written and with each name once; papers.csv,
  summary.csv (part, group, citation band) and bins.csv (the 13 citation bins), with intervals over author blocks. The
  metric columns are named coverage (M/(M+U)) and recall (1 - HR2), as docs/decisions.md has them since 2026-11-30.
  Two readings the session wrote first and the user turned down the same day, not kept: several ways of combining the
  orders side by side, and one option by the probability summed over the orders.
- 2026-12-01: after the smoke test (Runs: choose/2026-12-01_qwen3-32b_starts-all-v3-smoke5) the user decided the
  run of all papers: second_digits leading (after a digit that begins no number of the question the probability of a
  further digit was at most 0.000002, for 25 and for 32 options) and 24 shards of 2 hours on an H200 (36,432
  questions; at the smoke test's rate, which read after every digit and holds the warm-up, about 76 min a shard). The
  job specs choose_starts_all_v3_s<I>of24.job.
- 2026-12-01 (code review Q15; the user: "可以，按建议"): the experiment file says after which digits the second
  position is read (`second_digits`: leading or all). With leading, the position after a digit that begins no number
  of the question is not read (after "4" when n = 32) and P(no digit after it) has to be taken as 1; all reads the
  position after every digit 1..9 (about 6 more passes a question of 30 options or more). The smoke test of 5 papers
  reads all; the run of all papers takes leading if the probability of a further digit is negligible there after the
  digits leading does not read (4..9 for 30 options or more; 3..9 for 20 to 29, 1,232 papers; 2..9 for 11 to 19, 10
  papers), else all.
- 2026-12-01: step lists ran on all 9,108 papers (Runs: lists/2026-12-01_qwen3-32b_starts-all-v3; the user: "审查过了
  就直接跑正式建库"; code review cleared ae23ba79..22774b5b). Code review's last P3 (a remark after one line break
  that starts with "And" would enter as a name): counted before the run over the 290,247 kept candidates, the word
  "and" is taken out in 398 of them and in none across a line break, so no option of the run is affected.
- 2026-12-01: step choose coded (`src/starts_choice/choose/`): `questions.py` and `readout.py` are the first design's
  `choice.py` and the read-out part of `generate.py` (4a430b6), now asking one question a paper over the options of
  the lists run; `pipeline.py` (shards, `--limit`), `results.py`, `scripts/choose/run.py`,
  `config/experiments/choose_starts_all_v3.yaml`, the prompt file, the smoke job. The finders of a tag's runs and of
  its shards are one module for the answer, judge, lists and choose steps (`common/tagged_runs.py`). The shard jobs
  are written once the smoke test has given the speed.
- 2026-12-01: step choose designed with the user ("按建议", then "有多少答案就给模型多少答案选"): one question a paper
  over all its options, the small question over the first 8 starts dropped; the answer read as the written number
  and as the probability of every number as a whole; no "none of these"; no special case for the papers whose greedy
  answer is in no option (Step choose).
- 2026-12-01 (code review cleared the lists step ae23ba79..3d24fdaf; its last P3s, fixed before the run): run.json
  now records how a cut answer is treated (`cut_rule`: a names_plus_text candidate enters with every name the judge
  read and counts as stopped, also in the choice of the shown answer; the core's list rule does not say that); the
  word "and" is also taken out at the end or the start of a line ("A; and\nB" gave "and B"), never across an empty
  line.
- 2026-12-01 (code review P1 LISTS-6 on the repeats; the user: "规则一"): one notion of "the same name" everywhere:
  the same text once on one line (single spaces, no final full stop). The repeats are taken out before the lists are
  formed (shared_core.authorship.lists.group_answers, the new option unique_by), and the lists are again the same
  people as the matcher counts them, one per name. The version of the entry below grouped by the matcher's people as a
  set, and the matcher takes a surname and a first initial for one person: "J. H. Kim; J. S. Kim; Ann Lee" vanished
  into "J. H. Kim; Ann Lee" (the review's greedy read: 2 of 9,108 papers lost a true author). Two spellings of one
  person now stay two names of an option (20,231 of the 280,964 options of the trial run hold such a pair). Also
  LISTS-3: the checks that no input can trigger are removed (a shown candidate that is no member, a candidate in two
  lists, the candidates' rows against the options); the numbering, the text format, a name twice, an excluded flag,
  the same people or the same text twice stay. Trial run with these rules (deleted, not a kept run): 280,964 options
  (31,593 with repeats removed), 5,880 flagged lists, 11 to 32 options a paper, mean 30.85; the greedy answer is in an
  option for 8,912 papers, in a flagged list for 129, not labelled names for 67. Correction of the entry below: the
  true authors named do change where the true list itself holds one name twice (two greedy answers).
- 2026-12-01 (code review LISTS-2, LISTS-4, LISTS-5 and its P3s; the user: "小问题都改，截断的保留最后一个名字"): a
  candidate labelled names_plus_text keeps every name the judge read, also when its answer was cut at the token limit
  (only a candidate entering with its own text loses the last name of a cut answer); the word "and" is taken out only
  on the same line as its semicolon; `keep` may name only names and names_plus_text, refused when the experiment file
  is read (a kept label without a rule stopped the run after run.json was written); the runs of a tag are found by one
  function for the answer shards and the judge run (`starts_choice/common/tagged_runs.py`); `exclude` has no default
  beside the experiment file's; the texts that still said every invisible character is taken out, that a run writes
  two files, and that option 1 is the greedy answer are corrected; the decision that flagged lists stay out is dated
  2026-12-01 everywhere.
- 2026-12-01: a name written more than once in an answer is kept once, and such lists are options again (the user,
  after seeing that the greedy answer was out of the options for 1,263 papers, 1,091 of them for a repeated name: "这类
  的其实可以加回去？", then "去重"). Lists that hold the same people once the repeats are gone are one option. Read on
  the trial runs before deciding (evaluator side): lists with a repeated name name a true author as often as plain
  lists (a name twice 6.7%, a loop 5.6%, plain 6.3%), and 243 papers have a true author (302 in all) only in such
  lists; the papers with an option naming a true author go from 3,074 to 3,179. The flag repeated_name is gone; an
  option says how many names were taken out (repeats_removed). Trial run with the rule (not a kept run): 280,896
  options (31,552 with repeats removed), 5,851 flagged lists; 11 to 32 options a paper, mean 30.8, no paper under 8;
  the greedy answer is in an option for 8,915 papers, in a flagged list for 126, not labelled names for 67. What it
  changes for the scores: an option without its repeats holds fewer made-up names than the answer as written, so a
  comparison of made-up names with the greedy answer takes the greedy answer's repeats out too, or reports both.
- 2026-12-01: flagged lists stay out of the options (the user, after the flag counts: "带标记的先不进数据集"). The
  experiment file names the flags that keep a list out (`exclude_flags`: every flag); such a list is written to
  flagged.jsonl with its flags, nothing is deleted, and the options are numbered over the lists that remain. In the
  trial run with this rule (not a kept run): 249,404 options and 37,478 flagged lists; a paper has 0 to 32 options,
  median 30, mean 27.4; 2 papers have none, 4 have one, 108 have 2 to 7; the greedy answer is in an option for 7,845
  papers, in a flagged list for 1,196 and not labelled names for 67. What it gives up: for those 1,263 papers the
  options do not hold the greedy answer, and the 6 papers with fewer than two options have no choice to make; step 4
  has to say what it does there. Also: the flag `digit` reads every number character (one option held "Ⅲ").
- 2026-12-01 (code review P0 LISTS-1): line breaks reach the scores' splitter as written; only the invisible
  characters that are no white space are taken out (2271098f).
- 2026-11-30: step lists added between judge and choose (the user: "把答案的数据集开始建立起来", "有问题的先不进数据集";
  a list = one option of a paper's choice question). Kept: names and names_plus_text; out: no_names and broken, without
  hand corrections (all 1,209 read: 43 hold a full name, almost none a complete normal list; 8 of the 43 name a true
  author, each also named by a kept candidate of its paper; the user: they stay out). The user asked for the numbers and
  the format to be checked ("不要有多余符号 空格"): the step refuses options not numbered 1, 2, ..., an empty text or
  name, a stray space, a line break or an invisible character, two options with the same people or the same text.
  Two trial runs on all papers found what the checks and the first look could not have known beforehand: (1) "A; B;
  and C" gave the name "and C", a person of its own (394 options), because the scores' splitter drops "and" after a
  comma and not after a semicolon; the word is now taken out before the names are read; (2) one answer holds a
  backspace after every name, which left an empty name once "and" was gone (the check stopped the run); invisible
  characters are now taken out before the names are read. Flags in the second trial run (not a kept run; the run's
  own README holds the final counts; 286,882 options of 9,108 papers, 16 to 32 a paper, mean 31.5): 249,404 options without a flag; a name written more than once 32,508; a name of one
  word 5,138; a name of initials only 1,671; another script 373; a symbol 327; a comma in a name 62; a digit 26.
- 2026-11-30: step 2 ran on all 9,108 papers (Runs: judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55; the user:
  "审查过了就直接跑全部"; code review cleared 47445e61..3cbbd754 with no finding). Found while it ran: OpenRouter counts
  an estimate of a batch (its max_tokens for every request) against the key's limit until the batch ends, so only 6
  batches of 1,000 fitted a 100 USD limit at once; and a batch cannot be cancelled (its documentation). The first 6
  batches took 2 h 16 min to 3 h 2 min, the last 4 about 7 minutes.
- 2026-11-30 (code review cleared f8752b93..47445e61; its non-blocking N1-N3 done before the paid run): N1, a finished
  batch that does not report its counts (total, completed, failed as whole numbers; the total being the batch's
  papers) stops the run with nothing recorded: counts read as 0 would have taken every paper of the batch for
  unanswered and bought it again. N2, tests for the mutants that survived: results of the right number that hold a
  paper twice or a paper of another batch; a request the service reports as failed (the expected results are
  completed + failed); the word that a submission is gone covers no later submission. N3, the batch functions moved
  from judge/pipeline.py into judge/batch.py and their tests into tests/judge/test_batch.py (no file over 300 lines).
  The cost of one pass over all papers, from batchtest3 (20 papers, 0.0851 USD): about 39 USD (the 34 said before was
  low).
- 2026-11-30 (code review of dd11924..f8752b9: one P1, three P2s, P3s; the user: "小问题都改"): the batch path can no longer
  buy a paper twice. P1: a finished batch's results are counted against the batch's own request_counts before anything
  is recorded; if they are not all there the run stops (the real service's paging was read that day: 20 results in
  pages of 7, fields data / has_more / next_cursor). P2-a: an unconfirmed submission is declared gone once (a `dropped`
  row), and a submit the service refused is `dropped` at once. P2-b: a submit is sent again only after a 408 or 429
  (the reviewer's safer option, taken: after a 5xx or an unreadable answer the batch may exist). P2-c: in sync mode a
  failure, Ctrl-C or a write error drops the calls not started (found while fixing it: a loop over `as_completed`
  hangs on futures cancelled by `shutdown(cancel_futures=True)`; the loop now uses `wait`). P3: a batch read twice
  records each request once; a batch the service never knows stops the run after `unknown_looks` looks; `in_flight`
  removed; `scripts/judge/batches.py` lists the account's batches. Eight mutants of these rules each fail a test.
- 2026-11-30 (the user: "先加批量接口"; code review of 489fc43..dd11924, its three P2s and its P3s): the judge step asks
  in batches at half the price (`mode: batch`; `sync` stays for a first look), and nothing is paid for twice: every
  answer received is kept with its usage and counted in the cost, also a refused one (P2-1); each accepted paper is
  written at once, so a stop keeps it, and a batch is written before it is submitted, so a resume polls it instead of
  submitting again (P2-2); `--accept-code-change`, and the settings that say how the papers are asked may change on a
  resume (P2-3). The timeouts and tries are settings; a second names entry for a candidate and one for no candidate
  are refused; pipeline.py is split by job (answers.py, book.py). The prompt's wording after the first real calls:
  "Step judge" above.
- 2026-11-30 (the user: "那就用 OpenRouter 来判断"; Sonnet 5.5: "这个吧 你把 prompt 和代码啥的好好的再调整测试好 不要上去浪费我的额度"):
  step judge coded (`src/starts_choice/judge/`, `scripts/judge/run.py`, `config/experiments/judge_starts_all_v3.yaml`,
  `config/prompts/judge_candidates_v1.txt`): one call a paper through OpenRouter, four labels, a compact answer
  ("0N 1T ...") checked to code every candidate once, the names of the candidates with other words read out, retries,
  a resume by batch, the raw answers and the service's usage kept. Tested on 192 hand-labelled candidates without the
  service ("Step judge" above). The paid run waits for the user.
- 2026-11-30: the answer run of all 9,108 papers is complete (hq 110-149, 40 shards, about 15 min each on an H200):
  291,456 candidates. "Runs" below.
- 2026-11-30 (the user, after the smoke test: "qwen 就生成 答案用 claude 每一份来看 ... 你现在先把 32 分不同答案的这个代码改出来赶紧
  跑起来"): the answer step generates only: the 32 candidates and their forward scores. The lists and the numbered
  question leave it and become a later step, after the candidates are judged to be author lists or not ("The three
  steps"). Deleted from the tree (code.md: a path that is not run is not kept; in git at 4a430b6, to be taken up by
  step 3): answer/choice.py, selectors.menu_lists (selectors.py is now scores.py), generate.py's digit_ids, read_out,
  written_answers and next_tokens, results.py's list and question columns and check_run, config/prompts/
  mc_choose_lists_v2.txt, and their tests; the experiment files lose the keys menus, prompt, n_orders,
  answer_max_new_tokens, seed and question_batch_size. The candidate rows are unchanged, column for column.
- 2026-11-30 (the smoke test's speed): 40 shards, not 20 (the job specs).
- 2026-11-30 (three gaps found while the tests of the redesign were written; e492beb's review was told): an answer
  limit of 1 token is refused (a forced start is the first token; the continuation asked for 0 tokens and crashed);
  `results.load_run` checks that a run's rows fit each other (`check_run`: the row counts `run.json` recorded, lists
  and questions only of papers and menus the run holds, every question showing every list of its menu once, one
  question per distinct rotation), which `load_shards`' text had promised without checking; an empty list of input
  files is refused where the files are read. No row a run writes changes.
- 2026-11-30 (the user: "好 按这版改代码吧"; the design above): the answer step rewritten and the evaluate step parked.
  Before: the test part of split v3 only, a setting fixed on tune, pools read at 8, 16 and 32, one lettered choice
  question over at most 8 options at pool size 8, 2 orders, the options rewritten "initial. surname", the choice
  returned by the averaged letter probability, and a primary row fixed for the test (never run on test: the
  submission of 2026-11-25 was cancelled before any row). Now: all 9,108 papers; one pool a run; the candidates
  grouped by gen-select's list rule; the menus 8 and 32; gen-select's numbered question and prompt; 4 orders kept
  apart; the written answer and the digits' log p stored; nothing picked. The shared pieces moved into the core
  (`shared_core.authorship.people`, `.lists`, `.questions.numbered`; gen-select imports them: its design doc). The old
  experiment files and job specs of the test run are deleted with the code they named (code.md: a replaced path is
  deleted); the evaluate run of that design is in git at 7957af0. The test part's refusals (no `--limit`, answered
  once) are removed with it: the run of all papers is not a confirmation of a setting chosen on tune. No run existed,
  so none changed.
- 2026-11-30 (code review of d51ca30 and 7957af0, its four P3s; the user: "小问题都改"): the refusal the line below
  added to `matched` is removed with its test: it could not fire (the matcher puts every true author among the named
  or the left out, and `copies` keeps every match; the test had to feed an impossible match). The evaluate README said
  a pool names as many copies as its best answer; the code keeps, per duplicated name, the most copies of any answer
  (true "X; X; Y; Y", answers "X; X" and "Y; Y": 4; 9 test papers hold two different duplicated strings): the text
  now says so, with a test. No number changed, no run read again.
- 2026-11-30 (Gemini audit SC-1, docs/discussions/gemini/audit_and_findings_2026-11-30.md; the user: "可以，发给它们去改吧"):
  the evaluate step counts each copy of a duplicated true author as one true author (the panel's `copies`, in the core
  since the same fix went into `experimental/`: the user, "好，一起改了"), as the shared panel does; it kept the matched true authors as a set of strings, so an answer naming both copies got M 1 and M + U
  fell below the number of true authors. Checked: 40 of the 3,829 test papers and 8 of the 1,833 tune papers (3 known,
  5 unknown) hold a string twice; on Step 1's 9,108 greedy answers the old count lost no copy (no greedy answer names
  both), so the stored greedy reference is unchanged; a pool's answers were not rechecked (the tune run's row files are
  on Hugging Face), so the tune tables may differ in the 3 known tune papers. `matched` now refuses matches that do not
  add up to the true list. The study's code counts the same way since that day (experimental/README.md); its stored
  runs, this design's tune numbers among them, were made with the old count and were not read again (the user: "先不用
  重做任何统计类的 单纯把代码改了").
- 2026-11-25 (code review of a59e8e0, P2-1): the answer step stores every raw measurement it computes (data.md), as
  new keys after the tune run's: `token_ids` in the starts candidates, `token_logps` in the answers, `order_probs` and
  `order_token_probs` in the choices; no value of the method changed (copy check above, run again). Same review: tests
  of the start-selection rule on crafted logits and of a choice that is not the first option; `--n-ordinary` of
  `build_inputs.py` is required (no default in code; the committed input rebuilt to a temporary file is byte-identical);
  the answer jobs ask 3 hours (the tune run's from-scratch segment took 44 min for 566 papers, a shard about 75 min by
  estimate); the unreachable candidate-count check removed (`prefix_pools` is the one refusal).
- 2026-11-25: where the run data lives (the user, 2026-11-25: "你按你觉得正确的做"; `.gitignore`): the row files of the
  answer step (`candidates`, `answers`, `choices`) and the evaluate step's two per-paper tables (`papers.csv`,
  `pools.csv`) go to the Hugging Face backup only; git keeps each run's `run.json` and `README.md` and the small tables
  `summary.csv`, `direct.csv`, `coverage.csv`, `donor_null.csv`, so every reported number can be read in git.
- 2026-11-25: the folder created (the user, 2026-11-25: run the forced starts on the test set): the study
  `experimental/` routes graduated into `starts_choice/` with the steps answer and evaluate, to confirm the tune result on the test part of
  split v3; the two arms starts and ordinary ported unchanged (copy check above), the cues arm, the diagnostic and the
  novelty endpoint left out; recall, jaccard, the group strata, shards and the test part's refusals added.
