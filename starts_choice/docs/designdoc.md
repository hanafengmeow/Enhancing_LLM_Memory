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
2. **The model's own choice.** Group the candidates that name the same people into one list. Show the distinct lists
   as the numbered options of one question and let the model write the number of the list it takes to be the paper's
   author list.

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

The design below replaces it (the user, 2026-11-30): every paper, all 32 starts in one question, gen-select's
grouping, numbered question and prompt, four orders kept apart, raw rows only.

## The setting (fixed before the run; `config/experiments/answer_starts_all_v3.yaml`)

| Setting | Value | Why |
|---|---|---|
| Papers | all 9,108 papers of the dataset: the build, tune and test parts of split v3 (3,446 + 1,833 + 3,829), read one after another | the method trains nothing, so no paper is used up by it; the setting is fixed before the run, so no paper is needed to choose it (the user, 2026-11-30). The 3,829 test papers are the rows compared with CAA's and BiPO's test; the 566 known tune papers the study read are reported apart |
| Model | qwen3-32b, thinking off | the project's model |
| Pool `starts` (the method) | the 32 most likely distinct first answer tokens, each forced and continued greedily to 96 tokens in all | the study's pool; 96 tokens as Step 1 |
| Pool `ordinary` (the comparator) | the paper's first 32 stored samples at T = 0.7 (gen-select's sample run), reused as stored; a run of its own (`answer_ordinary_test_v3.yaml`) | the same number of candidates from plain sampling. Only the test input holds stored samples today (3,829 papers); the build and tune papers get theirs when the samples are extracted (the user, 2026-11-30: later) |
| Lists | candidates that name the same people are one list: the order of the names and their spelling ignored (the prior work's matcher, levels 1-4), shown as the answer written most often that stopped by itself (`shared_core.authorship.lists`, gen-select's Step 2 rule; the user, 2026-10-28) | the scores ignore name order; two orders of one team would split the model's choice. What it gives up: which author stands first |
| Menus | two per pool: the lists of the first 8 candidates, and the lists of all 32 | 8 is the size the study measured; 32 is the design. One question over 32 cannot be read back as a question over 8 |
| Question | gen-select's prompt of 2026-11-25 (`config/prompts/mc_choose_lists_v2.txt`, byte for byte): the lists numbered 1..n, "a single number from 1 to n", the order said to be random, two examples whose answers are 3 and 4; one user message | one prompt for both experiments, so their results differ in the candidates only. With about 50 options the first prompt was answered "1" in 33.6% of 1,365 questions, this one in 23.1% (chance about 2%; observations/selection.md, choose-lists-prompt2) |
| Orders | 4 per menu: a seeded base order (seed 42, per paper, pool and menu) and its rotations by a quarter, a half and three quarters of the lists | a preference for a position is spread over four lists; each order's answer is kept apart |
| Read-out | per order: the answer as written (16 tokens at most), and the log p of every digit at the answer's first position and after each digit that begins a two-digit number | a number above 9 is two tokens; the stored digits give every number's probability without a new GPU run. Nothing is averaged or picked in the GPU step (the user, 2026-11-30: the four orders may disagree) |
| Forward score | log p of every token of every candidate under the plain open question | a raw measurement for other readings (the most probable candidate) |
| Batch sizes, seed | 32 (the starts and the scores), 16 (the questions); 42 | as the study and gen-select |

## Step answer (GPU; `src/starts_choice/answer/`)

| | |
|---|---|
| Builds | per paper the pool's 32 candidates with their forward scores; per menu its distinct lists; per menu with two lists or more, 4 written answers with their read-out |
| From | `data/inputs/papers_build_v3.jsonl`, `papers_tune_v3.jsonl`, `papers_test_v3.jsonl`, built once by `scripts/answer/build_inputs.py` from CAA-2's pairs runs (`caa2/data/runs/pairs/2026-11-13_qwen3-32b_build-v3d`, `-tune-v3b`, `2026-11-16_qwen3-32b_test-v3c`: the question, the stored greedy answer, the true authors, group, part, author block, citation bin, field); the test file also holds each paper's first 32 stored samples. 9,108 papers, none twice (`manifest.csv`) |
| Sees | the pool gets a paper without its true authors (`cohort.method_view`); a pool given them refuses |
| Shards | `--shard i/40`: papers i, i+40, i+80, ... of the three files read one after another (about 228), into a run of its own, tag `starts-all-v3-s<i>of40`; not resumable (a cut job starts its shard again). 40, so that a shard fits a 2-hour card at the smoke test's 20 s a paper (about 76 min and the model load) |
| Writes | `data/runs/answer/<date>_qwen3-32b_<tag>/`: `candidates`, `lists`, `questions` (`.jsonl.gz`), `run.json` (the pool, the shard, the inputs' and the prompt's sha256, the list and people rules), `README.md` |
| Read by | the evaluate step, through `answer.results.load_shards` |

Nothing is parsed, picked or scored against the true authors in this step. Every column: the "Metrics" table of the
step's README.md.

## Step evaluate (CPU; `src/starts_choice/evaluate/`): parked

Its run refuses (`pipeline.run_evaluate`). How the four written answers of a menu are read is decided after the first
look at the raw rows (the user, 2026-11-30). What stays for it, with its tests: one answer against the true authors
(M, strict M, H, names, recall = M / (M + U), jaccard = M / (M + U + H), each copy of a duplicated true author
counted), what a pool reaches, the donor null, the strata (group x citation band) and the paired author-block
intervals.

After the data (CPU), in this order: (1) how often the four orders of a menu write the same list, and how often an
answer is not a number of the menu; (2) the reading rule, decided on those tables; (3) the chosen list against the
true authors and against the greedy answer (the first candidate), per group (known, notsure, recalled, unknown) and
citation band (<=32, 33-512, >512), with a row for the 3,829 test papers and a row without the 566 known tune papers
the study read.

## Decision tree

| Outcome | What it means | Next |
|---|---|---|
| the chosen list names more true authors than the greedy answer, on the known papers and in the band <=32 | the method helps where the goal is | compared with BiPO's and CAA's test rows on the 3,829 test papers; the comparator decides whether the forced starts or the choice carries it |
| it does so only above 32 citations | the long tail is not reached by the model's own choice | reported as such; the pool's coverage in the band <=32 says whether the true list was among the candidates |
| the four orders mostly disagree or follow the position | the choice among many lists is not a reading of the model's knowledge | the menu of 8 against the menu of 32 says whether fewer options repair it |
| the recalled papers lose true authors | harm on papers the model already answers | reported beside the gain |

## Not measured here

- Options shown in the study's form ("initial. surname") against the names as written.
- More than 4 orders; other prompts.
- The comparator pool on the build and tune papers (their stored samples are not in the inputs yet).

## Open

- An answer run is not resumable: a job that is cut starts its shard again.
- The evaluate step's run (above).

## Runs

| Run | What |
|---|---|
| | |

## Changes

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
