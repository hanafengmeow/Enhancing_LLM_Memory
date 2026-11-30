# answer: the GPU step of starts_choice

For each paper of the input files: one pool of candidate answers with their forward scores, the distinct author lists
of each menu (the pool's first k candidates), and per menu with two lists or more one numbered question in several
orders (docs/designdoc.md). The pool sees a paper without its true authors (`cohort.method_view`; a pool given the
gold part refuses). Nothing is parsed, picked or scored against the true authors here: every raw measurement the step
computes is stored (data.md), so the reading of the questions needs no new GPU run.

| Pool (one a run, `pool`) | What it holds |
|---|---|
| starts (the method) | the `n_candidates` most likely distinct first answer tokens of the open question, each forced and continued greedily; candidate 0 is the model's greedy answer |
| ordinary (the comparator) | the paper's first `n_candidates` stored samples (T = 0.7, gen-select's sample run), reused as stored |

| File | What |
|---|---|
| `pipeline.py` | `run_answer`: the experiment file, the input rows (or one shard of them), the pool, the lists, the questions, the run record |
| `cohort.py` | the input rows: how `scripts/answer/build_inputs.py` builds them, how one or several files are read, the gold-free view |
| `arms.py` | the two pools |
| `generate.py` | the model calls: greedy continuations, the most likely answer starts, the log probabilities of a given continuation, the written answer of a question and the read-out of a position |
| `selectors.py` | each candidate's forward score; the distinct lists of a menu (`shared_core.authorship.lists`: the same people are one list, name order and spelling ignored) |
| `choice.py` | the numbered question: the menu's lists in a seeded base order and its rotations (`shared_core.authorship.questions.numbered`), the prompt of `config/prompts/`, the answer as written and its read-out |
| `results.py` | the names, every column, the loaders of one run and of a set of shard runs, the run's README |

Reads: `data/inputs/<file>` for each file of the experiment's `papers`, one after another (`manifest.csv` gives their
sources). One row per paper: `paper_id`, `title`, `year`, `field`, `citation_bin`, `block_id`, `group`, `part`,
`question` (the open question in the chat template), `greedy_text` and `greedy_finish` (Step 1's stored greedy
answer), `ordinary_samples` (the first stored samples: `sample_index`, `text`, `finish_reason`, `n_tokens`; none in a
file built for the starts pool only) and, apart, `gold: {authors}`. And `config/prompts/<prompt>`.

Writes: `data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/` with `candidates.jsonl.gz`, `lists.jsonl.gz`,
`questions.jsonl.gz`, `run.json`, `README.md`. Read through `results.load_run` and `results.load_shards`.

## Worked example (one paper, the ordinary pool, 4 candidates)

The candidates are "Ann Lee; Bo Park", "A. Lee; B. Park", "Quin Wrong", "Ann Lee".

| Menu | Lists | Question |
|---|---|---|
| the first 2 | one: Ann Lee and Bo Park (candidates 0 and 1 name the same two people) | none: one list leaves nothing to choose |
| all 4 | three: Ann Lee + Bo Park (candidates 0, 1; shown "Ann Lee, Bo Park"), Quin Wrong (2), Ann Lee (3) | asked in `n_orders` rotations of a seeded order, e.g. "1: Quin Wrong / 2: Ann Lee / 3: Ann Lee, Bo Park", then the same order turned by one |

Each question's row holds what the model wrote (say "3") and the log p of every digit at the first position; with
ten lists or more also the log p of every digit after "1" (and after "2", "3" for twenty, thirty lists), so that the
probability of "17" is P(first = 1) x P(7 after 1) and that of the one-digit "1" is P(first = 1) x P(no digit after 1).

## Shards

`--shard i/n` answers papers i, i+n, i+2n, ... of the input files read one after another (counted from 1) into a run
of its own, tag `<tag>-s<i>of<n>`, complete by itself; its `run.json` records the shard (`settings.shard`) and the
inputs' sha256. Nothing merges the shards: `results.load_shards` reads them as one after checking them. A run is not
resumable: a job that was cut starts its shard again (the same day: the same folder; another day: a new folder, the
cut one stays `started` and is ignored by `load_shards`). `--limit N` takes the first N papers into the run
`<tag>-smokeN` (the smoke test).

## Metrics

`candidates.jsonl.gz`, one row per paper and candidate:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `pool` | the pool: starts (the method) or ordinary (the comparator) |
| `candidate` | the candidate's place in its pool, from 0 (starts: the start's place by probability; candidate 0 is the model's greedy answer when its start has rank 1, that is unless the most likely token is white space or a stop token; ordinary: the sample index) |
| `text` | the candidate answer (starts: the forced first token and its greedy continuation; ordinary: the stored sample as generated) |
| `finish_reason` | stop (the model ended the answer) or length (cut at max_new_tokens) |
| `prompt_tokens` | tokens of the prompt this candidate was generated from (starts: the question and the forced token) |
| `new_tokens` | tokens generated for it, the end-of-turn token counted when the answer stopped by itself (starts: the forced token counted) |
| `start` | starts only: the forced first token {token_id, text, logp, rank} (logp: its log probability after the question; rank: its place in the whole vocabulary, 1 = the most likely); null for ordinary |
| `sample_index` | ordinary only: the stored sample's index in gen-select's sample run; null for starts |
| `token_ids` | starts only: the token ids the text is decoded from, the forced token first, then the generated ones up to the end-of-turn token (not included); null for ordinary (the stored samples hold no ids) |
| `overhead_tokens` | tokens of the pool's shared pass per paper (starts: the question, read once for the first-token probabilities; ordinary: 0) |
| `forward_sum` | log p(the text + the end-of-turn token | the open question), summed over tokens |
| `forward_mean` | the same per token |
| `score_tokens` | tokens of that scoring pass: the question, the text and the end-of-turn token |
| `token_logps` | the log p of every scored token in order: the text's tokens, then the end-of-turn token (forward_sum is their sum) |

`lists.jsonl.gz`, one row per paper, menu and distinct list (a candidate without a name is in no list):

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `pool` | the pool |
| `k` | the menu: the pool's first k candidates (one of the experiment's menus) |
| `list_id` | the list's place among the menu's distinct lists, in the order first written, from 0 |
| `people` | the list's people, sorted: the people of the menu's candidates numbered in the order first written (shared_core.authorship.people); the same number twice = one person named twice |
| `members` | the candidates that wrote this list (their places in the pool): the same people, name order and spelling ignored |
| `shown` | the candidate the list is shown as: its most often written answer that stopped by itself (a tie: the earliest); when all were cut, the earliest |
| `shown_text` | that candidate's text, or, when all were cut, the earliest candidate's names joined by '; ' |
| `option` | the text a question shows for this list: the names of the shown answer on one line, joined by ', ' |

`questions.jsonl.gz`, one row per question asked (a menu with two lists or more, each of its orders):

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `pool` | the pool |
| `k` | the menu the question is about |
| `order` | which of the menu's orders this is, from 0 |
| `shift` | the rotation of the menu's seeded base order: number i + 1 shows the base order's option (i + shift) mod n |
| `shown` | the list ids at the numbers 1..n: shown[x - 1] is the list_id behind number x |
| `n_options` | n, the lists shown |
| `generated_text` | the model's answer as written (greedy), special tokens left out; not parsed |
| `finish_reason` | stop (the model ended the answer) or length (cut at answer_max_new_tokens) |
| `n_tokens` | tokens of the written answer, up to the end-of-turn token (not counted) |
| `token_ids` | the token ids of the written answer |
| `prompt_tokens` | tokens of the question's prompt |
| `first` | the read-out of the answer's first position {digits: the log p of the tokens 0..9 in that order; end: the log p of the end-of-turn token; top: the 5 most likely tokens, {token_id, text, logp}} |
| `second` | per digit d that begins a two-digit number of the menu (key 'd', 10 * d <= n): the same read-out of the position after the prompt followed by d; empty for a menu of at most 9 lists |

`run.json` (`written`): `papers`, `candidates`, `lists`, `questions` (rows written); `menus_asked` (menus with a
question); `pool_tokens` (the candidates' `prompt_tokens` + `new_tokens` plus the papers' `overhead_tokens`);
`forward_scorings` (distinct (paper, text) pairs scored); `question_prompt_tokens` (the questions' prompt tokens).
`settings`: the experiment's values, `prompt_sha256`, `papers_files` and `papers_sha256`, `people_rule` and
`list_rule` (the core's wording of the two grouping rules), `limit`, `shard`, `n_papers`.

## Refusals

An experiment file with a key missing or unknown, a pool that is not starts or ordinary, a menu larger than the pool,
a prompt file that does not exist, an answer limit below 2 tokens, no input file; an input row without a field, twice (in one file or in two), or without a true
author; a stored question that is not the open question this model's chat template gives for the paper; a paper with
fewer stored samples than `n_candidates`; a tokenizer in which a digit is not one token; non-finite log
probabilities; a run folder holding other settings. When a run is read back (`results.load_run`): a file with another
number of rows than `run.json` recorded, a list or question of a paper or menu the run does not hold, a list naming a
candidate outside its menu, a menu whose questions are not exactly the orders of its lists.
