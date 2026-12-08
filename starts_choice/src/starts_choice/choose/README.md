# choose: step 4 of starts_choice (GPU)

The model answers one numbered question a paper over the paper's options, **all of them in one question** (the user,
2026-12-01: "有多少答案就给模型多少答案选"). Two questions use this step; the experiment file names the run that gives
the options (`options_step`, `options_tag`) and the prompt:

| `options_step` | An option is | The model writes | Prompt |
|---|---|---|---|
| `lists` | one author list (the lists step; 11 to 32 a paper with all starts) | one number: which list is the paper's? | `mc_choose_lists_v2.txt` |
| `people` | one person (the people step; the user, 2026-12-08) | every number it takes for an author, separated by commas, or "none" | `mc_choose_names.txt` |

Which options a paper has is decided in the step that writes the options run, never here: this step shows every
option of the run it is given, so feeding back only a part of the people later means another people run and its tag
in the experiment file, with no change to this code (the user, 2026-12-08). The question is asked in up to 4 orders of
the options; every order's answer is stored as written, with the log probability of each token written and the raw
probabilities of the numbers. Nothing is parsed, averaged, voted or picked here: how the orders are read into one
answer is decided after the data (the user, 2026-11-30).

| File | What |
|---|---|
| `pipeline.py` | `run_choose`: the experiment file, the papers (title and year, no true author), the options run it asks about, the shards, the run record |
| `questions.py` | which papers are asked, the seeded orders, the prompt of a question, the rows of the answers |
| `readout.py` | the model calls: the answer as written with its tokens' log probabilities and the read-out of its first position, and the read-out after a first digit |
| `results.py` | the file, every column, the loaders of a run and of its shards, the run's README |

Reads: the input papers (`data/inputs/`), the one complete run tagged `options_tag` of the step `options_step`
(`lists.results` or `people.results`: `run_of_tag`, `load_options`), the prompt file (`config/prompts/`). Writes: `data/runs/choose/<date>_<model>_<tag>[-s<i>of<n>]/`
(`questions.jsonl.gz`, `run.json`, `README.md`).

    python starts_choice/scripts/choose/run.py --exp choose_starts_all_v3.yaml --limit 5        # the smoke test
    python starts_choice/scripts/choose/run.py --exp choose_starts_all_v3.yaml --shard I/N
    python starts_choice/scripts/choose/run.py --exp choose_names_first8_v3.yaml --limit 5      # the names question

## The question

- The prompt: gen-select's of 2026-11-25 (`mc_choose_lists_v2.txt`, byte for byte): the title, the year, the options
  as numbered lines, "a single number from 1 to n", the order said to be random. There is no option "none of these".
- The names prompt: gen-select's (`mc_choose_names.txt`, byte for byte): the title, the year, the names as numbered
  lines, "the numbers of the names you choose, separated by commas, or none".
- The options: every option of the paper's table (the options run's `options.jsonl`). The list question does not ask
  a paper with fewer than 2 options (none in the run on all papers: the fewest are 11); the names question asks a
  paper with 1 person or more (one person is still a yes-or-no question). No special case for the papers whose greedy
  answer is in no option.
- The orders: a base order seeded by the experiment's seed, the paper and the option's number
  (`shared_core.authorship.questions.numbered.shuffled`), and its rotations by quarters (`shifts`): each option
  stands once in each quarter of the numbers. A question numbers the options 1..n in the order it shows them; the row
  keeps which option stood behind each number (`shown`).

## How the answer is read (both ways stored)

- As written: the model's greedy answer, at most `answer_max_new_tokens` tokens, with its finish reason, the log
  probability of each token it wrote (`token_logps`) and of the end token after them (`end_logp`). The names
  question's runs set `answer_max_new_tokens` so that an answer naming every option is not cut.
- The names question also stores, at the first position, the log probability of "none" (`first_words`; `first.words`).
  Its numbers are read as below, with two limits: only the FIRST number of an answer is read this way (the later
  numbers were written after the earlier ones: `token_logps` has what the model gave them), and a question of 100
  options or more has three-digit numbers, of which the read-out gives the first two digits.
- As the probability of every number: a number above 9 is two tokens ("17" = "1", "7"), so the row holds the log
  probabilities of the digits at the first position (`first`) and at the position after a first digit (`second`).
  P(a two-digit number d e) = P(first = d) x P(second = e after d); P(the one-digit number d) = P(first = d) x P(no
  digit after d). Which digits the second position is read after is the experiment file's `second_digits`: `leading`
  (the digits that begin a two-digit number of the question: after "4" nothing is read when n = 32, so P(no digit
  after 4) is not known and has to be taken as 1) or `all` (every digit 1..9). The smoke test reads all; the run of
  all papers is decided on what it shows (the user, 2026-12-01). What would follow a second digit is read in neither. Why both: in the first smoke test 18 of 20
  answers to questions of 30 to 32 options were 1 or 10 to 19, and in 4 of 20 the written number was not the most
  probable one.

## Metrics

Nothing is measured against the true authors here. `run.json` counts the papers asked and not asked, the questions,
the prompt tokens and the second-position passes.

`questions.jsonl.gz`, one row per paper and order:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `order` | which of the paper's orders this is, from 0 |
| `shift` | the rotation of the paper's seeded base order: number i + 1 shows the base order's option (i + shift) mod n |
| `shown` | the options at the question's numbers 1..n: shown[x - 1] is the option number (options.jsonl of the run that gave the options: settings.options_run) behind the number x |
| `n_options` | n, the options shown: every option of the paper |
| `generated_text` | the model's answer as written (greedy), special tokens left out; not parsed |
| `finish_reason` | stop (the model ended the answer) or length (cut at answer_max_new_tokens) |
| `n_tokens` | tokens of the written answer, up to the end-of-turn token (not counted) |
| `token_ids` | the token ids of the written answer |
| `token_logps` | the log p of each token of token_ids at the place the model wrote it (greedy: the most likely token there), raw over the whole vocabulary; not in the runs of 2026-12-01 |
| `end_logp` | the log p of the end token the model wrote after the answer; null for an answer cut at answer_max_new_tokens; not in the runs of 2026-12-01 |
| `prompt_tokens` | tokens of the question's prompt |
| `first` | the read-out of the answer's first position {digits: the log p of the tokens 0..9 in that order, end: the log p of the end-of-turn token, top: the 5 most likely tokens, each {token_id, text, logp}}; raw log probabilities over the whole vocabulary, nothing renormalised; with the run's `first_words` also words: {word: the log p of the word's one token there} |
| `second` | per digit d that begins a two-digit number of the question (key 'd', 10 * d <= n): the same read-out of the position after the prompt followed by d; empty for a question of at most 9 options |

## Refusals

An experiment file with a key missing or unknown or a value out of range; no complete options run of the tag, or two;
an options run of other input files (their sha256) or other papers than the ones read here; a word of `first_words`
that is not one token in the model's tokenizer; a run folder holding other settings. A run card written before
2026-12-08 (`lists_tag`, `lists_run`) is read with today's names (`results.recorded`), so the same command on those
complete runs still does nothing.
