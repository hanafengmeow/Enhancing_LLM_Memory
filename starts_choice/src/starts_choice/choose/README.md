# choose: step 4 of starts_choice (GPU)

The model answers one question a paper over the paper's options, **all of them in one question** (the user,
2026-12-01: "有多少答案就给模型多少答案选"). Two questions use this step; the experiment file names the run that gives
the options (`options_step`, `options_tag`) and the prompt, and the options step decides the question:

| `options_step` | An option is | Shown as | The model writes | Prompt |
|---|---|---|---|---|
| `lists` | one author list (the lists step; 11 to 32 a paper with all starts) | numbered lines "1: <list>" | one number: which list is the paper's? | `mc_choose_lists_v2.txt` |
| `people` | one name spelling (the people step: every distinct spelling, nothing merged; the user, 2026-12-09) | one line, the names separated by "; " | the names it is sure of, as written in the line, separated by "; ", or "none" | `mc_write_names.txt` |

The names question replaced the numbered names question of 2026-12-08 (one person an option, shown by its first
spelling, the model wrote numbers; never run): the people were merged by surname and first initial, which joined
different people ("Karen L. Schmitz" / "Kathryn H. Schmitz"), and numbers are not needed when the model can write the
names themselves (the user, 2026-12-09).

Worked example (a names question; made up). The paper's spellings in the order shown by order 0: "Karen L. Schmitz;
Tetsuo Imai; Kathryn H. Schmitz; Toshio Imai". The prompt ends "Candidate names: Karen L. Schmitz; Tetsuo Imai;
Kathryn H. Schmitz; Toshio Imai\nAnswer:"; the model writes, say, "Kathryn H. Schmitz; Tetsuo Imai". The row stores
that text, its token ids, each token's log p, the finish reason and `shown` = the spellings' option numbers in that
order. Which spellings it wrote is read later, on the CPU.

Which options a paper has is decided in the step that writes the options run, never here: this step shows every
option of the run it is given, so feeding back only a part of the people later means another people run and its tag
in the experiment file, with no change to this code (the user, 2026-12-08). The question is asked in up to 4 orders of
the options; every order's answer is stored as written, with the log probability of each token written and, for the
numbered question, the raw probabilities of the numbers. Nothing is parsed, averaged, voted or picked here: how the
orders are read into one answer is decided after the data (the user, 2026-11-30).

| File | What |
|---|---|
| `pipeline.py` | `run_choose`: the experiment file, the papers (title and year, no true author), the options run it asks about, the shards, the run record |
| `questions.py` | which papers are asked, the seeded orders, which experiment keys each question reads (`FORM_KEYS`) and where its prompt puts the options (`check_prompt`); the numbered question's prompt and rows (`ask`) |
| `names.py` | the names question: the names on one line separated by "; " (`names_text`, `names_prompt`) and its rows, the answer stored raw (`ask_names`) |
| `readout.py` | the model calls: the answer as written with its tokens' log probabilities and (numbered question) the read-out of its first position, and the read-out after a first digit |
| `results.py` | the file, every column, the loaders of a run and of its shards, the run's README |

Reads: the input papers (`data/inputs/`), the one complete run tagged `options_tag` of the step `options_step`
(`lists.results` or `people.results`: `run_of_tag`, `load_options`), the prompt file (`config/prompts/`). Writes: `data/runs/choose/<date>_<model>_<tag>[-s<i>of<n>]/`
(`questions.jsonl.gz`, `run.json`, `README.md`).

    python starts_choice/scripts/choose/run.py --exp choose_starts_all_v3.yaml --limit 5        # the smoke test
    python starts_choice/scripts/choose/run.py --exp choose_starts_all_v3.yaml --shard I/N
    python starts_choice/scripts/choose/run.py --exp choose_names_first8_v3.yaml --limit 5      # the names question

Experiment files. The list question: `choose_starts_first8_v3.yaml`, `choose_starts_first16_v3.yaml`,
`choose_starts_all_v3.yaml` (Qwen3-32B) and `choose_starts_first8_v3_72b.yaml`, `choose_starts_first16_v3_72b.yaml`,
`choose_starts_all_v3_72b.yaml` (Qwen2.5-72B). The names question: `choose_names_{first8,first16,all}_v3.yaml` and the
same three with `_72b`, each over the people run of its model and group (the spellings of the first 8, the first 16 or
all 32 starts). The model, the options' tags and the batch size are the only differences between models.

## The question

- The prompt: gen-select's of 2026-11-25 (`mc_choose_lists_v2.txt`, byte for byte): the title, the year, the options
  as numbered lines, "a single number from 1 to n", the order said to be random. There is no option "none of these".
- The names prompt (`mc_write_names_v2.txt` since 2026-12-09, the user's text, byte for byte; v1 `mc_write_names.txt` is kept for the smoke runs that used it; designdoc Changes): the title, the year, the
  candidate names on one line separated by "; " (`{names}`), "the names are in random order", write only the names
  you are sure of as written in the list, separated by "; ", the surest first, or "none". Three examples (v2; v1 had two). Each prompt holds its
  question's placeholder (`{options}` or `{names}`) and not the other's, else the experiment file is refused.
- The options: every option of the paper's table (the options run's `options.jsonl`). The list question does not ask
  a paper with fewer than 2 options (none in the run on all papers: the fewest are 11); the names question asks a
  paper with 1 spelling or more (one name is still a question: the name or "none"). No special case for the papers
  whose greedy answer is in no option. A name holding ";" is refused (the people step refuses it first).
- The orders: a base order seeded by the experiment's seed, the paper and the option's number
  (`shared_core.authorship.questions.numbered.shuffled`), and its rotations by quarters (`shifts`): each option
  stands once in each quarter of the numbers (of the line, for the names question). A numbered question numbers the
  options 1..n in the order it shows them; the row keeps which option stood at each place (`shown`).
- The keys each question reads: the numbered question also `second_digits` and `first_words` (below); the names
  question neither, and a names experiment file that sets them is refused.

## How the answer is read

- As written (both questions): the model's greedy answer, at most `answer_max_new_tokens` tokens, with its finish
  reason, the log probability of each token it wrote (`token_logps`) and of the end token after them (`end_logp`); a
  non-finite log p stops the run. `run.json` counts the answers cut at the limit (`answers_cut`). The names question's
  limit (128 tokens over the first 8 and 16 starts, 192 over all 32): one candidate answer is at most 96 tokens (the
  answer step's cap), so an answer copying one whole list fits, and the smoke test's `answers_cut` shows whether it
  cuts. The names question stores nothing else: no position is read out (there is no number), and nothing is parsed.
- `first_words` (numbered question only): words whose log p is read at the first position beside the digits
  (`first.words`); the runs so far read none.
- As the probability of every number (numbered question only): a number above 9 is two tokens ("17" = "1", "7"), so the row holds the log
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
the prompt tokens, the answers cut at the token limit (`answers_cut`) and, for the numbered question, the
second-position passes.

`questions.jsonl.gz`, one row per paper and order. A names question's row has the columns up to `prompt_tokens`; a
numbered question's row also `first` and `second`:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `order` | which of the paper's orders this is, from 0 |
| `shift` | the rotation of the paper's seeded base order: number i + 1 shows the base order's option (i + shift) mod n |
| `shown` | the options in the order the question shows them: shown[x - 1] is the option number (options.jsonl of the run that gave the options: settings.options_run) at place x: behind the number x of the numbered question, or the x-th name of the names question's line |
| `n_options` | n, the options shown: every option of the paper |
| `generated_text` | the model's answer as written (greedy), special tokens left out; not parsed |
| `finish_reason` | stop (the model ended the answer) or length (cut at answer_max_new_tokens) |
| `n_tokens` | tokens of the written answer, up to the end-of-turn token (not counted) |
| `token_ids` | the token ids of the written answer |
| `token_logps` | the log p of each token of token_ids at the place the model wrote it (greedy: the most likely token there), raw over the whole vocabulary; not in the runs of 2026-12-01 |
| `end_logp` | the log p of the end token the model wrote after the answer; null for an answer cut at answer_max_new_tokens; not in the runs of 2026-12-01 |
| `prompt_tokens` | tokens of the question's prompt |
| `first` | (numbered question) the read-out of the answer's first position {digits: the log p of the tokens 0..9 in that order, end: the log p of the end-of-turn token, top: the 5 most likely tokens, each {token_id, text, logp}}; raw log probabilities over the whole vocabulary, nothing renormalised; with the run's `first_words` also words: {word: the log p of the word's one token there} |
| `second` | (numbered question) per digit d that begins a two-digit number of the question (key 'd', 10 * d <= n): the same read-out of the position after the prompt followed by d; empty for a question of at most 9 options |

## Refusals

An experiment file with a key missing or unknown or a value out of range, a key its question does not read, or a
prompt without its question's placeholder; no complete options run of the tag, or two;
an options run of other input files (their sha256) or other papers than the ones read here; a word of `first_words`
that is not one token in the model's tokenizer; a run folder holding other settings. A run card written before
2026-12-08 (`lists_tag`, `lists_run`) is read with today's names (`results.recorded`), so the same command on those
complete runs still does nothing.
