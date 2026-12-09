# lists: step 3 of starts_choice (CPU, no model)

Per paper, the candidates of the answer runs that the judge read as author names are grouped into the paper's distinct
author lists. **A list is one option of the choice question** (the user, 2026-11-30): the step writes, for every
paper, the table of options the model will choose among. It reads no true author, scores nothing and chooses nothing.

Worked example (a real paper of the run, "Software Architecture in Practice"): its 32 candidates are all labelled
names. 17 of them write the same three people in different ways ("Len Bass; Paul Clements; Rick Kazman", "Leonard
Bass; Paul C. Clements; Rick Kazman", "Paul Clements; Len Bass; Rick Kazman", ...): they are option 1, shown as the
way written most often, "Len Bass, Paul Clements, Rick Kazman". "Peter E. Seacord; Len Bass; Paul Clements; Rick
Kazman" holds one more person: option 2. The paper has 16 options.

| File | What |
|---|---|
| `pipeline.py` | `run_lists`: the experiment file, the answer runs and the judge run it reads, the check that they fit, the run record |
| `options.py` | one paper's candidates turned into its options: what enters, the grouping, the option's text, the format flags, the checks before anything is written |
| `results.py` | the files, every column, the format flags, the loaders (`load_options`, `load_candidates`: the people step reads both), the run's README |

Reads: the complete answer runs `<answer_tag>-s<i>of<shards>` (`answer.results.load_shards`), the one complete judge
run tagged `judge_tag` (`judge.results.run_of_tag`, `load_verdicts`), and the ids of the input papers. Writes:
`data/runs/lists/<date>_<model>_<tag>/` (`candidates.jsonl.gz`, `options.jsonl.gz`, `flagged.jsonl.gz`, `run.json`, `README.md`).

    python starts_choice/scripts/lists/run.py --exp lists_starts_all_v3.yaml

## The rules

- Which candidates are read (`first_candidates`: `all`, or a whole number N): every candidate of the paper's pool, or
  the first N, the starts with the N most likely first tokens (candidate 0 is the greedy answer). The menu of 8 (the
  user, 2026-12-01: one more round with 8 heads) reads the first 8; the menu of 16 reads the first 16 (the user,
  2026-12-09: three groups, the first 8, the first 16 and all 32, for each model; `lists_starts_first16_v3.yaml`,
  `lists_starts_first8_v3_72b.yaml`, `lists_starts_first16_v3_72b.yaml`). A number above a paper's candidates is refused. A run
  card written before the key existed (lists/2026-12-01_qwen3-32b_starts-all-v3) is read as `all`.
- What enters (`keep` in the experiment file: `names`, `names_plus_text` or both): a candidate labelled `names` enters
  with its text as written; one labelled `names_plus_text` with the names the judge read out of it, joined by "; ".
  Candidates labelled `no_names` or `broken` hold no names to enter with and stay out. Why not corrected by hand: all 1,209 of them were read on 2026-11-30 (174 by the session, 1,035
  by four reading agents whose 95 flagged ones the session read again): 43 hold a full name, almost none a complete,
  normal list; 8 of the 43 name a true author, each one also named by a kept candidate of its paper (the user: they
  stay out).
- The lists: `shared_core.authorship.lists.group_answers`, the rule gen-select uses: candidates that name the same
  people are one list, the order of the names and their spelling ignored (the prior work's matcher decides who is the
  same person). A kept candidate from which no name is read is in no option.
- The last name of an answer cut at the token limit is dropped, as the scores drop it, for a candidate labelled
  `names`. A candidate labelled `names_plus_text` keeps every name the judge read, also when its answer was cut (the
  user, 2026-12-01: "截断的保留最后一个名字"): those are names read out of the text, and the cut often fell in the
  words after them.
- Before the names are read, two things are taken out of a kept text: every invisible character that is no white
  space (Unicode categories Cc and Cf; one answer of the run holds a backspace after every name; a line break or a
  tab stays as written, because the scores' splitter reads a line break as the end of a name in a list written one
  name a line), and the word "and" at the start of an item after a semicolon ("A; B; and C"; the item may follow on the
  next line, a line that starts with the word is left alone, an empty line is never crossed): the
  scores' splitter drops it after a comma, not after a semicolon, so "and C" was a name and a person of its own, and
  the list another option than "A; B; C" (394 options of the first trial run on all papers).
- A name written more than once in an answer is kept once, at its first place (the user, 2026-12-01: "去重"): "D. S.
  Kim; J. H. Kim; S. H. Park; J. H. Kim; J. H. Kim" is the option "D. S. Kim, J. H. Kim, S. H. Park". The same name is
  the same text once it is on one line with single spaces and without a final full stop, nothing looser (the user,
  2026-12-01: "规则一"; code review LISTS-6): the matcher's "same person" is a surname and a first initial, so by it
  "J. H. Kim" and "J. S. Kim" would be one name and the list "J. H. Kim; J. S. Kim; Ann Lee" would vanish into "J. H.
  Kim; Ann Lee". Two spellings of one person ("Len Bass", "L. Bass") therefore stay two names of an option. The
  repeats go before the lists are formed, so a looping answer and the same list written once are one option.
  Why repeats go at all: 11.3% of the lists hold a repeated name (the model loops when it does not know; 60.7% of the
  answers cut at the token limit do), such lists name a true author as often as plain lists (6.7% with a name twice,
  5.6% with a loop, 6.3% plain: an evaluator-side read of a trial run), 243 papers have a true author only in such
  lists, and shown as written about 12,000 options would be one name dozens of times. What it changes for the scores:
  a list without its repeats holds fewer made-up names, so a comparison of made-up names with the greedy answer must
  take the greedy answer's repeats out too, or report both. The true authors named change only where the true list
  itself holds one name twice and the answer wrote it twice (two greedy answers of the 9,108: "Yan Li" 2 to 1, "N. J.
  White" 3 to 2; code review).
- The option's number: from 1 within the paper, in the order the lists were first written (the candidates' order).
  A question numbers the options again in the order it shows them; this number is the option's identity.
- The option's text: the names of the list's shown candidate, each once, on one line with single spaces and without a
  final full stop, joined by ", ". The shown candidate is the list's answer that stopped by itself and was written
  most often (a tie: the earliest), else its earliest answer; a `names_plus_text` candidate counts as stopped, also
  when its answer was cut, because it enters with complete names (`run.json`: `list_rule`, `cut_rule`).

## The checks (the user, 2026-11-30: "校验一下 编号 还有格式 不要有多余符号 空格")

Refused before anything is written (`options.check_options`; the run stops, it is a bug and not data): options not
numbered 1, 2, ...; an empty text or name; white space at an end or doubled; a line break, a tab, a no-break space or
any other control, format or separator character; a text that is not its names joined by ", "; a name twice in one
option; an option that carries an excluded flag; two options of a paper with the same people or showing the same
text.

Flags (`flags`, counted in `run.json`): what a plain list of names does not hold but a model may write. A list with
a flag named in the experiment file's `exclude_flags` is no option (the user, 2026-12-01: flagged lists stay out of the dataset for now; the
run on all papers excludes every flag). Nothing is deleted: the list is written to `flagged.jsonl.gz` with its flags
and its candidates say `out: flagged`, so a later decision can take a kind of flagged list back in. The options are
numbered over the lists that remain; a paper may end with fewer options, or none.

| Flag | Meaning |
|---|---|
| `one_token_name` | a name of one word (a surname or a first name alone) |
| `initials_only_name` | a name made of single letters only ("M. T.") |
| `no_letter_name` | a name without any letter |
| `comma_in_name` | a name that holds a comma (in an option the names are joined by a comma) |
| `and_word` | a name that is the word "and" or starts with it |
| `digit` | a digit or another number character (a Roman numeral sign, a superscript) |
| `symbol` | a character that is no letter, digit or space and none of . - ' ’ , |
| `non_latin` | a letter of another script than Latin |
| `invisible_removed` | the shown candidate's text held an invisible character (Unicode category Cc or Cf), taken out |

## Metrics

Nothing is measured against the true authors here. What `run.json` counts: the candidates by label, the kept ones,
those in an option, the options, the options a paper (min, max, mean, the papers by number), the options by flag.

`candidates.jsonl.gz`, one row per paper and candidate:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `candidate` | the candidate's place in its pool, from 0 (the answer run's) |
| `label` | the judge's label of the candidate (judge.results.LABELS) |
| `kept` | true when the label is one of the run's kept labels (settings.keep) |
| `used_text` | what the candidate enters with: its text as written (label names), or the names the judge read out of it joined by '; ' (label names_plus_text), with every invisible character that is no white space and the word 'and' at the start of an item after a semicolon taken out; null when not kept |
| `finish_reason` | the candidate's finish reason in the answer run (length: the splitter drops the last name of a candidate labelled names; a names_plus_text candidate keeps every name the judge read) |
| `names` | the names the scores' splitter reads from used_text, in the order written, repeats included; [] when not kept or none |
| `option` | the number of the option (options.jsonl) the candidate belongs to; null when it is in none |
| `out` | why the candidate is in no option: label (its label is not kept), no_name (no name is read from it), flagged (its list carries an excluded flag: flagged.jsonl); null when it is in an option |

`options.jsonl.gz`, one row per paper and option:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `option` | the option's number within its paper, from 1, in the order the lists were first written |
| `text` | the option as a question shows it: the names of its shown candidate, each once (REPEAT_RULE), on one line with single spaces and without a final full stop, joined by ', ' |
| `names` | the names of text, in the order written |
| `people` | the list's people, one per name of the list (numbers within the paper, shared_core.authorship.people; a number twice: two spellings the matcher takes for one person): two options of a paper never hold the same people |
| `members` | the candidates that wrote this list (the same people, name order and spelling ignored) |
| `shown` | the candidate whose names the option shows (shared_core.authorship.lists.LIST_RULE, REPEAT_RULE) |
| `repeats_removed` | how many names of the shown candidate were taken out because the same name stood before (0: none) |
| `flags` | format flags of the option's text (results.FLAG_MEANING) that the run does not exclude; [] for a plain list of names |

`flagged.jsonl.gz`, one row per paper and list kept out of the options for a flag:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `text` | the list as an option would show it (as options.jsonl's text) |
| `names` | the names of text, in the order written |
| `people` | the list's people (numbers within the paper, as in options.jsonl) |
| `members` | the candidates that wrote this list |
| `shown` | the candidate whose names the text shows |
| `repeats_removed` | how many names of the shown candidate were taken out because the same name stood before (0: none) |
| `flags` | its format flags (results.FLAG_MEANING), at least one of the run's excluded flags (settings.exclude_flags) |

## Refusals

An experiment file with a key missing or unknown or a value out of range; answer runs that do not fit; no complete
judge run of the tag, or two; a judge run of other answer runs, of another pool, of a part of the papers, or without a
verdict for a paper; a verdict with another number of labels than the paper has candidates; a paper whose options
fail the checks; a run folder holding other settings.
