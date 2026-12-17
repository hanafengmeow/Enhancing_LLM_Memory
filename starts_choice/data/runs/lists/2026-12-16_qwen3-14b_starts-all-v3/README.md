# 2026-12-16_qwen3-14b_starts-all-v3

starts_choice, the lists step (starts_choice/docs/designdoc.md): per paper the candidates of the answer runs that the judge read as author names, grouped into distinct author lists, the options of the choice question. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; answer runs: starts-all-v3 (20 shards); judge run: judge/2026-12-16_qwen3-14b_starts-all-v3-readers
- candidates read per paper: the first all of the pool (all: every one)
- kept labels: ['names', 'names_plus_text']; flags that keep a list out of the options: ['one_token_name', 'initials_only_name', 'no_letter_name', 'comma_in_name', 'and_word', 'digit', 'symbol', 'non_latin', 'invisible_removed']
- the list rule: one list = the same multiset of people, name order ignored; shown as its answer that stopped by itself written most often (a tie: the earliest), or, when all were cut, the earliest answer's names joined by '; '
- cut answers: an answer cut at the token limit: a candidate labelled names loses its last name, as the scores drop it; a candidate labelled names_plus_text enters with every name the judge read and counts as an answer that stopped by itself, also in the choice of the answer a list is shown as
- repeated names: a name written more than once in an answer is kept once, at its first place; the same name is the same text once it is on one line with single spaces and without a final full stop (two spellings of one person stay two names); the lists are formed from the names that remain
- written: {'papers': 9108, 'candidates': 291456, 'kept': 285485, 'in_an_option': 278672, 'options': 274929, 'options_with_repeats_removed': 57215, 'flagged_lists': 6753, 'papers_with_options': 9107}
- candidates by label: {'broken': 4871, 'names': 285027, 'names_plus_text': 458, 'no_names': 1100}; options a paper: {'min': 0, 'max': 32, 'mean': 30.185, 'papers_by_number': {'0': 1, '1': 1, '3': 1, '5': 1, '6': 1, '10': 1, '11': 1, '13': 2, '14': 5, '15': 8, '16': 6, '17': 4, '18': 11, '19': 8, '20': 15, '21': 14, '22': 27, '23': 40, '24': 55, '25': 115, '26': 190, '27': 320, '28': 535, '29': 939, '30': 1660, '31': 2435, '32': 2712}}
- format flags (lists that carry the flag, options and flagged lists together): {'lists_without_a_flag': 274929, 'one_token_name': 6453, 'initials_only_name': 1410, 'no_letter_name': 0, 'comma_in_name': 6, 'and_word': 0, 'digit': 11, 'symbol': 128, 'non_latin': 192, 'invisible_removed': 0}
- experiment file: starts_choice/config/experiments/lists_starts_all_v3_qwen14b.yaml; code commit: c08aea59722b1db034ba492cf147c137e8fd1200

## Files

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

Format flags:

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
