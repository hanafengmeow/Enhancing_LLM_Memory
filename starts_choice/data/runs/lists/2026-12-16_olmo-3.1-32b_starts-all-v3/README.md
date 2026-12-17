# 2026-12-16_olmo-3.1-32b_starts-all-v3

starts_choice, the lists step (starts_choice/docs/designdoc.md): per paper the candidates of the answer runs that the judge read as author names, grouped into distinct author lists, the options of the choice question. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; answer runs: starts-all-v3 (40 shards); judge run: judge/2026-12-16_olmo-3.1-32b_starts-all-v3-readers
- candidates read per paper: the first all of the pool (all: every one)
- kept labels: ['names', 'names_plus_text']; flags that keep a list out of the options: ['one_token_name', 'initials_only_name', 'no_letter_name', 'comma_in_name', 'and_word', 'digit', 'symbol', 'non_latin', 'invisible_removed']
- the list rule: one list = the same multiset of people, name order ignored; shown as its answer that stopped by itself written most often (a tie: the earliest), or, when all were cut, the earliest answer's names joined by '; '
- cut answers: an answer cut at the token limit: a candidate labelled names loses its last name, as the scores drop it; a candidate labelled names_plus_text enters with every name the judge read and counts as an answer that stopped by itself, also in the choice of the answer a list is shown as
- repeated names: a name written more than once in an answer is kept once, at its first place; the same name is the same text once it is on one line with single spaces and without a final full stop (two spellings of one person stay two names); the lists are formed from the names that remain
- written: {'papers': 9108, 'candidates': 291456, 'kept': 232991, 'in_an_option': 224551, 'options': 220932, 'options_with_repeats_removed': 10463, 'flagged_lists': 8253, 'papers_with_options': 9106}
- candidates by label: {'broken': 563, 'names': 221942, 'names_plus_text': 11049, 'no_names': 57902}; options a paper: {'min': 0, 'max': 32, 'mean': 24.257, 'papers_by_number': {'0': 2, '1': 2, '2': 4, '3': 6, '4': 3, '5': 8, '6': 7, '7': 9, '8': 14, '9': 15, '10': 15, '11': 24, '12': 41, '13': 49, '14': 58, '15': 60, '16': 112, '17': 165, '18': 191, '19': 295, '20': 423, '21': 579, '22': 649, '23': 784, '24': 867, '25': 922, '26': 857, '27': 824, '28': 697, '29': 557, '30': 443, '31': 303, '32': 123}}
- format flags (lists that carry the flag, options and flagged lists together): {'lists_without_a_flag': 220932, 'one_token_name': 7509, 'initials_only_name': 4017, 'no_letter_name': 1, 'comma_in_name': 72, 'and_word': 0, 'digit': 19, 'symbol': 283, 'non_latin': 85, 'invisible_removed': 0}
- experiment file: starts_choice/config/experiments/lists_starts_all_v3_olmo32b.yaml; code commit: c2f1fe8cb0f142b0308303bad1a5766c7b2f991b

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
