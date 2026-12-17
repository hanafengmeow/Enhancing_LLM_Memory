# 2026-12-16_olmo-3.1-32b_starts-first8-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_olmo-3.1-32b_starts-first8-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 197052, 'people': 185787, 'options': 197052, 'papers_with_options': 8918, 'papers_without_spellings': 190, 'papers_where_people_differ_from_lists': 13}
- options a paper: {'min': 0, 'max': 115, 'mean': 21.635, 'papers_by_number': {'0': 190, '1': 31, '2': 108, '3': 122, '4': 178, '5': 195, '6': 244, '7': 290, '8': 283, '9': 312, '10': 344, '11': 390, '12': 354, '13': 384, '14': 376, '15': 345, '16': 328, '17': 284, '18': 265, '19': 271, '20': 245, '21': 207, '22': 203, '23': 205, '24': 171, '25': 164, '26': 143, '27': 153, '28': 131, '29': 112, '30': 111, '31': 113, '32': 102, '33': 105, '34': 82, '35': 71, '36': 95, '37': 81, '38': 65, '39': 69, '40': 64, '41': 61, '42': 51, '43': 48, '44': 40, '45': 46, '46': 43, '47': 43, '48': 53, '49': 44, '50': 44, '51': 30, '52': 37, '53': 24, '54': 22, '55': 35, '56': 30, '57': 26, '58': 20, '59': 23, '60': 20, '61': 17, '62': 16, '63': 28, '64': 22, '65': 16, '66': 25, '67': 19, '68': 14, '69': 16, '70': 12, '71': 11, '72': 9, '73': 11, '74': 10, '75': 7, '76': 13, '77': 10, '78': 14, '79': 8, '80': 7, '81': 9, '82': 9, '83': 4, '84': 9, '85': 9, '86': 6, '87': 3, '88': 6, '89': 2, '90': 2, '91': 3, '92': 5, '93': 8, '94': 2, '95': 4, '96': 2, '97': 2, '99': 1, '100': 2, '101': 2, '102': 1, '103': 1, '105': 1, '106': 2, '107': 1, '115': 1}}; spellings a paper: {'min': 0, 'max': 115, 'mean': 21.635}; people a paper: {'min': 0, 'max': 105, 'mean': 20.398}
- the lists run told 185772 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 13 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first8_v3_olmo32b.yaml; code commit: c2f1fe8cb0f142b0308303bad1a5766c7b2f991b

## Files

`options.jsonl.gz`, one row per paper and shown spelling:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `option` | the option's number within its paper, from 1, in the order the spellings are shown (show all: the order first written; show k: the order of their ranks) |
| `text` | the option as a question shows it: the spelling, on one line with single spaces, without a final full stop and without ';', as a candidate in an option of the lists run wrote it |
| `names` | [text], a list of one name: the column a lists run's option has, so later code reads list options and name options alike |
| `spelling` | the spelling's number within the paper, from 0, in the order first written (spellings.jsonl) |
| `person` | the spelling's person within the paper, from 0, in the order first written (shared_core.authorship.people, rule A, over the paper's spellings): recorded for later counts, never used for what is shown; two spellings with one person are two options |
| `candidates` | how many candidates in an option of the lists run wrote that exact spelling, each counted once (COUNT_RULE) |
| `lists` | the numbers of the options of the lists run (its options.jsonl) whose members wrote the spelling, ascending |

`spellings.jsonl.gz`, one row per paper and spelling, shown or not, in the order first written:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `spelling` | the spelling's number within the paper, from 0, in the order first written |
| `name` | the spelling as a candidate in an option of the lists run wrote it, on one line (numbered.one_line) |
| `person` | the spelling's person within the paper, from 0, in the order first written (shared_core.authorship.people, rule A, over the paper's spellings): recorded for later counts, never used for what is shown; two spellings with one person are two options |
| `candidates` | how many candidates in an option of the lists run wrote that exact spelling, each counted once (COUNT_RULE) |
| `lists` | the numbers of the options of the lists run (its options.jsonl) whose members wrote the spelling, ascending |
| `rank` | the spelling's rank within the paper, from 1: the most candidates first, a tie in the order first written |
| `option` | the spelling's number in options.jsonl; null when it is not shown |
