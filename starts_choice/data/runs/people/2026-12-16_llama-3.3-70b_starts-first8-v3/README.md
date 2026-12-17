# 2026-12-16_llama-3.3-70b_starts-first8-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_llama-3.3-70b_starts-first8-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 349414, 'people': 328294, 'options': 349414, 'papers_with_options': 9108, 'papers_without_spellings': 0, 'papers_where_people_differ_from_lists': 2}
- options a paper: {'min': 2, 'max': 138, 'mean': 38.363, 'papers_by_number': {'2': 1, '3': 1, '5': 1, '6': 4, '7': 4, '8': 15, '9': 21, '10': 21, '11': 33, '12': 62, '13': 76, '14': 107, '15': 148, '16': 189, '17': 217, '18': 234, '19': 247, '20': 287, '21': 270, '22': 300, '23': 266, '24': 251, '25': 251, '26': 259, '27': 246, '28': 231, '29': 202, '30': 212, '31': 203, '32': 161, '33': 206, '34': 174, '35': 168, '36': 179, '37': 144, '38': 150, '39': 134, '40': 147, '41': 127, '42': 112, '43': 143, '44': 121, '45': 123, '46': 110, '47': 131, '48': 102, '49': 91, '50': 106, '51': 74, '52': 90, '53': 80, '54': 73, '55': 62, '56': 81, '57': 67, '58': 96, '59': 75, '60': 66, '61': 73, '62': 51, '63': 54, '64': 59, '65': 73, '66': 52, '67': 54, '68': 42, '69': 36, '70': 45, '71': 36, '72': 46, '73': 48, '74': 47, '75': 28, '76': 38, '77': 33, '78': 20, '79': 29, '80': 27, '81': 35, '82': 25, '83': 28, '84': 15, '85': 26, '86': 15, '87': 15, '88': 12, '89': 22, '90': 18, '91': 22, '92': 16, '93': 17, '94': 16, '95': 13, '96': 11, '97': 8, '98': 13, '99': 14, '100': 11, '101': 9, '102': 10, '103': 9, '104': 4, '105': 9, '106': 6, '107': 4, '108': 7, '109': 3, '110': 6, '111': 3, '112': 5, '113': 5, '114': 9, '115': 6, '116': 3, '118': 3, '119': 3, '120': 1, '122': 2, '123': 2, '126': 2, '132': 1, '138': 1}}; spellings a paper: {'min': 2, 'max': 138, 'mean': 38.363}; people a paper: {'min': 2, 'max': 125, 'mean': 36.045}
- the lists run told 328296 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 2 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first8_v3_llama70b.yaml; code commit: d66fcc03982ad269d1f834174e32054883f5dcb6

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
