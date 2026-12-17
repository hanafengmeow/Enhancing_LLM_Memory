# 2026-12-16_mistral-small-3.2-24b_starts-first8-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_mistral-small-3.2-24b_starts-first8-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 279658, 'people': 263795, 'options': 279658, 'papers_with_options': 9106, 'papers_without_spellings': 2, 'papers_where_people_differ_from_lists': 40}
- options a paper: {'min': 0, 'max': 122, 'mean': 30.705, 'papers_by_number': {'0': 2, '4': 1, '6': 4, '7': 7, '8': 8, '9': 16, '10': 32, '11': 49, '12': 83, '13': 146, '14': 209, '15': 261, '16': 336, '17': 371, '18': 345, '19': 338, '20': 380, '21': 383, '22': 361, '23': 402, '24': 295, '25': 257, '26': 290, '27': 256, '28': 266, '29': 213, '30': 229, '31': 205, '32': 187, '33': 196, '34': 185, '35': 154, '36': 152, '37': 139, '38': 132, '39': 124, '40': 129, '41': 142, '42': 118, '43': 105, '44': 98, '45': 110, '46': 83, '47': 78, '48': 73, '49': 86, '50': 62, '51': 59, '52': 60, '53': 60, '54': 65, '55': 54, '56': 46, '57': 47, '58': 42, '59': 52, '60': 36, '61': 33, '62': 28, '63': 29, '64': 33, '65': 28, '66': 22, '67': 25, '68': 18, '69': 31, '70': 15, '71': 20, '72': 15, '73': 13, '74': 11, '75': 12, '76': 13, '77': 12, '78': 13, '79': 12, '80': 8, '81': 12, '82': 12, '83': 4, '84': 7, '85': 2, '86': 6, '87': 6, '88': 3, '89': 5, '90': 8, '91': 3, '92': 2, '93': 2, '94': 2, '95': 3, '96': 5, '97': 3, '98': 1, '100': 1, '101': 2, '102': 1, '103': 2, '105': 1, '106': 1, '111': 1, '112': 1, '113': 1, '122': 1}}; spellings a paper: {'min': 0, 'max': 122, 'mean': 30.705}; people a paper: {'min': 0, 'max': 105, 'mean': 28.963}
- the lists run told 263769 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 40 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first8_v3_mistral24b.yaml; code commit: d66fcc03982ad269d1f834174e32054883f5dcb6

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
