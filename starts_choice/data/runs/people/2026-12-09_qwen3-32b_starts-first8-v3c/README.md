# 2026-12-09_qwen3-32b_starts-first8-v3c

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-01_qwen3-32b_starts-first8-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 275209, 'people': 251622, 'options': 275209, 'papers_with_options': 9107, 'papers_without_spellings': 1, 'papers_where_people_differ_from_lists': 12}
- options a paper: {'min': 0, 'max': 117, 'mean': 30.216, 'papers_by_number': {'0': 1, '4': 1, '5': 1, '6': 5, '7': 3, '8': 12, '9': 13, '10': 24, '11': 52, '12': 68, '13': 116, '14': 217, '15': 305, '16': 351, '17': 395, '18': 393, '19': 334, '20': 354, '21': 372, '22': 348, '23': 321, '24': 337, '25': 302, '26': 287, '27': 261, '28': 228, '29': 233, '30': 230, '31': 216, '32': 189, '33': 205, '34': 176, '35': 166, '36': 164, '37': 142, '38': 132, '39': 141, '40': 136, '41': 120, '42': 137, '43': 113, '44': 104, '45': 90, '46': 82, '47': 96, '48': 71, '49': 99, '50': 63, '51': 62, '52': 70, '53': 56, '54': 52, '55': 50, '56': 48, '57': 54, '58': 45, '59': 35, '60': 39, '61': 35, '62': 33, '63': 22, '64': 24, '65': 20, '66': 18, '67': 16, '68': 16, '69': 22, '70': 15, '71': 20, '72': 13, '73': 12, '74': 10, '75': 11, '76': 9, '77': 8, '78': 4, '79': 12, '80': 4, '81': 6, '82': 4, '83': 7, '84': 6, '85': 5, '86': 5, '87': 7, '88': 3, '89': 2, '90': 2, '91': 3, '92': 3, '93': 2, '95': 1, '96': 3, '99': 2, '103': 2, '105': 1, '106': 1, '109': 1, '117': 1}}; spellings a paper: {'min': 0, 'max': 117, 'mean': 30.216}; people a paper: {'min': 0, 'max': 115, 'mean': 27.626}
- the lists run told 251613 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 12 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first8_v3.yaml; code commit: 4fad04fa7bc285ac41239c0506137ea932a8d575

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
