# 2026-12-09_qwen2.5-72b_starts-first8-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-09_qwen2.5-72b_starts-first8-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 317117, 'people': 294556, 'options': 317117, 'papers_with_options': 9107, 'papers_without_spellings': 1, 'papers_where_people_differ_from_lists': 1}
- options a paper: {'min': 0, 'max': 113, 'mean': 34.817, 'papers_by_number': {'0': 1, '5': 3, '6': 2, '7': 5, '8': 15, '9': 23, '10': 43, '11': 48, '12': 94, '13': 163, '14': 232, '15': 281, '16': 392, '17': 350, '18': 326, '19': 315, '20': 276, '21': 298, '22': 251, '23': 223, '24': 248, '25': 241, '26': 201, '27': 198, '28': 188, '29': 173, '30': 161, '31': 185, '32': 151, '33': 148, '34': 150, '35': 151, '36': 148, '37': 143, '38': 136, '39': 116, '40': 133, '41': 124, '42': 103, '43': 111, '44': 111, '45': 124, '46': 98, '47': 105, '48': 93, '49': 94, '50': 105, '51': 83, '52': 73, '53': 88, '54': 81, '55': 67, '56': 72, '57': 73, '58': 75, '59': 67, '60': 59, '61': 61, '62': 53, '63': 57, '64': 46, '65': 46, '66': 45, '67': 71, '68': 52, '69': 40, '70': 44, '71': 53, '72': 42, '73': 34, '74': 35, '75': 31, '76': 32, '77': 22, '78': 27, '79': 26, '80': 21, '81': 27, '82': 15, '83': 22, '84': 17, '85': 18, '86': 21, '87': 16, '88': 11, '89': 9, '90': 10, '91': 15, '92': 9, '93': 4, '94': 3, '95': 5, '96': 9, '97': 6, '98': 4, '99': 5, '100': 3, '101': 5, '102': 1, '103': 3, '104': 4, '105': 2, '106': 2, '108': 1, '111': 1, '112': 2, '113': 2}}; spellings a paper: {'min': 0, 'max': 113, 'mean': 34.817}; people a paper: {'min': 0, 'max': 104, 'mean': 32.34}
- the lists run told 294557 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 1 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first8_v3_72b.yaml; code commit: f01a44b72b851e1234782ef03b3ee55e6726b72c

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
