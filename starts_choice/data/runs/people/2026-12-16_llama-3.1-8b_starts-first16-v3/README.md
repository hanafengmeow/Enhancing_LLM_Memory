# 2026-12-16_llama-3.1-8b_starts-first16-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_llama-3.1-8b_starts-first16-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 319740, 'people': 296044, 'options': 319740, 'papers_with_options': 9063, 'papers_without_spellings': 45, 'papers_where_people_differ_from_lists': 248}
- options a paper: {'min': 0, 'max': 169, 'mean': 35.105, 'papers_by_number': {'0': 45, '1': 7, '2': 14, '3': 18, '4': 21, '5': 23, '6': 23, '7': 38, '8': 53, '9': 51, '10': 60, '11': 80, '12': 87, '13': 119, '14': 133, '15': 156, '16': 171, '17': 183, '18': 221, '19': 233, '20': 245, '21': 251, '22': 285, '23': 309, '24': 260, '25': 247, '26': 273, '27': 290, '28': 265, '29': 239, '30': 206, '31': 267, '32': 225, '33': 198, '34': 203, '35': 172, '36': 190, '37': 163, '38': 160, '39': 169, '40': 142, '41': 153, '42': 131, '43': 103, '44': 90, '45': 121, '46': 86, '47': 77, '48': 84, '49': 101, '50': 78, '51': 62, '52': 75, '53': 65, '54': 72, '55': 60, '56': 54, '57': 60, '58': 61, '59': 58, '60': 53, '61': 48, '62': 49, '63': 41, '64': 39, '65': 47, '66': 42, '67': 35, '68': 37, '69': 30, '70': 31, '71': 20, '72': 31, '73': 26, '74': 24, '75': 17, '76': 21, '77': 17, '78': 20, '79': 23, '80': 13, '81': 21, '82': 13, '83': 17, '84': 10, '85': 22, '86': 10, '87': 8, '88': 14, '89': 8, '90': 11, '91': 10, '92': 9, '93': 7, '94': 13, '95': 12, '96': 14, '97': 6, '98': 6, '99': 7, '100': 6, '101': 8, '102': 5, '103': 10, '104': 7, '105': 2, '106': 4, '107': 7, '108': 5, '109': 3, '110': 5, '111': 5, '112': 5, '113': 1, '114': 4, '115': 1, '116': 5, '117': 2, '118': 6, '119': 2, '120': 1, '121': 1, '122': 3, '123': 2, '124': 1, '125': 3, '126': 3, '128': 1, '129': 2, '130': 3, '131': 1, '133': 1, '134': 1, '135': 3, '137': 1, '138': 1, '139': 2, '141': 2, '144': 1, '145': 1, '147': 1, '148': 1, '149': 2, '152': 1, '153': 1, '155': 1, '156': 1, '158': 1, '159': 1, '161': 1, '163': 1, '169': 1}}; spellings a paper: {'min': 0, 'max': 169, 'mean': 35.105}; people a paper: {'min': 0, 'max': 154, 'mean': 32.504}
- the lists run told 295892 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 248 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first16_v3_llama8b.yaml; code commit: bf2813b62b0b842f2ef2dc8db9dcfe5a96b70a7a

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
