# 2026-12-16_qwen3-14b_starts-first16-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_qwen3-14b_starts-first16-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 511215, 'people': 434574, 'options': 511215, 'papers_with_options': 9106, 'papers_without_spellings': 2, 'papers_where_people_differ_from_lists': 18}
- options a paper: {'min': 0, 'max': 180, 'mean': 56.128, 'papers_by_number': {'0': 2, '3': 1, '5': 1, '8': 1, '10': 1, '11': 3, '12': 1, '13': 1, '14': 5, '15': 7, '16': 6, '17': 12, '18': 12, '19': 15, '20': 22, '21': 29, '22': 48, '23': 78, '24': 84, '25': 92, '26': 120, '27': 137, '28': 162, '29': 176, '30': 192, '31': 225, '32': 219, '33': 205, '34': 227, '35': 205, '36': 223, '37': 202, '38': 189, '39': 209, '40': 176, '41': 178, '42': 163, '43': 183, '44': 156, '45': 160, '46': 151, '47': 182, '48': 157, '49': 145, '50': 127, '51': 128, '52': 120, '53': 99, '54': 110, '55': 107, '56': 98, '57': 93, '58': 101, '59': 104, '60': 87, '61': 90, '62': 94, '63': 97, '64': 72, '65': 87, '66': 93, '67': 69, '68': 74, '69': 73, '70': 93, '71': 77, '72': 63, '73': 61, '74': 71, '75': 79, '76': 58, '77': 57, '78': 63, '79': 56, '80': 61, '81': 68, '82': 59, '83': 53, '84': 60, '85': 52, '86': 46, '87': 48, '88': 62, '89': 62, '90': 33, '91': 47, '92': 42, '93': 44, '94': 34, '95': 39, '96': 37, '97': 47, '98': 34, '99': 52, '100': 38, '101': 30, '102': 26, '103': 25, '104': 32, '105': 19, '106': 23, '107': 30, '108': 28, '109': 29, '110': 23, '111': 22, '112': 26, '113': 30, '114': 20, '115': 24, '116': 11, '117': 19, '118': 16, '119': 18, '120': 12, '121': 12, '122': 12, '123': 10, '124': 18, '125': 9, '126': 13, '127': 9, '128': 16, '129': 10, '130': 9, '131': 13, '132': 9, '133': 11, '134': 9, '135': 9, '136': 7, '137': 5, '138': 5, '139': 4, '140': 1, '141': 4, '142': 6, '143': 5, '144': 2, '145': 4, '146': 4, '147': 2, '148': 2, '149': 4, '150': 3, '151': 3, '153': 2, '154': 2, '155': 4, '157': 4, '158': 1, '159': 3, '160': 1, '162': 2, '163': 4, '165': 1, '167': 1, '168': 2, '169': 2, '173': 1, '176': 1, '180': 2}}; spellings a paper: {'min': 0, 'max': 180, 'mean': 56.128}; people a paper: {'min': 0, 'max': 160, 'mean': 47.713}
- the lists run told 434585 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 18 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first16_v3_qwen14b.yaml; code commit: c08aea59722b1db034ba492cf147c137e8fd1200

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
