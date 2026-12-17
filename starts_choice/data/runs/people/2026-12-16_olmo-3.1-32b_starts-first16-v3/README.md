# 2026-12-16_olmo-3.1-32b_starts-first16-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_olmo-3.1-32b_starts-first16-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 391634, 'people': 362761, 'options': 391634, 'papers_with_options': 9098, 'papers_without_spellings': 10, 'papers_where_people_differ_from_lists': 37}
- options a paper: {'min': 0, 'max': 200, 'mean': 42.999, 'papers_by_number': {'0': 10, '1': 10, '2': 9, '3': 13, '4': 21, '5': 8, '6': 28, '7': 25, '8': 47, '9': 56, '10': 63, '11': 79, '12': 101, '13': 103, '14': 134, '15': 141, '16': 154, '17': 190, '18': 196, '19': 181, '20': 205, '21': 210, '22': 212, '23': 217, '24': 246, '25': 232, '26': 221, '27': 225, '28': 214, '29': 186, '30': 196, '31': 171, '32': 200, '33': 179, '34': 154, '35': 170, '36': 154, '37': 158, '38': 132, '39': 161, '40': 143, '41': 145, '42': 126, '43': 132, '44': 113, '45': 100, '46': 88, '47': 101, '48': 101, '49': 87, '50': 77, '51': 71, '52': 71, '53': 72, '54': 79, '55': 44, '56': 61, '57': 67, '58': 65, '59': 51, '60': 61, '61': 58, '62': 52, '63': 50, '64': 57, '65': 49, '66': 49, '67': 52, '68': 38, '69': 41, '70': 38, '71': 33, '72': 32, '73': 25, '74': 47, '75': 41, '76': 30, '77': 33, '78': 34, '79': 31, '80': 36, '81': 31, '82': 29, '83': 27, '84': 33, '85': 25, '86': 29, '87': 25, '88': 21, '89': 24, '90': 26, '91': 20, '92': 13, '93': 15, '94': 28, '95': 18, '96': 17, '97': 23, '98': 19, '99': 24, '100': 13, '101': 11, '102': 14, '103': 14, '104': 18, '105': 16, '106': 24, '107': 13, '108': 17, '109': 11, '110': 14, '111': 14, '112': 11, '113': 13, '114': 12, '115': 13, '116': 7, '117': 6, '118': 11, '119': 12, '120': 4, '121': 14, '122': 8, '123': 8, '124': 12, '125': 8, '126': 11, '127': 9, '128': 12, '129': 11, '130': 6, '131': 5, '132': 9, '133': 3, '134': 9, '135': 8, '136': 2, '137': 2, '138': 6, '139': 3, '140': 11, '141': 7, '142': 5, '143': 3, '144': 5, '145': 3, '146': 2, '147': 5, '148': 6, '149': 6, '150': 3, '151': 4, '152': 5, '153': 3, '154': 5, '155': 3, '156': 3, '157': 4, '158': 4, '159': 4, '160': 1, '161': 4, '162': 3, '163': 1, '164': 2, '165': 2, '167': 1, '168': 1, '169': 6, '170': 5, '171': 1, '173': 3, '175': 3, '176': 2, '177': 3, '178': 2, '180': 1, '181': 1, '182': 1, '183': 3, '184': 1, '185': 2, '186': 3, '187': 1, '188': 1, '190': 1, '191': 1, '192': 2, '193': 1, '194': 1, '195': 1, '198': 1, '200': 1}}; spellings a paper: {'min': 0, 'max': 200, 'mean': 42.999}; people a paper: {'min': 0, 'max': 195, 'mean': 39.829}
- the lists run told 362721 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 37 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first16_v3_olmo32b.yaml; code commit: c2f1fe8cb0f142b0308303bad1a5766c7b2f991b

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
