# 2026-12-16_mistral-small-3.2-24b_starts-all-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_mistral-small-3.2-24b_starts-all-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 982631, 'people': 891521, 'options': 982631, 'papers_with_options': 9108, 'papers_without_spellings': 0, 'papers_where_people_differ_from_lists': 295}
- options a paper: {'min': 7, 'max': 380, 'mean': 107.887, 'papers_by_number': {'7': 1, '20': 1, '27': 1, '28': 3, '32': 2, '33': 1, '35': 2, '36': 4, '37': 3, '38': 3, '39': 6, '40': 6, '41': 3, '42': 5, '43': 14, '44': 10, '45': 18, '46': 18, '47': 19, '48': 19, '49': 22, '50': 40, '51': 34, '52': 37, '53': 37, '54': 43, '55': 56, '56': 62, '57': 64, '58': 79, '59': 94, '60': 88, '61': 86, '62': 114, '63': 105, '64': 96, '65': 111, '66': 117, '67': 110, '68': 134, '69': 119, '70': 118, '71': 115, '72': 137, '73': 129, '74': 123, '75': 113, '76': 111, '77': 111, '78': 119, '79': 108, '80': 114, '81': 115, '82': 117, '83': 111, '84': 95, '85': 117, '86': 99, '87': 95, '88': 103, '89': 101, '90': 94, '91': 86, '92': 109, '93': 92, '94': 84, '95': 80, '96': 77, '97': 83, '98': 88, '99': 85, '100': 78, '101': 88, '102': 76, '103': 83, '104': 71, '105': 66, '106': 77, '107': 64, '108': 64, '109': 66, '110': 65, '111': 66, '112': 44, '113': 56, '114': 53, '115': 62, '116': 65, '117': 57, '118': 52, '119': 52, '120': 60, '121': 69, '122': 51, '123': 51, '124': 55, '125': 56, '126': 51, '127': 43, '128': 56, '129': 46, '130': 44, '131': 49, '132': 57, '133': 52, '134': 46, '135': 38, '136': 41, '137': 43, '138': 34, '139': 38, '140': 41, '141': 40, '142': 46, '143': 24, '144': 39, '145': 33, '146': 43, '147': 30, '148': 41, '149': 40, '150': 29, '151': 22, '152': 26, '153': 38, '154': 37, '155': 25, '156': 35, '157': 32, '158': 27, '159': 26, '160': 20, '161': 21, '162': 27, '163': 29, '164': 30, '165': 27, '166': 29, '167': 20, '168': 25, '169': 18, '170': 22, '171': 22, '172': 24, '173': 18, '174': 23, '175': 21, '176': 18, '177': 20, '178': 14, '179': 26, '180': 24, '181': 15, '182': 10, '183': 16, '184': 23, '185': 21, '186': 13, '187': 9, '188': 9, '189': 14, '190': 11, '191': 18, '192': 10, '193': 15, '194': 19, '195': 18, '196': 14, '197': 12, '198': 8, '199': 14, '200': 11, '201': 16, '202': 21, '203': 13, '204': 12, '205': 13, '206': 9, '207': 11, '208': 10, '209': 12, '210': 7, '211': 6, '212': 9, '213': 7, '214': 11, '215': 11, '216': 7, '217': 6, '218': 4, '219': 7, '220': 7, '221': 10, '222': 8, '223': 6, '224': 10, '225': 5, '226': 3, '227': 6, '228': 7, '229': 5, '230': 5, '231': 8, '232': 6, '234': 6, '235': 3, '236': 8, '237': 4, '238': 1, '239': 3, '240': 9, '241': 1, '242': 3, '243': 9, '244': 5, '245': 3, '246': 7, '247': 1, '248': 4, '249': 2, '250': 4, '251': 4, '252': 2, '253': 6, '254': 2, '255': 3, '256': 3, '258': 3, '259': 2, '260': 7, '261': 2, '262': 2, '264': 1, '265': 4, '266': 3, '267': 3, '268': 4, '269': 3, '270': 3, '272': 2, '273': 4, '274': 1, '275': 2, '276': 1, '277': 2, '279': 1, '280': 1, '281': 3, '282': 4, '283': 3, '284': 2, '286': 3, '287': 2, '288': 2, '289': 1, '290': 3, '291': 1, '292': 1, '294': 1, '296': 1, '297': 1, '298': 1, '299': 1, '302': 2, '303': 1, '304': 2, '305': 1, '306': 1, '308': 1, '309': 1, '311': 1, '313': 1, '320': 1, '321': 1, '322': 1, '323': 1, '327': 2, '333': 1, '337': 1, '341': 1, '348': 1, '361': 1, '380': 1}}; spellings a paper: {'min': 7, 'max': 380, 'mean': 107.887}; people a paper: {'min': 6, 'max': 335, 'mean': 97.883}
- the lists run told 891304 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 295 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_all_v3_mistral24b.yaml; code commit: d66fcc03982ad269d1f834174e32054883f5dcb6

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
