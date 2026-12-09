# 2026-12-09_qwen3-32b_starts-all-v3c

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-01_qwen3-32b_starts-all-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 935827, 'people': 822498, 'options': 935827, 'papers_with_options': 9108, 'papers_without_spellings': 0, 'papers_where_people_differ_from_lists': 63}
- options a paper: {'min': 28, 'max': 326, 'mean': 102.748, 'papers_by_number': {'28': 2, '30': 1, '33': 2, '35': 3, '36': 1, '37': 7, '38': 6, '39': 13, '40': 4, '41': 11, '42': 6, '43': 11, '44': 13, '45': 15, '46': 26, '47': 19, '48': 24, '49': 33, '50': 31, '51': 45, '52': 59, '53': 62, '54': 70, '55': 61, '56': 88, '57': 95, '58': 96, '59': 88, '60': 88, '61': 127, '62': 116, '63': 115, '64': 131, '65': 121, '66': 123, '67': 132, '68': 113, '69': 126, '70': 135, '71': 111, '72': 137, '73': 125, '74': 115, '75': 123, '76': 117, '77': 99, '78': 113, '79': 86, '80': 99, '81': 117, '82': 110, '83': 115, '84': 86, '85': 110, '86': 99, '87': 89, '88': 107, '89': 99, '90': 81, '91': 95, '92': 80, '93': 98, '94': 106, '95': 80, '96': 80, '97': 90, '98': 78, '99': 99, '100': 88, '101': 84, '102': 84, '103': 80, '104': 83, '105': 75, '106': 59, '107': 71, '108': 63, '109': 67, '110': 57, '111': 69, '112': 65, '113': 74, '114': 53, '115': 67, '116': 57, '117': 55, '118': 54, '119': 60, '120': 55, '121': 44, '122': 48, '123': 58, '124': 58, '125': 48, '126': 45, '127': 54, '128': 56, '129': 46, '130': 39, '131': 53, '132': 52, '133': 38, '134': 55, '135': 44, '136': 39, '137': 37, '138': 52, '139': 31, '140': 29, '141': 37, '142': 27, '143': 45, '144': 41, '145': 37, '146': 36, '147': 40, '148': 29, '149': 31, '150': 31, '151': 27, '152': 35, '153': 35, '154': 39, '155': 30, '156': 31, '157': 35, '158': 25, '159': 19, '160': 25, '161': 28, '162': 31, '163': 30, '164': 22, '165': 37, '166': 18, '167': 28, '168': 23, '169': 21, '170': 17, '171': 24, '172': 15, '173': 16, '174': 14, '175': 18, '176': 18, '177': 21, '178': 15, '179': 13, '180': 15, '181': 9, '182': 16, '183': 18, '184': 14, '185': 15, '186': 18, '187': 16, '188': 11, '189': 8, '190': 10, '191': 9, '192': 12, '193': 14, '194': 8, '195': 10, '196': 12, '197': 8, '198': 11, '199': 9, '200': 11, '201': 12, '202': 10, '203': 10, '204': 6, '205': 10, '206': 9, '207': 11, '208': 10, '209': 7, '210': 4, '211': 8, '212': 5, '213': 4, '214': 4, '215': 7, '216': 6, '217': 3, '218': 4, '219': 9, '220': 3, '221': 3, '222': 6, '223': 4, '224': 3, '225': 1, '226': 5, '227': 4, '228': 3, '229': 8, '230': 3, '231': 4, '232': 3, '233': 3, '234': 3, '235': 5, '236': 1, '237': 4, '238': 1, '239': 1, '242': 3, '243': 3, '244': 3, '245': 5, '246': 2, '247': 2, '248': 1, '249': 2, '250': 1, '251': 2, '252': 2, '253': 2, '254': 3, '255': 3, '257': 2, '258': 2, '259': 2, '260': 2, '261': 2, '262': 3, '263': 3, '264': 1, '266': 2, '268': 2, '271': 1, '275': 2, '276': 1, '278': 1, '281': 2, '284': 1, '290': 1, '293': 1, '294': 1, '295': 1, '297': 1, '301': 1, '302': 1, '308': 1, '318': 1, '321': 1, '326': 1}}; spellings a paper: {'min': 28, 'max': 326, 'mean': 102.748}; people a paper: {'min': 18, 'max': 303, 'mean': 90.305}
- the lists run told 822454 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 63 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_all_v3.yaml; code commit: 4fad04fa7bc285ac41239c0506137ea932a8d575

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
