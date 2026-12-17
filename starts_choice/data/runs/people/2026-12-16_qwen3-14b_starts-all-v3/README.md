# 2026-12-16_qwen3-14b_starts-all-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_qwen3-14b_starts-all-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 926546, 'people': 764198, 'options': 926546, 'papers_with_options': 9107, 'papers_without_spellings': 1, 'papers_where_people_differ_from_lists': 52}
- options a paper: {'min': 0, 'max': 330, 'mean': 101.729, 'papers_by_number': {'0': 1, '3': 1, '12': 1, '27': 2, '29': 2, '30': 2, '31': 1, '32': 3, '33': 2, '34': 3, '35': 5, '36': 7, '37': 8, '38': 11, '39': 16, '40': 13, '41': 19, '42': 26, '43': 34, '44': 38, '45': 34, '46': 36, '47': 45, '48': 55, '49': 57, '50': 58, '51': 76, '52': 82, '53': 94, '54': 100, '55': 99, '56': 108, '57': 114, '58': 110, '59': 106, '60': 111, '61': 128, '62': 119, '63': 121, '64': 127, '65': 130, '66': 126, '67': 124, '68': 109, '69': 126, '70': 114, '71': 121, '72': 113, '73': 104, '74': 104, '75': 115, '76': 106, '77': 115, '78': 110, '79': 105, '80': 85, '81': 95, '82': 119, '83': 79, '84': 112, '85': 105, '86': 104, '87': 78, '88': 76, '89': 81, '90': 77, '91': 85, '92': 77, '93': 66, '94': 82, '95': 61, '96': 77, '97': 73, '98': 65, '99': 74, '100': 65, '101': 60, '102': 57, '103': 67, '104': 57, '105': 57, '106': 44, '107': 56, '108': 60, '109': 74, '110': 50, '111': 55, '112': 51, '113': 49, '114': 43, '115': 56, '116': 47, '117': 52, '118': 46, '119': 34, '120': 53, '121': 42, '122': 46, '123': 55, '124': 40, '125': 48, '126': 46, '127': 33, '128': 41, '129': 53, '130': 53, '131': 39, '132': 45, '133': 47, '134': 40, '135': 33, '136': 48, '137': 45, '138': 45, '139': 32, '140': 28, '141': 41, '142': 39, '143': 39, '144': 42, '145': 33, '146': 33, '147': 34, '148': 25, '149': 47, '150': 36, '151': 25, '152': 31, '153': 30, '154': 29, '155': 37, '156': 21, '157': 23, '158': 25, '159': 19, '160': 33, '161': 22, '162': 32, '163': 24, '164': 33, '165': 31, '166': 24, '167': 17, '168': 22, '169': 22, '170': 20, '171': 29, '172': 28, '173': 30, '174': 14, '175': 13, '176': 10, '177': 22, '178': 10, '179': 17, '180': 22, '181': 25, '182': 13, '183': 20, '184': 19, '185': 12, '186': 25, '187': 19, '188': 15, '189': 9, '190': 18, '191': 13, '192': 11, '193': 17, '194': 18, '195': 16, '196': 7, '197': 10, '198': 8, '199': 12, '200': 8, '201': 13, '202': 11, '203': 13, '204': 13, '205': 6, '206': 13, '207': 11, '208': 8, '209': 12, '210': 10, '211': 7, '212': 10, '213': 10, '214': 9, '215': 5, '216': 9, '217': 9, '218': 10, '219': 8, '220': 4, '221': 2, '222': 12, '223': 2, '225': 6, '226': 2, '227': 10, '228': 5, '229': 5, '230': 2, '231': 6, '232': 4, '233': 5, '234': 7, '235': 3, '237': 4, '238': 3, '239': 2, '240': 5, '241': 1, '242': 3, '243': 2, '244': 3, '245': 5, '246': 3, '247': 7, '248': 2, '249': 2, '250': 3, '251': 2, '252': 6, '253': 4, '254': 2, '255': 1, '257': 2, '258': 1, '259': 1, '260': 4, '261': 2, '262': 1, '264': 1, '265': 1, '266': 1, '267': 1, '268': 3, '269': 3, '270': 1, '271': 2, '273': 2, '274': 1, '276': 1, '278': 1, '281': 3, '282': 1, '283': 1, '285': 1, '286': 1, '287': 1, '288': 1, '294': 2, '297': 2, '303': 2, '306': 1, '313': 1, '330': 1}}; spellings a paper: {'min': 0, 'max': 330, 'mean': 101.729}; people a paper: {'min': 0, 'max': 299, 'mean': 83.904}
- the lists run told 764221 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 52 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_all_v3_qwen14b.yaml; code commit: c08aea59722b1db034ba492cf147c137e8fd1200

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
