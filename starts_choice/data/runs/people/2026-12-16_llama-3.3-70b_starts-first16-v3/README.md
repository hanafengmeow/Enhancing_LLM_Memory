# 2026-12-16_llama-3.3-70b_starts-first16-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_llama-3.3-70b_starts-first16-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 671522, 'people': 618206, 'options': 671522, 'papers_with_options': 9108, 'papers_without_spellings': 0, 'papers_where_people_differ_from_lists': 8}
- options a paper: {'min': 8, 'max': 254, 'mean': 73.729, 'papers_by_number': {'8': 1, '10': 1, '12': 1, '13': 1, '14': 1, '15': 6, '16': 3, '17': 3, '18': 6, '19': 12, '20': 12, '21': 15, '22': 16, '23': 18, '24': 26, '25': 20, '26': 25, '27': 42, '28': 38, '29': 72, '30': 70, '31': 87, '32': 84, '33': 95, '34': 114, '35': 130, '36': 121, '37': 130, '38': 130, '39': 156, '40': 168, '41': 138, '42': 156, '43': 150, '44': 140, '45': 130, '46': 163, '47': 139, '48': 151, '49': 144, '50': 144, '51': 135, '52': 141, '53': 129, '54': 129, '55': 109, '56': 140, '57': 113, '58': 111, '59': 109, '60': 112, '61': 104, '62': 104, '63': 107, '64': 87, '65': 86, '66': 80, '67': 94, '68': 73, '69': 99, '70': 83, '71': 97, '72': 72, '73': 65, '74': 82, '75': 84, '76': 82, '77': 78, '78': 74, '79': 72, '80': 96, '81': 72, '82': 82, '83': 69, '84': 63, '85': 55, '86': 63, '87': 61, '88': 54, '89': 51, '90': 67, '91': 48, '92': 71, '93': 61, '94': 51, '95': 62, '96': 60, '97': 51, '98': 34, '99': 46, '100': 49, '101': 48, '102': 50, '103': 44, '104': 50, '105': 40, '106': 46, '107': 48, '108': 38, '109': 34, '110': 42, '111': 39, '112': 40, '113': 29, '114': 41, '115': 27, '116': 29, '117': 32, '118': 38, '119': 31, '120': 39, '121': 33, '122': 41, '123': 33, '124': 33, '125': 22, '126': 17, '127': 24, '128': 32, '129': 18, '130': 21, '131': 25, '132': 37, '133': 26, '134': 23, '135': 25, '136': 23, '137': 23, '138': 17, '139': 23, '140': 22, '141': 14, '142': 15, '143': 17, '144': 20, '145': 20, '146': 18, '147': 16, '148': 24, '149': 8, '150': 13, '151': 16, '152': 16, '153': 13, '154': 12, '155': 15, '156': 11, '157': 16, '158': 13, '159': 16, '160': 10, '161': 7, '162': 14, '163': 17, '164': 9, '165': 13, '166': 10, '167': 9, '168': 12, '169': 12, '170': 7, '171': 10, '172': 17, '173': 9, '174': 9, '175': 8, '176': 4, '177': 3, '178': 7, '179': 3, '180': 4, '181': 4, '182': 4, '183': 4, '184': 9, '185': 2, '186': 7, '187': 4, '188': 6, '189': 2, '190': 2, '191': 7, '192': 5, '193': 8, '194': 7, '195': 3, '196': 5, '198': 3, '199': 4, '200': 3, '201': 2, '202': 6, '203': 3, '204': 1, '205': 5, '206': 1, '207': 1, '208': 5, '210': 1, '211': 1, '212': 2, '213': 1, '214': 4, '215': 1, '216': 2, '217': 1, '218': 1, '219': 2, '220': 1, '221': 3, '222': 1, '223': 3, '224': 1, '225': 1, '226': 1, '227': 1, '254': 1}}; spellings a paper: {'min': 8, 'max': 254, 'mean': 73.729}; people a paper: {'min': 5, 'max': 224, 'mean': 67.875}
- the lists run told 618212 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 8 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first16_v3_llama70b.yaml; code commit: d66fcc03982ad269d1f834174e32054883f5dcb6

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
