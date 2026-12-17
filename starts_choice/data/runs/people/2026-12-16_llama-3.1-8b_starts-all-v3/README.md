# 2026-12-16_llama-3.1-8b_starts-all-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_llama-3.1-8b_starts-all-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 660646, 'people': 595098, 'options': 660646, 'papers_with_options': 9098, 'papers_without_spellings': 10, 'papers_where_people_differ_from_lists': 772}
- options a paper: {'min': 0, 'max': 315, 'mean': 72.535, 'papers_by_number': {'0': 10, '1': 2, '2': 1, '3': 1, '4': 1, '5': 2, '6': 2, '7': 3, '8': 4, '9': 4, '10': 1, '11': 1, '12': 7, '13': 4, '14': 4, '15': 9, '16': 9, '17': 13, '18': 9, '19': 12, '20': 13, '21': 17, '22': 19, '23': 16, '24': 24, '25': 18, '26': 36, '27': 26, '28': 27, '29': 37, '30': 54, '31': 70, '32': 60, '33': 57, '34': 65, '35': 68, '36': 65, '37': 108, '38': 105, '39': 92, '40': 119, '41': 120, '42': 126, '43': 126, '44': 132, '45': 127, '46': 162, '47': 168, '48': 138, '49': 154, '50': 181, '51': 135, '52': 149, '53': 149, '54': 149, '55': 171, '56': 141, '57': 145, '58': 150, '59': 155, '60': 152, '61': 134, '62': 134, '63': 140, '64': 130, '65': 133, '66': 146, '67': 130, '68': 112, '69': 113, '70': 105, '71': 92, '72': 111, '73': 105, '74': 79, '75': 100, '76': 105, '77': 92, '78': 89, '79': 96, '80': 83, '81': 79, '82': 88, '83': 72, '84': 68, '85': 58, '86': 73, '87': 52, '88': 69, '89': 62, '90': 65, '91': 53, '92': 48, '93': 49, '94': 49, '95': 43, '96': 46, '97': 54, '98': 51, '99': 46, '100': 35, '101': 48, '102': 35, '103': 32, '104': 41, '105': 40, '106': 40, '107': 42, '108': 36, '109': 39, '110': 43, '111': 30, '112': 29, '113': 28, '114': 31, '115': 22, '116': 31, '117': 20, '118': 30, '119': 22, '120': 28, '121': 26, '122': 37, '123': 24, '124': 16, '125': 25, '126': 18, '127': 19, '128': 16, '129': 22, '130': 22, '131': 22, '132': 19, '133': 17, '134': 17, '135': 28, '136': 20, '137': 27, '138': 12, '139': 23, '140': 10, '141': 19, '142': 14, '143': 12, '144': 11, '145': 15, '146': 13, '147': 15, '148': 23, '149': 10, '150': 7, '151': 11, '152': 11, '153': 14, '154': 11, '155': 15, '156': 8, '157': 13, '158': 9, '159': 6, '160': 5, '161': 7, '162': 3, '163': 3, '164': 4, '165': 6, '166': 6, '167': 2, '168': 2, '169': 9, '170': 8, '171': 8, '172': 5, '173': 8, '174': 5, '175': 4, '176': 5, '177': 9, '178': 4, '179': 3, '180': 7, '181': 6, '182': 4, '183': 3, '184': 5, '185': 5, '186': 4, '187': 6, '188': 4, '189': 8, '190': 2, '191': 3, '192': 4, '193': 2, '194': 4, '195': 2, '196': 3, '197': 7, '198': 1, '199': 2, '200': 1, '201': 2, '202': 2, '203': 2, '204': 4, '205': 1, '206': 1, '207': 4, '208': 3, '209': 1, '210': 5, '212': 2, '213': 3, '214': 2, '215': 2, '217': 1, '219': 3, '221': 1, '223': 1, '224': 5, '225': 1, '228': 2, '229': 1, '230': 3, '232': 2, '233': 1, '234': 3, '236': 1, '237': 2, '239': 1, '240': 3, '246': 2, '247': 2, '248': 1, '251': 1, '255': 1, '256': 1, '262': 1, '275': 1, '287': 2, '288': 1, '297': 1, '298': 1, '315': 1}}; spellings a paper: {'min': 0, 'max': 315, 'mean': 72.535}; people a paper: {'min': 0, 'max': 271, 'mean': 65.338}
- the lists run told 594837 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 772 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_all_v3_llama8b.yaml; code commit: bf2813b62b0b842f2ef2dc8db9dcfe5a96b70a7a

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
