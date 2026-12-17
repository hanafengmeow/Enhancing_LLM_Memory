# 2026-12-16_mistral-small-3.2-24b_starts-first16-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_mistral-small-3.2-24b_starts-first16-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 527148, 'people': 488645, 'options': 527148, 'papers_with_options': 9106, 'papers_without_spellings': 2, 'papers_where_people_differ_from_lists': 118}
- options a paper: {'min': 0, 'max': 200, 'mean': 57.877, 'papers_by_number': {'0': 2, '10': 1, '13': 1, '14': 2, '15': 3, '16': 1, '18': 5, '19': 9, '20': 16, '21': 15, '22': 22, '23': 22, '24': 42, '25': 45, '26': 73, '27': 101, '28': 117, '29': 117, '30': 131, '31': 157, '32': 188, '33': 226, '34': 197, '35': 211, '36': 226, '37': 205, '38': 221, '39': 198, '40': 178, '41': 185, '42': 206, '43': 207, '44': 190, '45': 186, '46': 162, '47': 188, '48': 181, '49': 159, '50': 153, '51': 170, '52': 130, '53': 142, '54': 131, '55': 136, '56': 117, '57': 95, '58': 130, '59': 122, '60': 105, '61': 123, '62': 102, '63': 97, '64': 100, '65': 88, '66': 91, '67': 95, '68': 101, '69': 102, '70': 70, '71': 85, '72': 79, '73': 69, '74': 82, '75': 87, '76': 67, '77': 58, '78': 56, '79': 69, '80': 63, '81': 53, '82': 56, '83': 63, '84': 56, '85': 48, '86': 47, '87': 47, '88': 53, '89': 60, '90': 45, '91': 27, '92': 47, '93': 29, '94': 47, '95': 41, '96': 39, '97': 30, '98': 24, '99': 28, '100': 28, '101': 33, '102': 21, '103': 26, '104': 30, '105': 23, '106': 24, '107': 22, '108': 28, '109': 17, '110': 34, '111': 21, '112': 19, '113': 19, '114': 14, '115': 17, '116': 13, '117': 13, '118': 13, '119': 16, '120': 7, '121': 14, '122': 8, '123': 14, '124': 10, '125': 11, '126': 13, '127': 20, '128': 13, '129': 14, '130': 11, '131': 6, '132': 9, '133': 10, '134': 7, '135': 5, '136': 5, '137': 7, '138': 6, '139': 3, '140': 6, '141': 10, '142': 9, '143': 6, '144': 7, '145': 3, '146': 8, '147': 6, '148': 1, '149': 4, '150': 6, '151': 3, '152': 3, '153': 6, '154': 2, '155': 3, '156': 1, '157': 2, '159': 7, '160': 3, '161': 2, '162': 3, '163': 2, '164': 1, '165': 3, '166': 2, '167': 1, '168': 1, '169': 3, '170': 1, '172': 1, '173': 3, '174': 2, '175': 1, '176': 1, '177': 1, '179': 1, '180': 1, '185': 1, '186': 1, '189': 1, '195': 1, '197': 2, '200': 1}}; spellings a paper: {'min': 0, 'max': 200, 'mean': 57.877}; people a paper: {'min': 0, 'max': 186, 'mean': 53.65}
- the lists run told 488584 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 118 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first16_v3_mistral24b.yaml; code commit: d66fcc03982ad269d1f834174e32054883f5dcb6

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
