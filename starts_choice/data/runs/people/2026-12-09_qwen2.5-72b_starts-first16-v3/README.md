# 2026-12-09_qwen2.5-72b_starts-first16-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-09_qwen2.5-72b_starts-first16-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 589979, 'people': 540204, 'options': 589979, 'papers_with_options': 9107, 'papers_without_spellings': 1, 'papers_where_people_differ_from_lists': 2}
- options a paper: {'min': 0, 'max': 210, 'mean': 64.776, 'papers_by_number': {'0': 1, '12': 1, '13': 1, '14': 2, '15': 3, '16': 6, '17': 6, '18': 13, '19': 10, '20': 20, '21': 27, '22': 29, '23': 34, '24': 55, '25': 80, '26': 94, '27': 134, '28': 122, '29': 148, '30': 166, '31': 185, '32': 177, '33': 177, '34': 201, '35': 175, '36': 179, '37': 172, '38': 152, '39': 148, '40': 160, '41': 151, '42': 147, '43': 141, '44': 145, '45': 138, '46': 102, '47': 132, '48': 123, '49': 141, '50': 109, '51': 130, '52': 85, '53': 107, '54': 121, '55': 113, '56': 99, '57': 90, '58': 80, '59': 105, '60': 80, '61': 82, '62': 101, '63': 96, '64': 75, '65': 80, '66': 92, '67': 94, '68': 80, '69': 69, '70': 65, '71': 67, '72': 84, '73': 72, '74': 79, '75': 81, '76': 56, '77': 71, '78': 59, '79': 67, '80': 59, '81': 70, '82': 56, '83': 62, '84': 54, '85': 66, '86': 73, '87': 54, '88': 47, '89': 55, '90': 49, '91': 64, '92': 50, '93': 52, '94': 60, '95': 57, '96': 56, '97': 46, '98': 42, '99': 48, '100': 56, '101': 35, '102': 36, '103': 44, '104': 40, '105': 45, '106': 32, '107': 38, '108': 33, '109': 44, '110': 42, '111': 32, '112': 42, '113': 33, '114': 33, '115': 38, '116': 40, '117': 38, '118': 34, '119': 28, '120': 26, '121': 24, '122': 40, '123': 24, '124': 31, '125': 28, '126': 16, '127': 21, '128': 20, '129': 16, '130': 20, '131': 22, '132': 19, '133': 24, '134': 19, '135': 21, '136': 21, '137': 14, '138': 24, '139': 16, '140': 16, '141': 14, '142': 12, '143': 9, '144': 13, '145': 10, '146': 12, '147': 12, '148': 9, '149': 10, '150': 13, '151': 6, '152': 8, '153': 8, '154': 10, '155': 11, '156': 8, '157': 6, '158': 5, '159': 5, '160': 5, '161': 4, '162': 10, '163': 1, '164': 2, '165': 6, '166': 6, '167': 5, '168': 4, '169': 2, '170': 2, '171': 4, '172': 2, '173': 7, '174': 3, '175': 3, '176': 1, '177': 4, '178': 2, '180': 3, '181': 3, '182': 1, '183': 1, '184': 4, '185': 1, '188': 1, '189': 1, '190': 1, '191': 1, '192': 1, '195': 2, '205': 1, '210': 1}}; spellings a paper: {'min': 0, 'max': 210, 'mean': 64.776}; people a paper: {'min': 0, 'max': 191, 'mean': 59.311}
- the lists run told 540204 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 2 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first16_v3_72b.yaml; code commit: f01a44b72b851e1234782ef03b3ee55e6726b72c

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
