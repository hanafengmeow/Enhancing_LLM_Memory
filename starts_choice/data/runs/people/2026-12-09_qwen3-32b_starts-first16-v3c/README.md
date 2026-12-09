# 2026-12-09_qwen3-32b_starts-first16-v3c

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-09_qwen3-32b_starts-first16-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 510744, 'people': 458285, 'options': 510744, 'papers_with_options': 9108, 'papers_without_spellings': 0, 'papers_where_people_differ_from_lists': 27}
- options a paper: {'min': 13, 'max': 207, 'mean': 56.076, 'papers_by_number': {'13': 1, '14': 1, '15': 3, '16': 3, '17': 5, '18': 8, '19': 5, '20': 19, '21': 22, '22': 23, '23': 23, '24': 39, '25': 44, '26': 80, '27': 95, '28': 126, '29': 143, '30': 180, '31': 165, '32': 215, '33': 214, '34': 224, '35': 220, '36': 204, '37': 210, '38': 195, '39': 187, '40': 218, '41': 180, '42': 211, '43': 184, '44': 186, '45': 181, '46': 169, '47': 168, '48': 151, '49': 170, '50': 171, '51': 160, '52': 146, '53': 148, '54': 146, '55': 129, '56': 152, '57': 138, '58': 123, '59': 104, '60': 118, '61': 96, '62': 100, '63': 101, '64': 101, '65': 92, '66': 96, '67': 90, '68': 84, '69': 82, '70': 88, '71': 84, '72': 74, '73': 75, '74': 78, '75': 76, '76': 66, '77': 75, '78': 69, '79': 71, '80': 67, '81': 63, '82': 66, '83': 70, '84': 49, '85': 40, '86': 50, '87': 48, '88': 58, '89': 37, '90': 57, '91': 35, '92': 35, '93': 49, '94': 37, '95': 37, '96': 32, '97': 39, '98': 32, '99': 27, '100': 28, '101': 28, '102': 21, '103': 26, '104': 24, '105': 22, '106': 25, '107': 22, '108': 18, '109': 18, '110': 12, '111': 17, '112': 14, '113': 17, '114': 14, '115': 22, '116': 12, '117': 13, '118': 13, '119': 9, '120': 15, '121': 12, '122': 9, '123': 9, '124': 9, '125': 7, '126': 8, '127': 4, '128': 8, '129': 7, '130': 7, '131': 7, '132': 5, '133': 7, '134': 5, '135': 8, '136': 6, '137': 2, '138': 4, '139': 4, '140': 5, '141': 2, '142': 2, '143': 4, '144': 1, '145': 1, '146': 2, '147': 4, '148': 3, '149': 1, '150': 2, '151': 2, '152': 2, '153': 4, '154': 2, '156': 1, '158': 1, '159': 2, '160': 5, '163': 1, '165': 1, '170': 2, '173': 2, '174': 1, '177': 1, '179': 1, '200': 1, '207': 1}}; spellings a paper: {'min': 13, 'max': 207, 'mean': 56.076}; people a paper: {'min': 6, 'max': 193, 'mean': 50.317}
- the lists run told 458262 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 27 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first16_v3.yaml; code commit: 4fad04fa7bc285ac41239c0506137ea932a8d575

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
