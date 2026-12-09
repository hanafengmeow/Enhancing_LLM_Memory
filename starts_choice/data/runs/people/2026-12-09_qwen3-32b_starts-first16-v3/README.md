# 2026-12-09_qwen3-32b_starts-first16-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings of the options of a lists run, one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-09_qwen3-32b_starts-first16-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names of the paper's options of the lists run, in the order first written (the options by number, each option's names in the order written), each as the lists run wrote it; the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates of the paper's pool that wrote the spelling: the members of every option of the lists run that shows it, each candidate counted once
- written: {'papers': 9108, 'spellings': 509241, 'people': 458285, 'options': 509241, 'papers_with_options': 9108, 'papers_without_spellings': 0, 'papers_where_people_differ_from_lists': 27}
- options a paper: {'min': 6, 'max': 207, 'mean': 55.911, 'papers_by_number': {'6': 1, '10': 1, '11': 1, '12': 1, '13': 3, '14': 4, '15': 3, '16': 6, '17': 7, '18': 10, '19': 13, '20': 29, '21': 15, '22': 29, '23': 30, '24': 52, '25': 43, '26': 91, '27': 102, '28': 137, '29': 149, '30': 171, '31': 157, '32': 210, '33': 218, '34': 210, '35': 208, '36': 197, '37': 212, '38': 193, '39': 179, '40': 216, '41': 182, '42': 200, '43': 185, '44': 181, '45': 173, '46': 173, '47': 170, '48': 157, '49': 167, '50': 165, '51': 165, '52': 141, '53': 150, '54': 144, '55': 131, '56': 154, '57': 130, '58': 124, '59': 103, '60': 120, '61': 99, '62': 97, '63': 104, '64': 96, '65': 92, '66': 94, '67': 91, '68': 85, '69': 81, '70': 89, '71': 87, '72': 71, '73': 76, '74': 76, '75': 74, '76': 66, '77': 75, '78': 69, '79': 71, '80': 68, '81': 63, '82': 66, '83': 69, '84': 48, '85': 40, '86': 50, '87': 48, '88': 58, '89': 38, '90': 57, '91': 35, '92': 36, '93': 49, '94': 36, '95': 37, '96': 31, '97': 39, '98': 32, '99': 27, '100': 30, '101': 27, '102': 21, '103': 25, '104': 24, '105': 23, '106': 24, '107': 22, '108': 18, '109': 18, '110': 12, '111': 18, '112': 13, '113': 17, '114': 14, '115': 23, '116': 12, '117': 12, '118': 13, '119': 9, '120': 15, '121': 12, '122': 9, '123': 9, '124': 9, '125': 7, '126': 8, '127': 4, '128': 8, '129': 7, '130': 7, '131': 7, '132': 5, '133': 7, '134': 5, '135': 8, '136': 6, '137': 2, '138': 4, '139': 4, '140': 5, '141': 2, '142': 2, '143': 4, '144': 1, '145': 1, '146': 2, '147': 4, '148': 3, '149': 1, '150': 2, '151': 2, '152': 2, '153': 4, '154': 2, '156': 1, '158': 1, '159': 2, '160': 5, '163': 1, '165': 1, '170': 2, '173': 2, '174': 1, '177': 1, '179': 1, '200': 1, '207': 1}}; spellings a paper: {'min': 6, 'max': 207, 'mean': 55.911}; people a paper: {'min': 6, 'max': 193, 'mean': 50.317}
- the lists run told 458262 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the options' names only: 27 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first16_v3.yaml; code commit: df1df9587db87a7a9f36cbab280a644e31f4517e

## Files

`options.jsonl.gz`, one row per paper and shown spelling:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `option` | the option's number within its paper, from 1, in the order the spellings are shown (show all: the order first written; show k: the order of their ranks) |
| `text` | the option as a question shows it: the spelling, on one line with single spaces, without a final full stop and without ';', as the lists run wrote it |
| `names` | [text], a list of one name: the column a lists run's option has, so later code reads list options and name options alike |
| `spelling` | the spelling's number within the paper, from 0, in the order first written (spellings.jsonl) |
| `person` | the spelling's person within the paper, from 0, in the order first written (shared_core.authorship.people, rule A, over the paper's spellings): recorded for later counts, never used for what is shown; two spellings with one person are two options |
| `candidates` | how many candidates of the paper's pool wrote the spelling (COUNT_RULE) |
| `lists` | the numbers of the options of the lists run (its options.jsonl) that show the spelling, ascending |

`spellings.jsonl.gz`, one row per paper and spelling, shown or not, in the order first written:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `spelling` | the spelling's number within the paper, from 0, in the order first written |
| `name` | the spelling as the lists run wrote it |
| `person` | the spelling's person within the paper, from 0, in the order first written (shared_core.authorship.people, rule A, over the paper's spellings): recorded for later counts, never used for what is shown; two spellings with one person are two options |
| `candidates` | how many candidates of the paper's pool wrote the spelling (COUNT_RULE) |
| `lists` | the numbers of the options of the lists run (its options.jsonl) that show the spelling, ascending |
| `rank` | the spelling's rank within the paper, from 1: the most candidates first, a tie in the order first written |
| `option` | the spelling's number in options.jsonl; null when it is not shown |
