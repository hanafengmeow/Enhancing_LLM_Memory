# 2026-12-09_qwen3-32b_starts-all-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings of the options of a lists run, one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-01_qwen3-32b_starts-all-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names of the paper's options of the lists run, in the order first written (the options by number, each option's names in the order written), each as the lists run wrote it; the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates of the paper's pool that wrote the spelling: the members of every option of the lists run that shows it, each candidate counted once
- written: {'papers': 9108, 'spellings': 932534, 'people': 822497, 'options': 932534, 'papers_with_options': 9108, 'papers_without_spellings': 0, 'papers_where_people_differ_from_lists': 64}
- options a paper: {'min': 18, 'max': 326, 'mean': 102.386, 'papers_by_number': {'18': 1, '27': 2, '28': 2, '30': 1, '31': 2, '32': 4, '33': 5, '34': 4, '35': 4, '36': 4, '37': 1, '38': 7, '39': 17, '40': 8, '41': 10, '42': 6, '43': 15, '44': 20, '45': 20, '46': 23, '47': 25, '48': 34, '49': 33, '50': 46, '51': 59, '52': 61, '53': 70, '54': 66, '55': 71, '56': 83, '57': 84, '58': 95, '59': 101, '60': 98, '61': 118, '62': 106, '63': 111, '64': 129, '65': 134, '66': 118, '67': 111, '68': 106, '69': 131, '70': 137, '71': 102, '72': 137, '73': 127, '74': 105, '75': 116, '76': 109, '77': 101, '78': 101, '79': 91, '80': 97, '81': 124, '82': 99, '83': 115, '84': 84, '85': 109, '86': 106, '87': 94, '88': 100, '89': 94, '90': 90, '91': 88, '92': 78, '93': 100, '94': 99, '95': 79, '96': 83, '97': 90, '98': 74, '99': 100, '100': 87, '101': 82, '102': 90, '103': 80, '104': 80, '105': 67, '106': 63, '107': 70, '108': 61, '109': 69, '110': 57, '111': 71, '112': 63, '113': 76, '114': 53, '115': 64, '116': 60, '117': 51, '118': 54, '119': 63, '120': 52, '121': 48, '122': 49, '123': 60, '124': 53, '125': 47, '126': 45, '127': 53, '128': 55, '129': 44, '130': 42, '131': 51, '132': 52, '133': 36, '134': 56, '135': 43, '136': 44, '137': 35, '138': 52, '139': 32, '140': 26, '141': 39, '142': 27, '143': 44, '144': 41, '145': 34, '146': 38, '147': 40, '148': 28, '149': 35, '150': 27, '151': 26, '152': 35, '153': 36, '154': 38, '155': 30, '156': 33, '157': 33, '158': 26, '159': 19, '160': 25, '161': 27, '162': 32, '163': 32, '164': 21, '165': 35, '166': 18, '167': 29, '168': 23, '169': 20, '170': 17, '171': 25, '172': 14, '173': 16, '174': 16, '175': 19, '176': 16, '177': 21, '178': 14, '179': 13, '180': 16, '181': 8, '182': 17, '183': 19, '184': 14, '185': 14, '186': 17, '187': 17, '188': 10, '189': 9, '190': 10, '191': 9, '192': 11, '193': 14, '194': 8, '195': 10, '196': 13, '197': 9, '198': 10, '199': 11, '200': 10, '201': 14, '202': 6, '203': 10, '204': 6, '205': 10, '206': 9, '207': 12, '208': 9, '209': 7, '210': 4, '211': 8, '212': 5, '213': 4, '214': 4, '215': 7, '216': 6, '217': 3, '218': 4, '219': 9, '220': 3, '221': 3, '222': 6, '223': 4, '224': 3, '225': 1, '226': 5, '227': 4, '228': 3, '229': 8, '230': 3, '231': 4, '232': 3, '233': 3, '234': 3, '235': 5, '236': 1, '237': 4, '238': 1, '239': 1, '242': 3, '243': 3, '244': 3, '245': 5, '246': 2, '247': 2, '248': 1, '249': 2, '250': 1, '251': 2, '252': 2, '253': 2, '254': 3, '255': 3, '257': 2, '258': 2, '259': 2, '260': 2, '261': 2, '262': 3, '263': 3, '264': 1, '266': 2, '268': 2, '271': 1, '275': 2, '276': 1, '278': 1, '281': 2, '284': 1, '290': 1, '293': 1, '294': 1, '295': 1, '297': 1, '301': 1, '302': 1, '308': 1, '318': 1, '321': 1, '326': 1}}; spellings a paper: {'min': 18, 'max': 326, 'mean': 102.386}; people a paper: {'min': 18, 'max': 303, 'mean': 90.305}
- the lists run told 822454 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the options' names only: 64 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_all_v3.yaml; code commit: adc9f3a9d34c9f5e475943e8c00ea1e0f2fe9773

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
