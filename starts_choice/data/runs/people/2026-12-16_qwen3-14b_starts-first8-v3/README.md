# 2026-12-16_qwen3-14b_starts-first8-v3

starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one spelling an option of the names question, nothing merged. Nothing is scored against the true authors and nothing is chosen here.

- status: complete; papers: 9108; lists run: lists/2026-12-16_qwen3-14b_starts-first8-v3
- spellings shown: all (all: every spelling, in the order first written; a number k: the k spellings written by the most candidates); ranked by: None
- the spellings: every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order first written (the options by number; within an option first the shown candidate's names, then the other members' by candidate number, each in the order written); candidates in a flagged list or in no option stay out, and so does a member's spelling that carries a format flag the lists run excluded (settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded and changes nothing shown
- the people rule (the recorded person of each spelling): one person = spellings the prior matcher matches at level 1-4 either way round, its swap and surname-first rescues included; each spelling joins the first person whose first spelling it matches (spellings in sample order, then answer order); two names of one person in one answer stay two
- the count rule: candidates = the candidates in an option of the lists run that wrote that exact spelling themselves (their names in candidates.jsonl), each counted once; lists = the options whose members wrote it
- written: {'papers': 9108, 'spellings': 278398, 'people': 242253, 'options': 278398, 'papers_with_options': 9100, 'papers_without_spellings': 8, 'papers_where_people_differ_from_lists': 6}
- options a paper: {'min': 0, 'max': 108, 'mean': 30.566, 'papers_by_number': {'0': 8, '2': 1, '3': 6, '4': 2, '5': 4, '6': 9, '7': 11, '8': 22, '9': 32, '10': 45, '11': 79, '12': 117, '13': 199, '14': 242, '15': 330, '16': 381, '17': 394, '18': 391, '19': 356, '20': 362, '21': 340, '22': 327, '23': 310, '24': 309, '25': 302, '26': 210, '27': 235, '28': 206, '29': 193, '30': 173, '31': 175, '32': 174, '33': 134, '34': 151, '35': 153, '36': 131, '37': 116, '38': 126, '39': 109, '40': 116, '41': 126, '42': 109, '43': 99, '44': 105, '45': 95, '46': 90, '47': 89, '48': 78, '49': 75, '50': 83, '51': 76, '52': 67, '53': 75, '54': 64, '55': 59, '56': 60, '57': 60, '58': 48, '59': 50, '60': 53, '61': 37, '62': 42, '63': 37, '64': 35, '65': 29, '66': 30, '67': 30, '68': 29, '69': 32, '70': 21, '71': 22, '72': 24, '73': 19, '74': 15, '75': 19, '76': 16, '77': 17, '78': 7, '79': 8, '80': 11, '81': 12, '82': 9, '83': 4, '84': 7, '85': 2, '86': 4, '87': 4, '88': 8, '89': 3, '90': 3, '91': 3, '92': 3, '93': 2, '94': 2, '95': 2, '96': 4, '97': 6, '99': 4, '100': 1, '101': 1, '103': 1, '108': 1}}; spellings a paper: {'min': 0, 'max': 108, 'mean': 30.566}; people a paper: {'min': 0, 'max': 96, 'mean': 26.598}
- the lists run told 242253 people apart in the same options, over every spelling of every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: 6 papers have another number of people here (information, not an error)
- inputs: starts_choice/data/inputs/papers_build_v3.jsonl (f1b5761a), starts_choice/data/inputs/papers_tune_v3.jsonl (742539cc), starts_choice/data/inputs/papers_test_v3.jsonl (b5ee3e98)
- experiment file: starts_choice/config/experiments/people_starts_first8_v3_qwen14b.yaml; code commit: c08aea59722b1db034ba492cf147c137e8fd1200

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
