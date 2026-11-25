# answer: the GPU step of starts_choice

For each paper of the input file: two pools of candidate answers, the forward score of every distinct answer, and one
choice question per pool of an asked size (docs/designdoc.md). The arms see a paper without its true authors
(`cohort.method_view`; an arm given the gold part refuses). No answer is scored against the true authors here. Every raw measurement the step computes is stored (data.md): the
token ids of each forced start's answer, the log p of every scored token, and each option order's read-out of a choice
question, so another reading needs no new GPU run.

| Pool | What it holds |
|---|---|
| starts (the method) | the `n_starts` most likely distinct first answer tokens of the open question, each forced and continued greedily |
| ordinary (the comparator) | the paper's first `n_ordinary` stored samples (T = 0.7, gen-select's sample run), reused as stored |

Each pool is cut to its first k candidates for every k of `prefix_ks` and named `<arm>@<k>` (`starts@8`).

| File | What |
|---|---|
| `pipeline.py` | `run_answer`: the experiment file, the input rows (or one shard of them), the pools, the rows, the run record; the test part's rules |
| `cohort.py` | the input rows: how `scripts/answer/build_inputs.py` builds them, how they are read, the gold-free view |
| `arms.py` | the two pools |
| `generate.py` | the model calls: greedy continuations, the most likely answer starts, the log probabilities of a given continuation |
| `selectors.py` | a pool's distinct answers, their forward scores, the options of its choice question |
| `choice.py` | the choice question: its prompt, its seeded option orders, the letter read-out mapped back to the options |
| `results.py` | the names, every column, the loaders of one run and of a set of shard runs, the run's README |

Reads: `data/inputs/<papers>` (the experiment file's `papers`; `manifest.csv` gives its sources). One row per paper:
`paper_id`, `title`, `year`, `field`, `citation_bin`, `block_id`, `group`, `part`, `question` (the open question in the
chat template), `greedy_text` and `greedy_finish` (Step 1's stored greedy answer), `ordinary_samples` (the first stored
samples: `sample_index`, `text`, `finish_reason`, `n_tokens`) and, apart, `gold: {authors}`.

Writes: `data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/` with `candidates.jsonl.gz`, `answers.jsonl.gz`,
`choices.jsonl.gz`, `run.json`, `README.md`. Read by the evaluate step through `results.load_shards`.

## Shards

`--shard i/n` answers papers i, i+n, i+2n, ... of the input file (file order, counted from 1) into a run of its own, tag
`<tag>-s<i>of<n>`, complete by itself; its `run.json` records the shard (`settings.shard`), the part and the input's
sha256. Nothing merges the shards: the evaluate step reads them as one after checking them. A run is not resumable: a
job that was cut starts its shard again (the same day: the same folder; another day: a new folder, the cut one stays
`started` and is ignored by the evaluate step).

## Metrics

`candidates.jsonl.gz`, one row per paper, pool and candidate:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `candidate` | the candidate's place in its pool, from 0 (ordinary: the sample index; starts: the start's place by probability) |
| `arm` | the pool, `<arm>@<k>`: ordinary or starts, cut to its first k candidates (every k of `prefix_ks`) |
| `text` | the candidate answer (ordinary: the stored sample as generated; starts: the forced first token and its greedy continuation) |
| `finish_reason` | stop (the model ended the answer) or length (cut at `max_new_tokens`) |
| `prompt_tokens` | tokens of the prompt the candidate was generated from (starts: the question and the forced token) |
| `new_tokens` | tokens generated for it, the end-of-turn token counted when the answer stopped by itself (starts: the forced token counted) |
| `start` | starts only: the forced first token `{token_id, text, logp, rank}` (`logp`: its log probability after the question; `rank`: its place in the whole vocabulary, 1 = the most likely); null for ordinary |
| `cue` | always null (the routes study's cue arm is not part of this experiment; the key stays so a row equals the tune run's) |
| `sample_index` | ordinary only: the stored sample's index in gen-select's sample run |
| `overhead_tokens` | tokens of the pool's shared pass per paper (starts: the question, read once for the first-token probabilities; ordinary: 0) |
| `token_ids` | starts only: the token ids the text is decoded from, the forced token first, then the generated ones up to the end-of-turn token (not included); the stored ordinary samples hold no ids |

`answers.jsonl.gz`, one row per paper, pool and distinct answer (two candidates are the same answer when their names,
written "initial. surname", agree in order; a candidate without a name is no answer):

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `arm` | the pool (`<arm>@<k>`), or greedy: the stored greedy answer, the reference |
| `answer` | the distinct answer's place in its pool, in first-written order, from 0 |
| `key` | which answer it is: the keys (surname_initial) of its names as an option shows them, in order |
| `text` | the text of the first candidate that wrote it |
| `finish_reason` | that candidate's finish reason |
| `count` | how many of the pool's candidates wrote it (the selector count) |
| `members` | which candidates wrote it (their places in the pool) |
| `overhead_tokens` | as in `candidates.jsonl.gz` (greedy: 0) |
| `forward_sum` | log p(the text + the end-of-turn token given the open question), summed over tokens (the selector forward_sum) |
| `forward_mean` | the same per token (the selector forward_mean) |
| `tokens` | tokens of that scoring pass: the question, the text and the end-of-turn token |
| `token_logps` | the log p of every scored token in order: the text's tokens, then the end-of-turn token (`forward_sum` is their sum, `forward_mean` their mean) |

`choices.jsonl.gz`, one row per choice question asked (a pool whose size is in `choice_ks` and that holds at least two
options that look different):

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `arm` | the pool the question was asked about |
| `answer_index` | the distinct answers shown as options, as their places in `answers.jsonl.gz`: by count, then first written, at most `choice_max_options`, look-alike options left out |
| `probs` | per option (in `answer_index` order) its probability, renormalised over the shown letters and averaged over the option orders |
| `orders` | the option orders asked: per order the options (places in `answer_index`) in letter order A, B, ... |
| `order_choices` | per order the option whose letter the model gave most probability |
| `mass` | per order the probability mass on the shown letters |
| `prompt_tokens` | tokens of all the question's prompts |
| `tie` | true when two options tie at the top probability (the choice is then a seeded draw) |
| `chosen` | the option the selector choice returns (a place in `answer_index`) |
| `order_probs` | per order the raw probability of each shown letter A, B, ... before renormalising and averaging; entry j belongs to the option `orders[i][j]` (`probs` is computed from it: each order divided by its sum, mapped back to the options, averaged) |
| `order_token_probs` | per order the probability of each letter token alone, keyed by its text ("A", " A", ...), rounded to 6 significant digits |

`run.json` (`written`): `papers`, `candidates`, `answers`, `choices` (rows written); `arm_tokens` (per pool
`<arm>@<k>`: its candidates' `prompt_tokens` + `new_tokens` plus the papers' `overhead_tokens`);
`pool_tokens_generated` (the same for the two full pools); `forward_scorings` (distinct (paper, text) pairs scored).

## Refusals

An experiment file with a key missing or unknown, a pool size above the pools, a choice size that is no pool size; an
input row of another part than the experiment's, without a field, twice, or without a true author; a stored question
that is not the open question this model's chat template gives for the paper; a paper with fewer stored samples than
`n_ordinary`; on the test part, `--limit`, and a second run of papers that a complete run of another name already
answered (the test part is answered once; another shard of the same sharding may run); a run folder holding other
settings.
