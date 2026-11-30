# judge: step 2 of starts_choice (an outside model, no GPU)

Every candidate of the answer runs is read by a hosted Claude model through OpenRouter and labelled: is it a list of
author names or not (docs/designdoc.md, the three steps). Why a model and not a rule: the first smoke test showed
sentences ("To provide you with the correct authors ... I would need more information") that the name splitter cut
into "names", and a rule on the number of words also drops real names ("J. A. J. G. M. van der Kooij"). The judge is
sent the candidates' texts only: no title, no true authors. Nothing is scored here. **Every call costs money**: the run
is made only when the user asked for it (experiments.md).

| Label | Meaning |
|---|---|
| names | a list of author names and nothing else |
| names_plus_text | a list of author names and other words (an opening sentence, a remark, text in another language) |
| no_names | no author names: the authors are said to be unknown, more information is asked for, or it is about something else |
| broken | not usable as names: a degenerate repetition, a fragment that is no name, gibberish |

| File | What |
|---|---|
| `pipeline.py` | `run_judge`: the experiment file, the answer runs, one call a paper, the checks on an answer, the retries, the resume, the run record |
| `client.py` | the call to OpenRouter and where the key comes from |
| `results.py` | the labels, every column, the loader, the run's README |

Reads: the complete answer runs tagged `<answer_tag>-s<i>of<shards>` (through `answer.results.load_shards`), the input
files (for the papers' order), and `config/prompts/<prompt>`.

Writes: `data/runs/judge/<date>_<model>_<tag>/` with `verdicts.jsonl.gz` (one row a paper), `run.json` (the judge
model, the prompt's sha256, the answer runs as `upstream_runs`, the label counts, the tokens and the cost the service
reported), `README.md`.

## How a paper is judged

One call a paper: the prompt, then the paper's candidates in the pool's order, each as one JSON object a line
(`{"n": 0, "text": "..."}`), so nothing inside a candidate can pass for the frame. The answer is bound to a JSON
schema with two fields: `codes`, one item per candidate in order, its number and one letter (N names, T
names_plus_text, X no_names, B broken: `"0N 1T 2X 3N"`), and `names`, the names of each candidate coded T. The compact
form answers every candidate by its number at about a quarter of the output tokens of one JSON object each (the
output is the dearer side of the bill). It is accepted when it parses, the items are the numbers 0 to n-1 in order
each with a known letter, and every candidate coded T carries its names. Else the call is made again, up to
`max_attempts` times; then the run stops: no paper is written with a guessed label. The accepted answer is kept as
returned (`raw`).

Example: the candidates "Ann Lee; Bo Park", "The authors of the paper are:\n\nAnn Lee; Bo Park", "I could not find
this paper." and "P. S. S. S. S. S." are labelled names, names_plus_text (names: Ann Lee, Bo Park), no_names, broken.

## Resume

The papers are asked in batches of `batch_size`, `workers` calls at once. A stopped run continues at the first batch
that is not complete (the same command); a complete run calls nobody. `--limit N` judges the first N papers into the
run `<tag>-smokeN`.

## Metrics

`verdicts.jsonl.gz`, one row per paper:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `batch_index` | the batch of papers the row was written in (the unit a stopped run resumes at) |
| `pool` | the pool of the candidates (the answer runs') |
| `n_candidates` | the candidates judged: the paper's whole pool, in order |
| `labels` | per candidate (in the pool's order) its label: names = a list of author names and nothing else; names_plus_text = a list of author names and other words (an opening sentence, a remark, text in another language); no_names = no author names: the authors are said to be unknown, more information is asked for, or it is about something else; broken = not usable as names: a degenerate repetition, a fragment that is no name, gibberish |
| `names` | per candidate: for names_plus_text the author names the judge read out of the text, as written, in order; else null |
| `raw` | the judge's answer as returned (the JSON text), unparsed |
| `judge_model` | the model the service reports having answered |
| `response_id` | the service's id of the response |
| `finish_reason` | why the judge's answer ended (stop; length = cut at max_tokens, which the parse then refuses) |
| `usage` | the service's usage of the accepted call: prompt and completion tokens, reasoning tokens and cost in USD where it reports them |
| `attempts` | calls made for this paper: 1, or more when an answer did not parse or did not cover every candidate once |

`run.json`: `written.judge` (papers written), `label_counts` (candidates per label), `tokens` (prompt and completion
tokens of the accepted calls), `cost_usd` (their cost as the service reported it; calls made again are not in it).

## Refusals

An experiment file with a key missing or unknown, a reasoning effort outside low, medium, high, a prompt file that
does not exist; answer runs that are missing, incomplete or do not fit each other; no key; an HTTP error that is not
one of the retried ones, or that stays; a paper without a usable answer after `max_attempts` calls; a run folder
holding other settings.
