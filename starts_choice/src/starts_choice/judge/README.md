# judge: step 2 of starts_choice (an outside model, no GPU)

Every candidate of the answer runs is read by a hosted Claude model through OpenRouter and labelled: is it a list of
author names or not (docs/designdoc.md, the three steps). Why a model and not a rule: the first smoke test showed
sentences ("To provide you with the correct authors ... I would need more information") that the name splitter cut
into "names", and a rule on the number of words also drops real names ("J. A. J. G. M. van der Kooij"). The judge is
sent the candidates' texts only: no title, no true authors. Nothing is scored here. **Every answer costs money**: the
run is made only when the user asked for it (experiments.md).

| Label | Meaning |
|---|---|
| names | a list of author names and nothing else |
| names_plus_text | a list of author names and other words (an opening sentence, a remark, text in another language) |
| no_names | no author names: the authors are said to be unknown, more information is asked for, or it is about something else |
| broken | not usable as names: a degenerate repetition, a fragment that is no name, gibberish |

| File | What |
|---|---|
| `pipeline.py` | `run_judge`: the experiment file, the answer runs, the rounds of asking, the single calls, the resume, the run record |
| `batch.py` | the batch way of asking: the submit, the wait, the reading of a finished batch's results and the check that they are all there |
| `answers.py` | the prompt for one paper's candidates, the JSON schema of an answer, the check that accepts or refuses an answer |
| `book.py` | the run's files while it is written: every answer received, every verdict, every event of a batch |
| `client.py` | the calls to OpenRouter (one completion; a batch: submit, state, results, the account's batches), what is tried again, where the key comes from |
| `results.py` | the labels, every column, the loader, the run's README |
| `screen.py` | (added 2026-12-16) the rule that clears a candidate as a clean list of names, so that only the others are read by Claude subagents |
| `readers.py` | (added 2026-12-16) the second way: `run_export` (the batches for the subagents) and `run_import` (their labels checked, the judge run written) |

Reads: the complete answer runs tagged `<answer_tag>-s<i>of<shards>` (through `answer.results.load_shards`), the input
files (for the papers' order), and `config/prompts/<prompt>`.

Writes: `data/runs/judge/<date>_<model>_<tag>/` with `verdicts.jsonl.gz` (one row a paper), `calls.jsonl.gz` (one row
per answer received), `batches.jsonl.gz` (batch mode: the events of each batch), `run.json` (the judge model, the
prompt's sha256, the answer runs as `upstream_runs`, the label counts, the tokens and the cost), `README.md`.

## How a paper is judged

One request a paper: the prompt, then the paper's candidates in the pool's order, each as one JSON object a line
(`{"n": 0, "text": "..."}`), so nothing inside a candidate can pass for the frame. The answer is bound to a JSON
schema with two fields: `codes`, one item per candidate in order, its number and one letter (N names, T
names_plus_text, X no_names, B broken: `"0N 1T 2X 3N"`), and `names`, the names of each candidate coded T. The compact
form answers every candidate by its number at about a quarter of the output tokens of one JSON object each. It is
accepted when it parses, the items are the numbers 0 to n-1 in order each with a known letter, every names entry
belongs to one candidate, and every candidate coded T carries its names. Else the paper is asked again, at most
`max_attempts` answers in all; then the run stops: no paper is written with a guessed label.

Example: the candidates "Ann Lee; Bo Park", "The authors of the paper are:\n\nAnn Lee; Bo Park", "I could not find
this paper." and "P. S. S. S. S. S." are labelled names, names_plus_text (names: Ann Lee, Bo Park), no_names, broken.

## Two ways to ask (`mode`)

| Mode | How | Price | For |
|---|---|---|---|
| batch | the papers submitted as batches of `batch_size` requests (`POST /batches`), their state looked at every `poll_seconds`, the results read when a batch is done | the service's batch price: half (the probe of 2026-11-30: 6,630 prompt and 730 completion tokens for 0.01028 USD) | the run of all papers. The probe's batch of 2 requests took 7 minutes; the service says most take minutes, nearly all under 24 hours |
| sync | one call a paper, `workers` at once | the full price | a first look (`--limit N --mode sync`), a few papers left over |

## What a stop keeps (so that nothing is paid twice)

- Every answer received is a row of `calls.jsonl` at once, accepted or not, with its usage. A refused answer was paid
  for too, and the run's cost counts it.
- An accepted answer is its paper's row of `verdicts.jsonl` at once. A run that stops (out of credit, the network, a
  kill) keeps every paper it has; the same command asks only the papers without a verdict.
- A batch is written to `batches.jsonl` before it is submitted (`submitting`) and when its id is known (`submitted`).
  A resumed run looks at the batches that are still open and reads their results; it never submits their papers
  again. A `submitting` row without its `submitted` row means the service may or may not hold that batch: the run
  refuses until `--drop-unconfirmed` says it does not, which is written down once (`dropped`), so later resumes need
  no flag (`scripts/judge/batches.py` lists the account's batches to look first). A submit the service refuses (a 4xx:
  no credit, a bad request) is written as `dropped` at once: the service holds nothing.
- A submit is sent again only after a 408 or 429 (the service did not take it). After a 5xx, a network error or a 200
  without an id the batch may exist: the run stops instead of submitting, and paying for, a second one.
- A finished batch's results are read whole (all pages) and counted against the batch's own `request_counts` before
  anything is recorded: fewer or other entries than `completed + failed`, a paper twice, or a paper of another batch
  stop the run with nothing recorded, and the same command reads the batch again. The same for a finished batch that
  does not report its counts (`total`, `completed`, `failed` as whole numbers, the total being the batch's papers):
  counts read as 0 would take every paper for unanswered. So a paper whose result was not
  read is never taken for unanswered and bought again. A request recorded from a batch is not recorded a second time
  when the batch is read again.
- A single call (sync mode) that fails for good, Ctrl-C, or an error while writing: the calls not yet started are
  dropped, the ones under way are waited for and recorded, then the run stops.
- A 4xx such as 401 or 402 is never tried again. A 408, 409, 429, 5xx or 529, a network error and a 200 answer that is
  no JSON or holds no choice are tried `call_tries` times (not at a submit, see above).
- The attempts of a paper count over resumes (from `calls.jsonl`). How the papers are asked (the mode, the attempts,
  the workers, the batch size, the timeouts) may change on a resume; what is asked (the judge model, the prompt, the
  answer runs) may not. `--accept-code-change REASON` continues a run after a code change, recorded in `run.json`.

## The second way: read by Claude subagents (added 2026-12-16)

For the models added on 2026-12-16 (Llama 3.1 8B, Mistral Small 3.2 24B, Qwen3 14B, Llama 3.3 70B) the user chose
Claude subagents on a cheaper model instead of the paid judge (about 34 USD a model). Nothing above changes, and the
paid judge runs of Qwen3-32B and Qwen2.5-72B stay as they are. `readers.py` and `screen.py` say in their docstrings how
the second way differs; in short:

| | paid judge | readers |
|---|---|---|
| experiment file | `judge_starts_all_v3*.yaml` (`run.py`) | `judge_readers_starts_all_v3_<model>.yaml` (`way: readers`; `scripts/judge/readers.py export` / `import`) |
| who reads | a hosted model, one call a paper | one Claude subagent a batch of whole papers (`reader_model`), launched by the session |
| what is read | every candidate | only the candidates `screen.py` does not clear as a clean list of names (the cleared ones are names, source `rule`) |
| labels | the four above | the same four, the same definitions (`config/prompts/judge_readers_v1.txt`) |
| the run | `data/runs/judge/<date>_<model>_<tag>/` | the same place, the same verdict columns plus `label_sources` and per-paper counts (`n_names`, `n_names_plus_text`, `n_no_names`, `n_broken`, `n_cleared`, `n_read`), and `readers.jsonl.gz` (what each reader wrote, raw) |

The batches go to `data/cache/judge_readers/<model>_<tag>/` (not in git); each subagent writes only its own
`labels_NNN.jsonl` there, so no two writers share a file. The import refuses a missing batch, an item labelled twice
or not at all, an unknown label, a names_plus_text label without names or with a name not in its text, names on
another label, and a batch file changed after the export. The lists step reads the run exactly as a paid one.

Checked before the runs (2026-12-16, scratch, no run written): on Qwen3-32B's 291,456 candidates the rule clears
272,237 (93.4%), of which the paid judge labelled 272,210 names, 16 names_plus_text, 11 broken, none no_names (on
Qwen2.5-72B the code review counted 10 of 275,268 cleared ones labelled otherwise, 2 of them no_names); on 2,000
of its uncleared candidates (whole papers drawn with seed 42) seven Claude Haiku 5.5 subagents gave the paid judge's
label to 97.0%, and the label that decides whether a candidate enters the lists (names or names_plus_text against
no_names or broken) differs for 12 (0.6%), all texts of a name followed by long runs of repeated initials or surnames,
which the paid judge itself labels both ways. Shares to read on the new models: Llama 3.1 8B 36.8%, Mistral Small 3.2
24B 6.5%, Qwen3 14B 15.2%. The import also refuses when the rule now leaves other candidates uncleared than were
exported (a rule edited after the export).

## Metrics

`verdicts.jsonl.gz`, one row per paper:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `pool` | the pool of the candidates (the answer runs') |
| `n_candidates` | the candidates judged: the paper's whole pool, in order |
| `labels` | per candidate (in the pool's order) its label: names = a list of author names and nothing else; names_plus_text = a list of author names and other words (an opening sentence, a remark, text in another language); no_names = no author names: the authors are said to be unknown, more information is asked for, or it is about something else; broken = not usable as names: a degenerate repetition, a fragment that is no name, gibberish |
| `names` | per candidate: for names_plus_text the author names the judge read out of the text, as written, in order; else null |
| `raw` | the judge's answer as returned (the JSON text), unparsed |
| `judge_model` | the model the service reports having answered |
| `response_id` | the service's id of the response |
| `finish_reason` | why the judge's answer ended (stop; length = cut at max_tokens, which the parse then refuses) |
| `usage` | the service's usage of the accepted call: prompt and completion tokens, reasoning tokens and cost in USD where it reports them |
| `attempts` | answers received for this paper up to the accepted one: 1, or more when an answer did not parse or did not cover every candidate once |
| `source` | how the accepted answer was asked: sync (one call), or the id of the batch it came back in |

`calls.jsonl.gz`, one row per answer received:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `attempt` | which answer of this paper it is, from 1 |
| `source` | sync (one call), or the id of the batch |
| `accepted` | true when the answer passed the checks and became the paper's verdict row |
| `why` | why it was not accepted (the parser's message, or that no answer came); null when accepted |
| `raw` | the judge's answer as returned; null when no answer came |
| `judge_model` | the model the service reports having answered |
| `response_id` | the service's id of the response |
| `finish_reason` | why the answer ended |
| `usage` | the service's usage of this call (tokens, cost in USD where it reports it): a refused answer was paid for too |
| `error` | the service's error for this request (a failed request of a batch, a batch that failed or expired); null otherwise |

`batches.jsonl.gz`, one row per event of a batch:

| Column | Meaning |
|---|---|
| `event` | submitting (written before the request leaves), submitted (the service's id is known), fetched (its results were read), dropped (the submission did not reach the service: the service refused it, or the user said so with --drop-unconfirmed) |
| `key` | the local name of the submission: it joins the events of one batch |
| `batch_id` | the service's id of the batch; null in a submitting row |
| `paper_ids` | the papers of the batch (submitting row); null in the other rows |
| `time` | when the event was written (UTC, ISO) |
| `status` | the batch's status at the event: as the service returned it at the submit; completed, failed, expired or cancelled when fetched; why, when dropped |
| `request_counts` | the service's counts of the batch's requests (total, completed, failed); null in a submitting row |
| `usage` | the service's usage of the whole batch, when it reports one (fetched row); else null |

`run.json`: `written.judge` (papers with a verdict), `label_counts` (candidates per label), `calls` (answers accepted
and refused), `tokens` (prompt and completion tokens of every answer received), `cost_usd` (the cost of every answer
received as the service reported it: `cost_sync_usd`, each single call's own; `cost_batch_usd`, each batch's), and
`batches` (how many were read, by status).

## Refusals

An experiment file with a key missing or unknown, a mode other than sync or batch, a reasoning effort outside low,
medium, high, a prompt file that does not exist; answer runs that are missing, incomplete or do not fit each other; no
key; an HTTP error that is not one of the retried ones, or that stays; papers without a usable answer after
`max_attempts` answers; a submission never confirmed; batch results that are not the batch's; a batch the service does
not know after `unknown_looks` looks; files that hold a paper twice or a paper of another plan; a run folder holding
other settings.
