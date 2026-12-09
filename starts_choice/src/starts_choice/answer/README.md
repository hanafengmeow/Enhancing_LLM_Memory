# answer: the GPU step of starts_choice

For each paper of the input files: one pool of candidate answers with their forward scores (docs/designdoc.md, step
1 of three). The pool sees a paper without its true authors (`cohort.method_view`; a pool given the gold part
refuses). The model only generates here: nothing is grouped, picked or scored against the true authors, and which
candidates are author lists is judged afterwards (the user, 2026-11-30).

| Pool (one a run, `pool`) | What it holds |
|---|---|
| starts (the method) | the `n_candidates` most likely distinct first answer tokens of the open question, each forced and continued greedily; candidate 0 is the model's greedy answer |
| ordinary (the comparator) | the paper's first `n_candidates` stored samples (T = 0.7, gen-select's sample run), reused as stored |

| File | What |
|---|---|
| `pipeline.py` | `run_answer`: the experiment file, the input rows (or one shard of them), the pool, the scores, the run record |
| `cohort.py` | the input rows: how `scripts/answer/build_inputs.py` builds them, how one or several files are read, the gold-free view |
| `arms.py` | the two pools |
| `generate.py` | the model calls: greedy continuations, the most likely answer starts, the log probabilities of a given continuation |
| `scores.py` | each candidate's forward score |
| `results.py` | the names, every column, the loaders of one run and of a set of shard runs, the run's README |

Reads: `data/inputs/<file>` for each file of the experiment's `papers`, one after another (`manifest.csv` gives their
sources). One row per paper: `paper_id`, `title`, `year`, `field`, `citation_bin`, `block_id`, `group`, `part`,
`question` (the open question in the chat template), `greedy_text` and `greedy_finish` (Step 1's stored greedy
answer), `ordinary_samples` (the first stored samples: `sample_index`, `text`, `finish_reason`, `n_tokens`; none in a
file built for the starts pool only) and, apart, `gold: {authors}`.

Writes: `data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/` with `candidates.jsonl.gz`, `run.json`, `README.md`.
Read through `results.load_run` and `results.load_shards`; `results.load_greedy` reads a model's greedy answer
(candidate 0 of the starts pool, refused when its start's rank is not 1) for the evaluate step's baseline.

## Worked example (one paper, the starts pool)

"Health economics and Medical Care." (2000). The model's most likely first tokens are "A" (0.096), "Michael" (0.096),
"I" (0.085), "Joseph" (0.051), ... Candidate 0 forces "A" and continues greedily: "A. J. Culyer; J. P. Newhouse", the
greedy answer. Candidate 3 forces "Joseph": "Joseph P. Newhouse; Mark V. Pauly". Candidate 14 forces "To": "To provide
you with the correct authors of the paper ... I would need more specific information ...", no author list at all,
which is why the candidates are judged before any question is asked over them (the smoke test
answer/2026-11-30_qwen3-32b_starts-all-v3-smoke5).

## Shards

`--shard i/n` answers papers i, i+n, i+2n, ... of the input files read one after another (counted from 1) into a run
of its own, tag `<tag>-s<i>of<n>`, complete by itself; its `run.json` records the shard (`settings.shard`) and the
inputs' sha256. Nothing merges the shards: `results.load_shards` reads them as one after checking them. A run is not
resumable: a job that was cut starts its shard again (the same day: the same folder; another day: a new folder, the
cut one stays `started` and is ignored by `load_shards`). `--limit N` takes the first N papers into the run
`<tag>-smokeN` (the smoke test).

## Metrics

`candidates.jsonl.gz`, one row per paper and candidate:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `pool` | the pool: starts (the method) or ordinary (the comparator) |
| `candidate` | the candidate's place in its pool, from 0 (starts: the start's place by probability; candidate 0 is the model's greedy answer when its start has rank 1, that is unless the most likely token is white space or a stop token; ordinary: the sample index) |
| `text` | the candidate answer (starts: the forced first token and its greedy continuation; ordinary: the stored sample as generated) |
| `finish_reason` | stop (the model ended the answer) or length (cut at max_new_tokens) |
| `prompt_tokens` | tokens of the prompt this candidate was generated from (starts: the question and the forced token) |
| `new_tokens` | tokens generated for it, the end-of-turn token counted when the answer stopped by itself (starts: the forced token counted) |
| `start` | starts only: the forced first token {token_id, text, logp, rank} (logp: its log probability after the question; rank: its place in the whole vocabulary, 1 = the most likely); null for ordinary |
| `sample_index` | ordinary only: the stored sample's index in gen-select's sample run; null for starts |
| `token_ids` | starts only: the token ids the text is decoded from, the forced token first, then the generated ones up to the end-of-turn token (not included); null for ordinary (the stored samples hold no ids) |
| `stop_token_id` | starts only: the end-of-turn token the continuation stopped at (one of the generation_config's stop tokens or of the chat template's turn-end tokens, model_profile.turn_end_ids); null when cut at max_new_tokens, and for ordinary (runs before 2026-12-07 lack the column) |
| `overhead_tokens` | tokens of the pool's shared pass per paper (starts: the question, read once for the first-token probabilities; ordinary: 0) |
| `forward_sum` | log p(the text + the end-of-turn token | the open question), summed over tokens |
| `forward_mean` | the same per token |
| `score_tokens` | tokens of that scoring pass: the question, the text and the end-of-turn token |
| `token_logps` | the log p of every scored token in order: the text's tokens, then the end of the answer (the log of the summed probability of the template's turn-end tokens; one token for Qwen and Gemma) (forward_sum is their sum) |

`run.json` (`written`): `papers`, `candidates` (rows written); `pool_tokens` (the candidates' `prompt_tokens` +
`new_tokens` plus the papers' `overhead_tokens`); `forward_scorings` (distinct (paper, text) pairs scored).
`settings`: the experiment's values, `papers_files` and `papers_sha256`, `limit`, `shard`, `n_papers`.

## Refusals

An experiment file with a key missing or unknown, a pool that is not starts or ordinary, an answer limit below 2
tokens, no input file; an input row without a field, twice (in one file or in two), or without a true author; a
stored question that is not the open question this model's chat template gives for the paper; a paper with fewer
stored samples than `n_candidates`; non-finite log probabilities; a run folder holding other settings. When a run is
read back (`results.load_run`): a missing file, a candidate out of order, a row of another pool, another number of
rows than `run.json` recorded.
