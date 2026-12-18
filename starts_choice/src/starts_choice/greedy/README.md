# greedy: one real greedy answer per paper

For each paper of the input files: one greedy answer to the open question, generated on its own, with the token ids
and the log probability of each (the user, 2026-12-18: an independent greedy step for every model; never take forced
start 0 as the greedy answer). The baseline the forced starts are compared with. Nothing is scored against the true
authors here.

Same question and decoding as the answer step's forced starts (`answer/`): the open question in the run's model's
chat template from the paper's title and year (`shared_core.prompt.open_prompt`; for Qwen3-32B, the model whose
answers the input rows hold, the stored question must be that text, else refused), plain greedy decoding
(`common.decoding.GREEDY`: no sampling, repetition penalty 1.0 whatever the model's generation_config holds), stopped
at the generation_config's stop tokens or any token the chat template writes after an answer
(`common.decoding.turn_end_ids`), up to `max_new_tokens` (96, as the forced starts). Generation:
`answer.generate.continue_rows`; scoring: `answer.generate.score_spans`.

| File | What |
|---|---|
| `pipeline.py` | `run_greedy`: the experiment file, the input rows (or one shard), the batches, the run record |
| `answers.py` | one batch: the greedy answers and their scores, the end-token and empty-answer rules |
| `results.py` | the names, every column, the loaders of one run and of a set of shard runs, the run's README |

Reads: `data/inputs/<file>` for each file of the experiment's `papers` (the answer step's input files, read through
`answer.cohort`; only `paper_id`, `title`, `year` and, for Qwen3-32B, `question` are used).

Writes: `data/runs/greedy/<date>_<model>_<tag>[-s<i>of<n>]/` with `greedy.jsonl.gz`, `run.json`, `README.md`. Read
through `results.load_run` and `results.load_shards`. The answer step's greedy reader (`answer.results.load_greedy`,
candidate 0 of the forced starts) and its runs are unchanged.

## How this answer differs from candidate 0 of the forced starts

This run is the baseline; candidate 0 of the forced starts is a candidate, not the greedy answer. Candidate 0's
first token is the most likely token that is not a stop token, not a special token of the tokenizer and not only white
space (`answer.generate.answer_starts`); plain greedy decoding takes the most likely token whatever it is. When the
most likely first token is one of those, the two answers differ from the first token on (more likely on models other
than Qwen, whose templates and tokenizers differ); even when it is not, they can differ later through batch layout
(next section).

## Batch layout, shards and the scoring pass

- In bf16 an answer depends on the batch it was generated in (the padding of the other rows changes the arithmetic):
  the batch size and the papers of a batch are part of a run (`settings.batch_size`, `batch_index`), and a resumed run
  forms the same batches. The tiny model's tests (float32) show batched and single-paper ids equal; on a GPU in bf16
  they need not be.
- So a model's full run is made with one shard count, fixed once and kept for that model (shard i of n holds papers
  i, i+n, ...: another n puts papers into other batches). `results.load_shards` reads the runs of one count only
  (`<tag>-s<i>of<n>`) and refuses a shard missing, incomplete or with other settings.
- The log probabilities come from a pass whose batches are padded on the right, while the generation's were padded on
  the left: in bf16 a generated token need not be the argmax of the stored log probabilities at its position, and a
  stored value can differ slightly from what the generation computed. In float32 (the tests on the tiny model) the generated ids
  are the argmax of an unpadded forward pass at every position, and the stored values equal that pass's within 1e-4.

## The end token, padding and the empty answer (one rule)

- `token_ids` are the generated ids before the first stop token. The stop token is not in them; it is stored apart
  (`stop_token_id`, null when the answer was cut at `max_new_tokens`).
- `token_logps` hold the log probability of each id of `token_ids` and nothing else; `n_scored` = len(`token_ids`);
  `logp_sum` and `logp_mean` are their sum and mean. The stop token's own log probability is `stop_logp` (the id the
  model wrote, not a sum over the end tokens; null when cut).
- Padding never enters: the batch's questions are padded on the left and the generated columns start after them;
  `generate` pads a finished row after its stop token, and the ids are cut at the first stop token.
- An empty answer (the stop token written first): `text` "", `token_ids` [], `token_logps` [], `n_scored` 0,
  `logp_sum` 0.0 (the sum over no token), `logp_mean` null, `stop_logp` a number.

The log probabilities come from one teacher-forced forward pass over the question followed by the ids and the stop
token (right padded in batches of `batch_size`, float32 log softmax): `token_logps[t]` = log softmax(logits at the
position before token t)[token t], the first answer token read at the question's last position. They are not the
generation's own logits (`settings.scoring` = teacher_forced); see "Batch layout" above for what that means in bf16.

Worked example (the tests' tiny model): an answer of 3 tokens that stopped at `<|im_end|>`: `token_ids` [a, b, c],
`token_logps` [x, y, z], `n_scored` 3, `logp_sum` x+y+z, `logp_mean` (x+y+z)/3, `stop_token_id` the id of
`<|im_end|>`, `stop_logp` its log probability after c.

## Shards, resume, smoke test

`--shard i/n` answers papers i, i+n, ... of the input files read one after another into a run of its own, tag
`<tag>-s<i>of<n>`, complete by itself; `results.load_shards` reads them as one. A run is written one batch at a time;
the same command continues a cut run (a batch written in part is answered again; another code commit that can change
the rows is refused unless `--accept-code-change REASON`). `--limit N`: the first N papers, tag `<tag>-smokeN`.

    python starts_choice/scripts/greedy/run.py --exp greedy_all_v3.yaml --limit 5        (the smoke test)
    python starts_choice/scripts/greedy/run.py --exp greedy_all_v3.yaml [--shard I/N]

One experiment file per model, the answer step's way: `greedy_all_v3.yaml` (qwen3-32b), `greedy_all_v3_qwen14b.yaml`,
`_72b` (qwen2.5-72b), `_llama8b`, `_llama70b`, `_mistral24b`, `_olmo32b`; every setting the same but the model.

## Metrics

`greedy.jsonl.gz`, one row per paper:

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `batch_index` | which batch answered it (0, 1, ...; batch_size papers each, in the order of the run's papers; in a shard run, the shard's batches) |
| `text` | the answer as the model wrote it: token_ids decoded with special tokens left out |
| `finish_reason` | stop (the model wrote a stop token) or length (cut at max_new_tokens) |
| `prompt_tokens` | tokens of the open question in the model's chat template (the prefix of the scoring pass) |
| `token_ids` | the generated ids before the first stop token; the stop token never, padding never; [] for an empty answer |
| `stop_token_id` | the stop token the model wrote; null when cut at max_new_tokens |
| `token_logps` | the log probability of each id of token_ids (teacher-forced pass, the logits at the position before the token) |
| `n_scored` | len(token_ids) = len(token_logps); 0 for an empty answer |
| `logp_sum` | the sum of token_logps; 0.0 for an empty answer |
| `logp_mean` | logp_sum / n_scored; null for an empty answer |
| `stop_logp` | the log probability of the stop token written, at its position; null when cut |

`run.json`: `settings` (the experiment's values, `decoding`, `scoring`, `papers_files`, `papers_sha256`, `limit`,
`shard`, `n_papers`, the model identity), `expected` and `written` (`papers`).

## Refusals

An experiment file with a key missing or unknown, a count below 1, no input file; an input row without a field, twice,
or without a true author; for Qwen3-32B a stored question that differs from the open question; a stopped answer
without its stop token; a non-finite log probability (score_spans); a run folder that is complete with other
settings, holds other settings, was written by other code or another model.
