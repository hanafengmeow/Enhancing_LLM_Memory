# sample (Step 1): many sampled answers to the open question per paper

## What it does

For every paper of `gen_select/data/inputs/papers_9108.csv` (all 9,108; the first N with `--limit N`), the open
question of Step 1 of the steering experiment (`core/config/prompts/open_question.json`, in Qwen3's chat template,
thinking off: `shared_core.prompt.open_prompt`) is answered `n_samples` times by sampling
(`sampling.generate_sampled`: `model.generate(do_sample=True)` at `temperature`; a top-p / top-k cut only when the
experiment file sets one; null = no cut, passed as top_p 1.0 and top_k 0 so that Qwen3's own top_k 20 / top_p 0.95
are not used), with the log p of every token it wrote (`sampling.ChosenTokenLogp`). The rows run paper by paper, each paper's sample indices in order, in batches of `batch_size` rows (a
batch mixes papers); each batch is drawn after `torch.manual_seed(batch_seed(seed, paper id, sample index of its
first row))` (the user's choice, 2026-10-28: the library's sampler, large batches, one seed per batch). The same
experiment file draws the same samples again, and so does a resumed run (it forms the same batches). Another
batch_size or paper order forms other batches and so draws other samples, and a redraw on another GPU type may differ
(inferred, not run on a GPU). Greedy answers are the greedy step's (../greedy/); this round's baseline is the copied
Step 1 greedy answers, `data/inputs/step1_open_results.jsonl` (user, 2026-10-28).

Nothing is grouped or scored here: Step 2 groups the answers (CPU), a later step scores them.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/sample_<what>.yaml`) | every key required: `description`, `step` (sample), `model` (a key of core/config/models.yaml), `tag`, `papers` (a file of data/inputs/), `n_samples`, `temperature`, `top_p`, `top_k` (null = no cut), `seed`, `batch_size`, `max_new_tokens` |
| `data/inputs/papers_9108.csv` | the papers: id, title, year (copied from data/prepared/papers_9108.csv; manifest.csv holds its sha256) |

## Writes

`gen_select/data/runs/sample/<date>_<model>_<tag>/` (tag from the experiment file; `<tag>-smoke<N>` with `--limit N`;
a shard writes `<date>_<model>_<tag>.shard<K>of<N>/` with the same files, and `--merge-shards N` writes the merged run
whose run.json names the shards in `shards` and records `shard: {"merged_from": N}`; its batch_index and batch_seed
are the shard's):

| File | One row is |
|---|---|
| `samples.jsonl` (`.jsonl.gz` once complete) | one sampled answer per (paper, sample index) |
| `run.json`, `README.md` | the run card (settings: the seed rule and the exact `generate` arguments; the input's sha256, the model revision and chat template hash, rows expected and written) and the generated description |

## Columns

Defined once in `results.py` (`SAMPLE_COLUMNS`); the run's README lists them.

| Column | Meaning |
|---|---|
| `paper_id` | the paper |
| `sample_index` | which of the paper's `n_samples` answers (0 .. n_samples-1) |
| `batch_index` | the batch that wrote the row (0, 1, ...) |
| `batch_seed` | the seed set before that batch's generate |
| `text` | the answer as the model wrote it, special tokens left out, cut at the first end token |
| `finish_reason` | `stop` (the model ended the answer) or `length` (cut at `max_new_tokens`) |
| `n_tokens` | the answer's tokens up to its end token |
| `token_ids` | the answer's tokens, the end token left out |
| `token_logp` | the log p of each token in `token_ids` under the model's own distribution (before the temperature and the top-p / top-k cut) |
| `end_logp` | the same for the end token it stopped at; null when cut at `max_new_tokens` |

## Resume

The same command continues a stopped run (a cluster task at its time limit; ../common/batches.py): complete batches are
kept, a batch cut off while it was written is removed and drawn again with its own seed, rows that do
not fit the plan stop the run. The run is completed in the order written counts, README, status complete, then the
compression of the sampled answers. `--accept-code-change REASON` continues a run whose code changed in a way that
cannot change its rows (shared_core.common.runs). A complete run is left as it is.

## How to run

    .venv/bin/python -m pip install -e core --no-deps && .venv/bin/python -m pip install -e gen_select --no-deps
    python gen_select/scripts/sample/run.py --exp sample_t07_p08_k20.yaml     # the first run

On the cluster through the shared launcher (gpu-jobs): one chain, or N shards at once (`--shard K/N`, then
`--merge-shards N`, common/shards.py); a sharded run is its own run under its own tag (designdoc.md). The first run: 273,240
sampled answers, about 7.6 hours on one H200 at batch 128 (estimate at 0.10 s an answer, measured on the steering runs).
