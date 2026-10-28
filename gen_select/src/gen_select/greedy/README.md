# greedy (Step 1): one greedy answer to the open question per paper

## What it does

For every paper of `gen_select/data/inputs/papers_9108.csv` (the first N with `--limit N`), the open question of Step 1
of the steering experiment (`shared_core.prompt.open_prompt`, thinking off) is answered once greedily
(`shared_core.llm.generation.generate_batch`), in batches of `batch_size` papers, written one batch at a time and
resumable by batch (../common/batches.py). This is the baseline when a run of this experiment's own code is wanted;
this round's baseline is the copied Step 1 greedy answers, `data/inputs/step1_open_results.jsonl` (user, 2026-10-28),
so the step is not run now.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/greedy_<what>.yaml`) | every key required: `description`, `step` (greedy), `model`, `tag`, `papers`, `batch_size`, `max_new_tokens` |
| `data/inputs/papers_9108.csv` | the papers |

## Writes

`gen_select/data/runs/greedy/<date>_<model>_<tag>/`: `greedy.jsonl` (one answer per paper), `run.json`, `README.md`.
A shard (`--shard K/N`) writes `<date>_<model>_<tag>.shard<K>of<N>/` with the same files; `--merge-shards N` writes the
merged run, whose run.json names the shards in `shards` and records `shard: {"merged_from": N}`; its batch_index is the
shard's (../common/shards.py).

## Columns

Defined once in `results.py` (`GREEDY_COLUMNS`): `paper_id`; `batch_index` (the batch that answered it); `text` (the
answer as written, special tokens left out, cut at the first end token); `finish_reason` (`stop`, or `length` at
`max_new_tokens`); `n_tokens`.

## How to run

    python gen_select/scripts/greedy/run.py --exp greedy_full.yaml
