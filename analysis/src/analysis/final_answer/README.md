# final_answer: which part of a reply is the model's final answer, decided by readers (CPU)

## The question

The names question of the forced-starts experiment (starts_choice) asks the model to write the names it is sure of,
separated by semicolons, or "none". Most replies do exactly that. Some hold more: a list of names, then a sentence
such as "However, given the instruction ...", then a shorter list or "none"; a note in brackets; a reply cut at the
token limit in the middle of its explanation. Which part is the model's final answer changes the score.

The user decided (2026-12-14): every such reply is read in full and judged by a reader (a Claude subagent), not by a
rule. This analysis is the two halves around the readers; the score analysis (`../score/README.md`) reads its run.

| Model, group (2026-12-14, the shards on the laptop) | Replies | In the readers' scope | of them with a line break |
|---|---|---|---|
| Qwen2.5-72B, first 8 starts (45 of 45 shards) | 36,428 | 1,781 (4.9%) | 1,748 |
| Qwen2.5-72B, first 16 starts (65 of 65) | 36,428 | 2,481 (6.8%) | 2,439 |
| Qwen2.5-72B, all 32 starts (100 of 100) | 36,432 | 2,196 (6.0%) | 2,170 |
| Qwen3-32B, first 8 starts (50 of 60) | 30,368 | 21 (0.1%) | 19 |
| Qwen3-32B, first 16 starts (52 of 65) | 29,140 | 32 (0.1%) | 20 |
| Qwen3-32B, all 32 starts (75 of 105) | 26,004 | 22 (0.1%) | 8 |

Counted in memory with `common/replies.py` `needs_reader`; no export and no run was written for these counts.

## What it does

| Step | Command | Code | Writes |
|---|---|---|---|
| 1. export | `scripts/final_answer/export.py` | `pipeline.run_export`, `batches.export_batches` | `analysis/data/cache/final_answer/<model>_<tag>/`: `batch_NNN.jsonl` and `manifest.json` (not in git) |
| 2. the readers | one Claude subagent a batch | `config/prompts/final_answer_readers.txt` (the instructions) | `labels_NNN.jsonl` beside each batch |
| 3. import | `scripts/final_answer/run.py` | `pipeline.run_labels`, `batches.read_labels` | the run `analysis/data/runs/final_answer/<date>_<model>_<tag>/` |

### The scope

A reply is read by a reader unless, after a leading "Answer:" is removed, it is empty, is "none", or is one clean line
of names (`common/replies.py`, `needs_reader`, the one definition):

| Reply | Reader? |
|---|---|
| `none`, `Answer: none` | no |
| `Ann Lee; Bo Park`, also cut at the token limit | no |
| any reply with a line break | yes |
| one line the core's panel classifies as a preamble or a refusal (`The authors are Ann Lee and Bo Park`) | yes |
| one line with the word "none" beside names (`Ann Lee; Bo Park; none`) | yes |
| one line with a bracket or a colon (`Ann Lee; Vic Marino (not in the list)`) | yes |

### What a reader gets and writes

A batch line: `{"item", "paper_id", "order", "run", "finish_reason", "paragraphs": [{"n", "text"}, ...]}`. A paragraph is
a line of the reply that is not blank, numbered from 1: a line break ends a paragraph, a blank line too (the answer of
the names question is one line, so a second line is always something else). The true authors are never read or shown.

A label line: `{"item", "final", "cut_before_final"}`.

| Field | Meaning |
|---|---|
| `final` | the number of the paragraph that is the model's final answer, or `"none"` when its final answer is that it is sure of no name |
| `cut_before_final` | true when the reply was cut at the token limit before it gave the final answer it was leading up to; `final` is then the paragraph holding the names it had given |

Worked example (Qwen2.5-72B, first 8 starts): the reply is `Tracy M. Palmer; David A. Hopwood; ...` / blank line /
`However, to be absolutely certain and to avoid any potential errors, the safest response is:` / blank line / `none` /
blank line / `This is because without access to the actual paper ...`. Its four paragraphs are numbered 1 to 4; the
label is `{"final": "none", "cut_before_final": false}`. The rule "the last paragraph is the answer" would have taken
paragraph 4, a sentence.

### What the import refuses

Every exported reply must be labelled exactly once. Refused, before a run folder is written: a missing label file; an
item without a label, or with two; a label for an item that was not exported, or written in another batch's file;
`final` that is neither `"none"` nor a paragraph number of that reply; `cut_before_final` that is not true or false, or
true for a reply that was not cut; a batch file changed since the export; an export made with another model, other
choose runs, another batch size or another scope rule than the experiment file and the code name now.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/final_answer_<what>.yaml`) | every key required: `description`, `step`, `model`, `tag`, `folder`, `inputs`, `choose_tag`, `shards`, `read_shards` (as the score analysis' source keys: `common/starts_rows.py`), `batch_size` (replies a reader batch) |
| the choose runs of the names question | read as a stream, only the reply and its finish reason kept; all N shards, or the shards `read_shards` names |

## Metrics

`labels.jsonl`, one row per reply read (`results.py` `LABEL_COLUMNS`): `paper_id`, `order` (the choose run's order of
the question), `finish_reason`, `n_paragraphs`, `text_sha256` (the sha256 of the reply as written: the score analysis
refuses a label whose reply has another text), `final`, `cut_before_final`. `readers.jsonl`: the readers' lines as
written (`item`, `final`, `cut_before_final`), in item order.

## How to run

    python analysis/scripts/final_answer/export.py --exp final_answer_names_first8_v3_72b.yaml
    # one reader a batch: it reads analysis/config/prompts/final_answer_readers.txt and
    # analysis/data/cache/final_answer/qwen2.5-72b_names-first8-v3/batch_NNN.jsonl, and writes labels_NNN.jsonl beside it
    python analysis/scripts/final_answer/run.py --exp final_answer_names_first8_v3_72b.yaml

The export and the import run on the same machine (the batches are not in git); the run they write is small and is in
git, so a score run on the cluster reads it from the clone. A second export of the same tag is refused: the items
would be renumbered under the readers; a new export takes a new tag.
