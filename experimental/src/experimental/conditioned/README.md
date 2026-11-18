# Study conditioned: a question-conditioned push against a constant one

Plan A of the discussion with Codex (docs/discussions/codex/design/2026-11-17_claude_plan_A_conditioned_intervention.md,
reviewed by Codex in 2026-11-17_codex_review_plan_A.md and 2026-11-17_codex_reply_plan_A_revision.md). Code by Claude
(method-v4); the code itself is not yet reviewed.

## Question

Does a push computed from the question's own state return more true answers than one trained constant push, when
both are trained with the same objective, at the same block and positions, under the same length cap? Stated for any
(subject, relation, answer); the testbed is authorship. Example: "Where was X born?" The map reads X's question state
and pushes; the comparator pushes the same way for every person.

## What is fixed (config/conditioned.yaml)

| Part | Choice |
|---|---|
| Question state | `hidden_states[24]` at the user turn's last token (no answer token read) |
| Push | added to `hidden_states[32]` from P1 (the last prompt token) on, at every generated token |
| Map | LayerNorm, 5120 -> 256 -> 5120 with GELU; the output layer starts at zero |
| Cap | 0.15 x the median length of the unpushed state at block 32, P1, over the build questions (recorded in run.json) |
| Objective | the shared preference loss (shared_core.llm.preference, BiPO's): gold against the model's greedy answer, both "initial. surname", d = +1 or -1 per batch; reference log p computed once |
| Data | build: the known rewritten pairs; check: the known tune pairs (560), every epoch |
| Settings | BiPO's (lr 5e-4, AdamW, warm-up 100 then cosine, batch 4, clip 1.0), 10 epochs; epoch 10 is the primary read |

## Steps

1. `scripts/conditioned/train.py --push constant`, then `--push map`: epochs.csv, eval.jsonl.gz, modules/epoch_XX.pt.
2. `scripts/conditioned/generate.py --constant-run ... --map-run ...`: greedy answers on the 566 known tune papers
   under the settings of `evaluation.py`:
   - base, constant, map;
   - map from a donor's state (map_shuffled), and the donor's push rescaled to the paper's own push length
     (map_matched);
   - random directions at each push's length.
3. `scripts/conditioned/read.py --run ...`: paired differences per paper with author-block intervals (map minus
   constant first; also map_matched minus map_shuffled, so map minus map_shuffled splits into an own-against-donor
   direction term and a donor-length term, each with its own interval), and recovered and lost true authors counted
   per author (identities.csv), not only rescues from zero. Strata: all, cold, the 176-paper routes panel, and each without the papers whose field-free author
   keys appear among the known build papers.

## Interpretation, fixed before the runs

- **map minus constant favours the map:** conditioning helps; map_matched then says whether direction matters beyond
  length.
- **map minus constant is uncertain:** "no conditioning advantage detected in this pilot".

A positive result shows that the push depends on the question's state, not that it carries the answer's identity.

Refined with Codex (design letters of 2026-11-18 and Codex's reply of 2026-11-17 on the decision tree): every
contrast is reported as its estimate and interval; an interval covering 0 is "uncertain", never a zero component;
mechanisms are read from the two exact decompositions, map - constant = (map - constant_scaled) + (constant_scaled -
constant) and map - map_shuffled = (map - map_matched) + (map_matched - map_shuffled), each term computed directly.

## Runs

None yet.
