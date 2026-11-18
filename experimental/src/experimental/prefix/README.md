# Study prefix: one round of prefix screening (feedback from the model's own first answers)

## Question

Can an answer-free score on cheap partial answers direct the next generation attempt toward a fact the initial
answers lack, more often than continuing untried starts without the score, and more often than ordinary sampling at
equal cost? Does feedback from the initial pool (prefer first names it has not tried) add to the score? Designed with
Codex (docs/discussions/codex/design/, 2026-11-18: two tracks, pressure test, vote and prefix pilot).

For a single-answer fact (a birthplace) the same procedure applies: the prefix is the answer's first word, and the
pool tells the next attempt which answers were tried.

## Design

| Part | Choice |
|---|---|
| Questions | the 566 known tune questions (prefix/papers.jsonl: the routes cohort with all 100 stored samples in the method view) |
| Initial pool | the stored starts@32 of routes/2026-11-17_qwen3-32b_known-tune-all-bins: eligible starts 1-32 continued greedily; every arm keeps it |
| Bank | eligible starts 33-96 (the same eligibility rule; the stored ids must be the list's first 32), each continued greedily up to 16 tokens and cut before the first ";" or line break (actions: delimiter, eos, cap) |
| Prefix score | forward mean of the start and the kept prefix tokens given the open question |
| Policies (m = 8 each) | score: top forward mean; novelty: first names unseen in the pool first, forward mean inside (no parsable name counts as seen); random: seeded draw from the same bank |
| Ordinary arm | stored samples from index 32 on, in order, until their tokens reach the score arm's cost for that question |
| Final selector | the same for every arm: the distinct answer with the highest forward sum among pool + additions (the original answers stay eligible) |
| Cost | tokens (prompt + new) per arm: the shared first-token pass, the bank's prefixes and their scoring, the continuations; the random policy also without the bank ("random_unbanked"); the final scoring is reported apart; wall time per phase in run.json |

## Outcomes (read.py)

Per arm: new true identities in the additions that the pool lacks (generation); the final answer's M, strict M, H,
names, recovered and lost against greedy, and the new identities it delivers (delivery). Paired, with author-block
intervals: score - random (does the score select), novelty - score (does pool feedback add), each policy - ordinary
(does it earn its compute), score - pool. By band. The chosen prefixes' first-name match per policy is descriptive.

## Steps

1. `scripts/prefix/build_inputs.py --samples <extract>` (done: prefix/papers.jsonl, manifest line).
2. `scripts/prefix/run.py` (GPU): bank.jsonl.gz, additions.jsonl.gz, ordinary.jsonl.gz, scores.jsonl.gz, costs.jsonl.gz.
3. `scripts/prefix/read.py --run prefix/<run id>` (CPU): questions.csv, prefixes.csv, summary.csv.

## Runs

None yet.
