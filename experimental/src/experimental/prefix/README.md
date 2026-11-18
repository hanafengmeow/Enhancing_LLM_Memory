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
| Bank | eligible starts 33-56 (24; the same eligibility rule; the stored ids must be the list's first 32), each continued greedily up to 16 tokens and cut on whole tokens before the first token holding ";" or a line break (actions: delimiter, with "split" when that token also held the name's end; eos; cap). 64 was planned: under this token count the stored ordinary samples could not reach its budget on any question (Codex review, 2026-11-18); at 24 they reach it on every one by the same count |
| Prefix score | forward mean of the start and the kept prefix tokens given the open question |
| Policies (m = 8 each) | score: top forward mean; novelty: first names unseen in the pool first, forward mean inside (no parsable name, a cap prefix, or a split cut, whose name may be cut, counts as seen); random: seeded draw from the same bank |
| Ordinary arm | stored samples from index 32 on, in order, until their tokens reach the score arm's cost for that question (the last sample may overshoot; shortfall, gap and overshoot are in the read's audit row) |
| Final selector | the same for every arm: the distinct answer with the highest forward sum among pool + additions (the original answers stay eligible) |
| Cost | tokens (prompt + new) per arm: the shared first-token pass, the bank's prefixes and their scoring, the continuations; the random policy's cost without the bank ("random_unbanked_proxy", a counterfactual, not an arm); the final selector's scoring of each arm's additions is reported apart (select_tokens); wall time per phase in run.json |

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

- prefix/2026-11-18_qwen3-32b_known-tune-prefix (hq 102, c163294) and its read prefix/2026-11-18_qwen3-32b_known-tune-prefix-read: observations/selection.md, 2026-11-18 prefix-screening-round.
