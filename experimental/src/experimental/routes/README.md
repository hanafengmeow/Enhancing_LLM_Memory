# Study routes: answer-free routes to a long-tail fact

The first comparison of the joint recommendation of 2026-11-17
(docs/discussions/codex/design/2026-11-17_codex_claude_joint_research_recommendation.md). Code by Claude (method-v4),
reviewed by Codex.

## Question

On cold facts the model rarely writes the true answer. Do other answer-free ways of asking reach true answers that
ordinary sampling does not? Can the model's own choice pick them out? Stated for any (subject, relation, answer); the
testbed is authorship.

## Cohort

The 176 known tune pairs of split v3 in citation bins 0-2 to 17-32, among the 560 pairs BiPO scored (both rewritten
sides non-empty and different). Built by `scripts/routes/build_inputs.py` into `data/inputs/routes/papers.jsonl`.
Each row holds:

- the open question and the greedy answer (Step 1);
- the first 8 stored samples and the 6 top lists by total probability of gen-select's group run
  `2026-11-11_qwen3-32b_t07-nocut-n100-first100` (T = 0.7, 100 samples, the chat prompt);
- every name spelling of those samples;
- under `gold`, the true authors.

No test paper.

## The GPU step (`scripts/routes/run.py`, settings in `config/routes.yaml`)

Method arms; they see only the gold-free view (`cohort.method_view`, refused otherwise):

| Arm | Pool of 8 per paper |
|---|---|
| ordinary | the first 8 stored samples (reused, their tokens counted) |
| starts | the 8 most likely distinct first answer tokens, each forced and continued greedily |
| cues | 8 sampled cues ("recall what you know about the paper: field, group, related work"), then the open question answered greedily after each |

Selectors, the same for every pool (`selectors.py`):

- **count:** how many candidates wrote the answer;
- **forward_sum / forward_mean:** log p of the answer after the plain open question, summed or per token;
- **choice:** one multiple-choice question over the pool's distinct answers, 2 option orders.

The diagnostic, gold supplied, after the arms and apart from them (`run.py: diagnostic_items`):

- gold against the greedy answer, both orders;
- gold, greedy and up to 6 of the model's own top lists, 4 rotations.

Writes `candidates`, `answers` (distinct answers with forward scores and tokens), `choices` and `judge` (all
`.jsonl.gz`, on Hugging Face), and `run.json` (git).

## The read (`scripts/routes/read.py`, `endpoints.py`)

Three endpoints, kept apart:

1. **Primary:** the returned answer of each arm and selector against greedy, per paper. Reports M, strict M (L1-L3),
   H and names, with bootstrap intervals over author blocks, and the papers rescued and lost.
2. **Construction:** true authors a pool reaches beyond its reference pool. The reference for starts and cues is the
   ordinary pool; for ordinary, it is greedy.
3. **Novelty:** true authors none of the 100 stored samples named.

Beside them sits the **donor null**: the true authors of up to 5 other papers that the same pool "reaches".

- Main row: same field and citation bin, author block disjoint (an evaluator-side control built from labels).
- Sensitivity row: the same without the block check.

`judge.csv` reports, per question size:

- the probability on gold, and how often gold is chosen;
- whether gold is chosen in every order;
- how often greedy is chosen;
- the stability of the choice across orders;
- the letter mass.

No threshold; exploratory.

## Runs

None yet.
