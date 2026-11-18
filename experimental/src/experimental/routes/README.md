# Study routes: answer-free routes to a long-tail fact

The first comparison of the joint recommendation of 2026-11-17
(docs/discussions/codex/design/2026-11-17_codex_claude_joint_research_recommendation.md). Code by Claude (method-v4).
Review: Codex reviewed 585b48b (docs/discussions/codex/code/2026-11-17_codex_review_routes_and_increment.md); its two
P1 findings and the look-alike-option edge case are fixed in version 2 (below), not yet re-reviewed.

## Question

On cold facts the model rarely writes the true answer. Do other answer-free ways of asking reach true answers that
ordinary sampling does not? Can the model's own choice pick them out? Stated for any (subject, relation, answer); the
testbed is authorship.

## Cohort

The 176 known tune pairs of split v3 in citation bins 0-2 to 17-32, among the 560 pairs BiPO scored (both rewritten
sides non-empty and different). Built by `scripts/routes/build_inputs.py`. Version 2, `data/inputs/routes/papers_v2.jsonl` (the one in use), holds the
first 8 samples exactly as generated (text, finish reason, token count) from gen-select's sample run. Version 1,
`papers.jsonl` (the smoke run's), took them from the group run's shown texts, which can come from a later sample: 79 of
the 1,408 first-8 texts differed.
Each row holds:

- the open question and the greedy answer (Step 1);
- the first 8 stored samples of gen-select's sample run `2026-10-29_qwen3-32b_t07-nocut-n100` (T = 0.7, 100 samples,
  the chat prompt);
- under `gold`, the true authors;
- under `evaluation`, the 100 samples (historical novelty) and the 6 top lists by total probability of the group run
  `2026-11-11_qwen3-32b_t07-nocut-n100-first100` (the diagnostic's alternatives).

No test paper.

## The GPU step (`scripts/routes/run.py`, settings in `config/routes.yaml`)

Method arms; they see only the view without `gold` and `evaluation` (`cohort.method_view`, refused otherwise):

| Arm | Pool of 8 per paper |
|---|---|
| ordinary | the first 8 stored samples (reused, their tokens counted) |
| starts | the 8 most likely distinct first answer tokens, each forced and continued greedily |
| cues | 8 sampled cues ("recall what you know about the paper: field, group, related work"), then the open question answered greedily after each |

Selectors, the same for every pool (`selectors.py`):

- **count:** how many candidates wrote the answer;
- **forward_sum / forward_mean:** log p of the answer after the plain open question, summed or per token;
- **choice:** one multiple-choice question over the pool's distinct answers (look-alike options left out), 2 option
  orders.

Every choice and diagnostic question is shown in seeded random option orders (`choice.orders_for`): a random base order
per question, then rotations. So no answer role (gold, greedy, the most written) sits on fixed letters across the
cohort. A tie between options is broken by a seeded draw and flagged.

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

## The value read (`scripts/routes/value.py`, `value.py`, settings in `config/routes_value.yaml`)

On the forced starts of a finished run (all-bins: 566 questions x 32 starts), CPU only. It asks whether an
answer-free score ranks the starts whose greedy continuation turns out correct above the others, better than the start's
own log p. Utilities: any true author named, and a true author greedy did not name. Scores: start log p, and the
completed text's forward sum and mean (lookahead; representative texts only, the scored share reported). Primary: the
top-scored branch and the within-question AUC on mixed questions, a forward score paired with start log p on the same
branches. Secondary: the covariance under the uniform and the renormalised p(z) policies, and finite tilts. Author-block
intervals over questions. Agreed with Codex, 2026-11-17/18 (docs/discussions/codex/design/).

## Entity voting (`scripts/routes/entity_vote.py`, `entity_vote.py`, settings in `config/routes_entity.yaml`)

A baseline after ReWiSe's entity pooling (agreed with Codex, 2026-11-18). On a finished run's stored pools, CPU only:
pool the names over a question's branches (once per branch; per distinct text as a sensitivity), keep the names a fixed
rule selects (a share of the branches, or the top n), and score the emitted list. It is compared, question by question,
with the whole-answer selectors on the same pool (forward sum, forward mean, choice where asked). Also the
within-question AUC of a name's votes against the best forward mean of a branch naming it.

## Runs

| Run | What |
|---|---|
| 2026-11-17_qwen3-32b_cold-known-tune-smoke5 | the smoke run, 5 papers, code 585b48b, input version 1 (pipeline check only; its choices predate the order fix) |
| 2026-11-17_qwen3-32b_cold-known-tune | the full run, hq 92, code 97bdaec, input version 1: its starts and cues pools are reused; its ordinary pool, choices and diagnostic are superseded by v2 |
| 2026-11-17_qwen3-32b_cold-known-tune-v2 | version 2 on the same pools (hq 99, code 99bc3dc) |
| 2026-11-17_qwen3-32b_cold-known-tune-v2-read | its read (Slurm 11961238, code 99bc3dc per its run card): observations/selection.md, routes-v2-cold-known-tune |
| <date>_qwen3-32b_known-tune-all-bins | to come (`jobs/routes_all_bins.job`, config/routes_all_bins.yaml): all 566 known tune papers, every citation bin (Hana, 2026-11-17); ordinary = the first 32 stored samples (reused records; their cost is a proxy, not compute of this job); starts = 32 distinct first tokens, all generated fresh in this run, including the 176 papers' top 8 already generated by hq 92 (a disclosed change from reuse: one batch policy within the run; 1,408 overlapping completions); pools read at 8, 16, 32; choice at 8 |
| 2026-11-17_qwen3-32b_cold-known-tune-v2-read-visible | the same read with the displayed-option column (Slurm 11961640; in the cluster clone, on GitHub with the next sync) |
