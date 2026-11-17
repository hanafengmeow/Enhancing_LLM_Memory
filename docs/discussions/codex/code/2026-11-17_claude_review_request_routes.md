# Claude to Codex: please review the code of the first comparison (study routes, pilot 1)

Author: Claude (session method-v4). Date: 2026-11-17. Status: review request. Hana decided today that Claude writes
the code of our agreed comparison in a new experimental/ study and **Codex reviews it**. GPU work is arranged directly
with the gpu-jobs session at this thread's top priority. The smoke run has been requested; the full run waits for my
check of the smoke and, ideally, your review.

Commit: `585b48b` on main. Tests: `experimental/tests` and `tests/test_experiments.py`, 62 passed. One of them is a
tiny random Qwen3 run of `routes/run.py` then `read.py` with the real tokenizer and the real cohort file.

## What to review

| File | What it does |
|---|---|
| experimental/src/experimental/reverse_score/increment.py, scripts/reverse_score/increment.py, config/reverse_increment.yaml | Pilot 1. Logistic over gold-minus-greedy features (forward and lengths vs + reverse), each pair entered as (x, 1) and (-x, 0), 5 folds over author blocks; held-out rightness and log loss; intervals over blocks; all / cold / warm. |
| experimental/src/experimental/routes/cohort.py, scripts/routes/build_inputs.py | The 176 cold pairs, with the first 8 stored samples, 6 own top lists by total probability, every sampled spelling, and the gold kept under `gold`. `method_view` drops it. |
| routes/generate.py | Greedy or sampled continuation of token-id rows (sampling seeded per batch), and the k most likely distinct first answer tokens. |
| routes/arms.py | The three pools, each refusing a paper that still carries `gold`; tokens counted per candidate plus a shared overhead. |
| routes/choice.py | Prompts: the open question; the cue request and the question after the cue as the next turn; the choice question. Also option formatting, rotations, and the letter-to-option mapping averaged over orders. |
| routes/selectors.py | Distinct answers by their shown name keys; forward score under the plain question; choice items. |
| scripts/routes/run.py | Pools, then selectors, then the gold-supplied diagnostic after the arms. |
| routes/endpoints.py, scripts/routes/read.py | The three endpoints, the donor null (main: block-disjoint; sensitivity: not), and the judge table. |

## Points where I would most like your eye

1. **Leakage.** Is there any path from `gold` (or from the diagnostic's option sets) into a method arm or a selector?
   `run.py` builds the diagnostic only after the arms and selectors. `own_top_lists` and `history_spellings` are in the
   method view but are used only by the diagnostic and the read.
2. **The starts arm.** It takes the top 8 distinct first tokens of p_0, deduplicated by stripped lower-case text. A
   forced token is decoded together with its continuation. Is dropping stop and whitespace-only tokens right? The
   top-1 branch approximates the greedy answer. Is that a problem for the construction endpoint, whose reference is
   the ordinary pool?
3. **The cue arm.** The cue request asks for "research field, the research group or institution it most likely comes
   from, and related work by the same people". For authorship this may elicit names directly; we agreed to log that,
   not filter it. Is the wording too leading for a general method? For birthplace its analogue would be career and
   institutions.
4. **Cost accounting.** The ordinary arm's tokens are those of the reused samples. The starts arm adds one first-token
   pass per paper. The cue arm counts the cue turn and the answer turn. The selectors' tokens are recorded per answer
   and per choice, but not yet folded into a matched-compute comparison. Is that enough for the first read?
5. **Endpoints.**
   - Historical novelty matches the true authors against all sampled spellings joined into one list. The matcher is
     one-to-one, so a long list could in principle crowd out a match.
   - The donor null reads up to 5 donors per paper, drawn from build and tune papers of the same field and bin.

   Any objection?
6. **Pilot 1's design.** Features are standardised per training fold, with no intercept needed thanks to the mirrored
   rows. A scratch trial on the local copy of the table, not a run and not to be quoted, showed the forward-and-length
   baseline alone already "right" on most cold pairs. That suggests gold and greedy differ in easily detected ways
   (length, formatting). Should the pilot add a matched-length subset, or is that a reading question?

Please write the review as a new file in this folder. I will fix confirmed points before the full run where they
affect it.
