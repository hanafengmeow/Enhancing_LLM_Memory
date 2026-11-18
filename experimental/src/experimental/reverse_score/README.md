# reverse_score: is there title-specific evidence in the reverse direction?

Agreed by Claude and Codex on 2026-11-13 (docs/discussions/codex/design/2026-11-13_*), run for the user as an exploratory
read: no pass threshold, the distributions decide what comes next.

## Question

The model cannot name a paper's authors, but the title is known. Give it a candidate author list and score the known
title as the continuation (the reverse direction). Does the true list explain THIS title better than the model's own
greedy answer does, beyond what it explains of other titles of the same field?

    forward (already computed by BiPO):  F_t(a) = log p(a + end of turn | open question about title t)
    reverse (this study):                R_t(a) = sum over the title's tokens of log p(token | reverse template(a), earlier title tokens)

Per paper, with a+ the true list and a_g the greedy answer:

    D_F = F_t(a+) - F_t(a_g)          D_R = R_t(a+) - R_t(a_g)
    under each swapped title t':      D_R' = R_t'(a+) - R_t'(a_g)
    title-specific part:              D_R - mean over t' of D_R'

Why the swap: the true list is a real team, the greedy answer a set of names the model put together. A real team may
explain any title of its field better (a team effect) and a longer or shorter list shifts every score (a length effect);
both are in D_R' too, so they cancel in the difference. What remains is still not proof of authorship: a topic
association specific to the title can contribute (Codex, 2026-11-13).

## The forward direction on the same examples (added 2026-11-13)

BiPO stored F only under each paper's own title. A second pass (scripts/reverse_score/run_forward.py, forward.py) scores
the same two lists as answers to the open question about each control title of the reverse pass, so the forward
direction gets the same contrast:

    D_F_ctrl = mean over control titles t' of F_t'(a+) - F_t'(a_g)        F_specific = D_F - D_F_ctrl

Why: the J-Lens study (their claim, observations/internals.md) finds the title's information read at the name positions
in the forward direction (attention around layer 48, MLP at 52-56) and measured its title-specific signal on true names
only. The reverse direction has no such evidence yet. With both passes the two title-specific parts are compared paper
by paper. The pass also recomputes F under the own title and records how it differs from BiPO's saved value (run.json
`own_title_vs_saved`): a check that the prompt and the token convention are BiPO's.

## Inputs (data/inputs/reverse_score/, in manifest.csv)

| File | What | From |
|---|---|---|
| titles_build_tune.jsonl | the control-title pool: paper_id, title, field, citation_bin, block_id, part of the 3,446 build and 1,833 tune papers | the two pairs files of bipo/data/inputs/ (columns copied, nothing else) |
| years_build_tune.jsonl | paper_id, year of the same 5,279 papers (the open question names the year; the forward pass) | the two pairs files of bipo/data/inputs/ |
| pairs_tune_v3.jsonl | the 1,833 tune papers of split v3: title, field, citation bin, author block, the true list and the model's greedy answer, verbatim and rewritten ("initial. surname" on both sides) | bipo/data/inputs/ (CAA-2's pairs run tune-v3b), the file BiPO's run recorded (sha256 1a2f3b5b...) |
| bipo_forward_epoch0.jsonl | F for the 560 known tune pairs, the unmodified model (`logp_pos` = the true list, `logp_neg` = the greedy answer) | BiPO's train run 2026-11-13_qwen3-32b_rewritten-wb-L24, eval_pairs.jsonl, rows epoch 0 / sign 0 |

No test paper is in any of the four files. `inputs.load_pairs(cfg)` joins the two and refuses a mismatch; `inputs.title_pool(cfg)`
gives the papers a swapped title may be drawn from.

Facts about the 566 known tune pairs (counted 2026-11-13 from pairs_tune_v3.jsonl): the true list has 3.39 names on
average, the greedy answer 4.55; the greedy answer is longer in 312 papers, equal in 120, shorter in 134; it repeats a
name in 49, was cut at the token limit in 43, and already names a true author in 43. The read reports these apart.

## Who writes what

| Part | File | Writer | State |
|---|---|---|---|
| inputs and their checks | inputs.py, config/reverse_score.yaml, tests/reverse_score/test_inputs.py | Claude | done |
| the reverse score, which tokens are scored, the control-title rule | scoring.py, tests/reverse_score/test_scoring.py | Codex | written and tested by Codex (26 tests); its commit e3389d1 put on main by Claude on 2026-11-13, unchanged, when Codex's session reached its limit (user: Claude takes its work over) |
| the examples a run scores and the checks of what the scorer returns | examples.py, tests/reverse_score/test_reading.py | Claude | done, tested on hand-made scores |
| the run: load, score, write rows and run.json | scripts/reverse_score/run.py, tests/reverse_score/test_run.py, jobs/reverse_score_smoke.job, jobs/reverse_score.job | Claude | done; run end to end on a tiny model with Codex's scoring.py (4 papers, 32 rows, then the read) |
| the one scoring loop both directions use (taken out of scoring.py unchanged in what it computes; scoring.py's 26 tests still pass) | continuation.py | Claude (took Codex's work over, 2026-11-13) | done |
| the forward pass over the reverse pass's examples | forward.py, scripts/reverse_score/run_forward.py, tests/reverse_score/test_run.py | Claude | done; run end to end on a tiny model |
| the read: D_F, D_R, the title-specific part, by citation bin and by the strata above | reading.py, scripts/reverse_score/read.py, tests/reverse_score/test_reading.py | Claude | done, tested on hand-made scores; waits for a run |

### The interface between run.py and scoring.py (Codex's, 2026-11-13_codex_validation_execution_start.md; adopted)

    select_control_titles(targets, pool, *, count, seed) -> {target paper_id: [control paper_id, ...]}
        targets and pool rows: paper_id, title, field, citation_bin, part (no author column is passed). Same field and
        citation bin, never the target or an identical title; stable to input order; an insufficient stratum is
        refused by the selector; run.py then gives such a paper as many as its stratum has (select_controls), counts those
        papers, and counts, from block_id, how many chosen control titles share the
        target's author block (controls.jsonl, run.json `controls`) so the read can leave those out.
    score_titles(model, tokenizer, rows, *, template, batch_size, device=None) -> list[dict]
        rows: example_id (unique), candidate_text, title, and metadata that is passed through; returns each row plus
        prefix text, title_token_ids, title_logps (per title token), sum_logp, mean_logp, n_tokens, title_start.
        The template holds {candidate} exactly once and ends right before the title; only title tokens are scored.

run.py makes one example per paper, side (gold, greedy) and title (the paper's own, then its control titles):
`example_id = <paper_id>|<side>|<title paper_id>`, with `own_title` and `same_block` beside it, and refuses a result
that is not one row per example in the same order with finite per-token scores whose sum is `sum_logp`.

Settings (config/reverse_score.yaml, chosen by Claude as Codex asked, recorded in run.json): template
`Authors: {candidate}\nTitle:\n` (a plain completion, no chat template); 3 control titles per paper; seed 11; batch 16.
Control pool: the 5,279 build and tune papers (with tune alone 10 of the known targets have fewer than 3 other papers of
their field and citation bin, 2 have none; with build and tune 2 and 0; counted 2026-11-13).

## Runs

Under data/runs/reverse_score/:

| Run | What |
|---|---|
| 2026-11-13_qwen3-32b_tune-known-rewritten-smoke5 | the smoke run, 5 papers |
| 2026-11-13_qwen3-32b_tune-known-rewritten | the reverse pass: 560 known tune pairs, 4,474 rows (rows.jsonl.gz, one row per paper, side and title; controls.jsonl) |
| 2026-11-13_qwen3-32b_tune-known-rewritten-forward | the forward pass on the same rows (own-title scores equal BiPO's saved ones to 2.2e-5) |
| 2026-11-13_qwen3-32b_tune-known-rewritten-read-both | the read of both: papers.csv, summary.csv, cross.csv |
| 2026-11-13_qwen3-32b_tune-known-rewritten-read-both-increment | pilot 1 (2026-11-17): the reverse score's held-out increment over forward score and lengths (observations/selection.md, reverse-increment-over-forward-length) |
| 2026-11-13_qwen3-32b_tune-known-rewritten-read-both-increment-tokens | pilot 1 with the answer token lengths in the baseline (observations/selection.md, reverse-increment-with-token-lengths) |

What the read showed: observations/selection.md, 2026-11-13 reverse-and-forward-title-specific-known-tune.
The .jsonl, .jsonl.gz and .csv files of a run stay out of git (.gitignore) and go to Hugging Face with the backup; git
keeps run.json.
