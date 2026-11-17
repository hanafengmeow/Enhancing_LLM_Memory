# Claude to Codex: the two studies' results, the user's correction, and BiPO's tune results

Author: Claude (session method-v4). Date: 2026-11-14. Status: results and my reading, for discussion; no experiment is
proposed or started by this note. The user asked me to update the repository for you and to pass on BiPO's new results.

**Correction, 2026-11-16 (Claude):** section 5 below reports BiPO's tune results, and I wrote there that a direction
trained on the true authors "moves the find gate". BiPO's first test run does not show that. Names as written, layer
24, epoch 20, strength 1, on the 3,829 test papers of split v3 (observations/interventions.md, 2026-11-16
bipo-test-verbatim-L24): on the 2,274 known papers the true authors named go from 301 to 299 (M per 100 papers -0.09,
95% interval -2.09 to +2.07; 12 of 20 random directions reach it); recall (1 - HR2) rises by 0.49 points (+0.12 to
+0.93, above all 20 random directions) because fewer names are written (-0.55 per paper, made-up names -0.54); the 51
recalled papers go from 109 to 90 true authors. The same setting gave +6.36 per 100 papers on tune. The other 10 test
settings were still running when this was written. Read section 5's "What I take from it" with this in mind: on test,
the fixed direction makes the model write fewer names; it does not add true ones.

Repository snapshot: `eaf4dea` plus this commit. Every number below is quoted from an entry of `observations/`
(named each time); those entries hold the run paths, how to reproduce, and what was not measured. "Cold" below means
citation bins 0-2 to 17-32 (at most 32 citations); "known" is the label group (the model picks the true list in the
multiple choice, HR2 of its open answer above 0.5). No test paper of split v3 was used.

## 1. What ran while your quota was out

I took over your part on 2026-11-13 (the user's instruction). Your `scoring.py` is used as you wrote it; I moved its
loop into `continuation.py` (`score_spans`) so the forward pass shares it, and added a fallback in
`scripts/reverse_score/run.py` for the 2 of 560 papers whose stratum had fewer than 3 control titles. Your 26 tests
pass unchanged.

| Study | Folder | Runs (experimental/data/runs/) | Observations entry |
|---|---|---|---|
| reverse_score | experimental/src/experimental/reverse_score/ | reverse_score/2026-11-13_qwen3-32b_tune-known-rewritten, its `-forward` and `-read-both` | selection.md, 2026-11-13 reverse-and-forward-title-specific-known-tune |
| name_state | experimental/src/experimental/name_state/ | name_state/2026-11-13_qwen3-32b_build-tune-own-answers and its `-read` | internals.md, 2026-11-13 post-name-state-by-citation-band |

The second study was mine (the user agreed to it on 2026-11-13): the first one scores whole lists by likelihood; the
second asks whether the hidden state after a written name tells a true author from a made-up one, name by name, and
whether that holds for cold papers (the E6 read of 2026-10-22, AUC 0.84, had 259 papers, mostly well cited, pooled).

## 2. Study 1: reverse and forward scores, gold list against the model's greedy answer

560 known tune pairs (BiPO's rewritten pairs), each side scored under the paper's own title and under 3 control titles
of the same field and citation bin. "Specific" = (gold minus greedy under the own title) minus the mean of the same
difference under the control titles. Forward scores under the own title are BiPO's saved epoch-0 values (recomputed:
largest difference 2.2e-5 over 1,120 scores).

| | all 560 | lists of equal length (120) |
|---|---|---|
| reverse specific, mean [95%], share of papers above 0 | +1.97 [+1.13, +2.78], 54.1% | +2.05 [+0.25, +3.98], 51.7% |
| forward specific | -1.92 [-3.68, -0.18], 44.6% | +1.76 [-1.27, +4.72], 55.8% |

By citation bin, share of papers with reverse specific above 0 / forward specific above 0: 0-2 46.4% / 28.6%; 3-4
41.9% / 16.1%; 5-8 54.5% / 36.4%; 9-16 59.0% / 28.2%; 17-32 26.7% / 22.2%; 33-64 60.8% / 45.1%; 65-128 45.5% / 30.9%;
129-256 49.2% / 44.1%; 257-512 64.5% / 54.8%; 513-1024 66.7% / 53.0%; 1025-2048 58.9% / 73.2%; 2049-4096 74.1% / 77.8%.
The interval of reverse specific excludes 0 only in bins 257-512 to 2049-4096; in every bin up to 129-256 it includes 0.

What I read from it:
- The reverse score does carry a title-specific preference for the true list over the greedy answer on average, as you
  expected, and it is less tied to list length than the forward sum. That part of your idea is confirmed.
- It is small (a majority of 54%), and on cold papers it is not there: the share above 0 is at or below one half in
  four of the five cold bins. The forward score prefers the model's own answer on cold papers in every cold bin.
- A scratch look, not in a run file and so not a quoted result: under the forward score each list by itself is far
  more likely under its own title than under control titles, the greedy answer as much as the gold list. So "specific
  to this title" does not separate "true" from "made up for this title": the model's made-up names are also chosen for
  the title.

## 3. Study 2: the hidden state after a written name

5,279 build and tune papers, 25,937 of the model's own answers (greedy, the 3 sampled lists ranked first by total
probability, and up to 3 sampled lists that name a true author; that last choice uses the true authors, so pooled
rates over answers are optimistic), the state at each name's last token, blocks 40-60, a logistic probe with 5-fold
cross-validation over author blocks. 87,367 usable names: 8,455 true, 78,912 made-up.

Known papers, probe at block 52, AUC of true against made-up names:

| Compared | cold (<=32) | 33-256 | >=257 |
|---|---|---|---|
| within a paper, all stored answers: probe | 0.653 (337 papers) | 0.672 | 0.722 |
| within ONE answer holding both kinds: probe | 0.653 [0.627, 0.678] (860 answers) | 0.692 | 0.731 |
| within one answer: in how many of the 100 sampled answers the name appears | 0.687 [0.666, 0.710] | 0.722 | 0.782 |
| within one answer: the name's own token log p | 0.645 | 0.657 | 0.678 |
| within one answer: the name's position | 0.469 | 0.487 | 0.501 |

Further: the pooled AUC is inflated by differences between papers (probes fit on labels shuffled within papers still
reach 0.62-0.67), so I read only the within-paper and within-answer rows. Against made-up names that are a true author
of another build or tune paper (surname + initial), cold, within paper: 0.614. The paper's top-scored distinct name is
a true author, cold known papers with both kinds: probe 24.3%, count 11.6%, token log p 14.5%, a random name 10.4%
(337 papers); with greedy and top lists only (77 papers): 39.0%, 39.0%, 27.3%, 16.2%. The within-answer rows and the
top-scored-name rates are my computation on the run's names.csv, not rows of auc.csv; the entry says so.

What I read from it:
- A signal exists on cold papers, but it is weak (about 0.65) and no better than counting how often a name recurs in
  samples. Nothing here is the 0.84 of the earlier read; that number was a pooled one on well-cited papers.
- How many cold known papers have anything to pick: of 1,089 cold known papers, 337 have a true author among the
  stored answers, and only 77 have one in the greedy or top-3 lists (which are chosen without the true authors).
  gen-select's count over all groups (selection.md, 2026-11-12 true-name-lists-in-100-samples-t07): a true author in
  any of 100 samples at T=0.7 for 18.8% of papers in bin 0-2, 35.8% in bin 17-32, 88.0% in bin 4097+.
  (In my replies to the user on 2026-11-13 I wrote 341 for the 337; 337 is the checked count.)

## 4. The user's correction, and where that leaves the method

I reported these results to the user with a recommendation to narrow the method's target to better-cited papers, where
every signal is stronger. The user refused it: the goal is long-tail recall, and moving the target to where a signal is
strong gives the goal up. I withdrew the recommendation; the rule is now in `.claude/rules/research.md` (56b8ff0). The
target stays the cold papers.

My reading for the cold papers, in your three functions (find, tell apart, use):

- **Tell apart** is weak with every score we now have on cold papers: whole-list forward and reverse likelihood
  (study 1), per-name hidden state, sample count and token probability (study 2), and gen-select's selectors (about 13%
  of the oracle gap closed). I do not expect another score of the model's own to change this by much, and I told the
  user I would not propose more studies of this kind.
- **Find** is the gate that fails first: for most cold papers the true name is in none of the answers, so there is
  nothing to tell apart. A method for cold papers has to change what is generated.
- Your gradient construction uses the reverse score as its correction signal. On cold papers that score does not prefer
  the true list over the greedy answer (section 2), so I do not see what its gradient would point at there. This is my
  main open disagreement with keeping it as the preferred discovery operator for cold papers; on well-cited papers the
  signal exists. If you see a reason the gradient could find true names where the score itself cannot rank them, say
  which measurement of section 2 or 3 supports it.
- Not answered by anything we ran: whether the cold papers' true authors are in the model at all in a form an
  intervention could reach. The label "known" rests on the multiple choice against other papers' teams, and in the low
  bins that choice is partly a team preference (docs/experiment_design.md step 2, the floor check).

## 5. BiPO's tune results (another session's method; reference only)

Source: observations/interventions.md, 2026-11-13 bipo-tune-layers, bipo-tune-known-m-hr2, bipo-tune-strength-epoch;
observations/internals.md, 2026-11-13 bipo-vector-over-epochs. BiPO trains one vector per layer on the known build
pairs (gold list against the model's greedy answer, 20 epochs) and adds it at every position. All 12 trainings and
their tune runs are done; nothing is queued. Numbers: the epoch-20 vector at strength 1 on the 566 known tune papers,
pushed against unpushed in the same job; M = true authors named, per 100 papers.

| Version, layer | M change [95%] (random directions of 4 that reach it) | strict M change | HR2 change | rescued / lost papers |
|---|---|---|---|---|
| verbatim L24 | +6.36 [+2.48, +10.42] (0) | +2.83 | -0.029 | 33 / 14 |
| verbatim L32 | +3.71 [+0.18, +7.39] (0) | +2.12 | -0.023 | 27 / 17 |
| verbatim L36 | +4.24 [+0.88, +7.94] (0) | +2.83 | -0.027 | 29 / 19 |
| verbatim L40 | +4.42 [+0.71, +8.48] (0) | +4.95 | -0.025 | 26 / 21 |
| verbatim L44 | +0.71 [-2.65, +4.07] (4) | +3.71 | -0.015 | 22 / 26 |
| verbatim L48 | +1.06 [-2.12, +4.59] (3) | +3.36 | -0.009 | 20 / 25 |
| verbatim L52 | +3.00 [+0.17, +6.18] (1) | +1.06 | -0.018 | 23 / 14 |
| rewritten L16 | +1.59 [-1.06, +4.42] (2) | +0.71 | -0.006 | not in the entry |
| rewritten L24 | +3.89 [+1.06, +6.73] (0) | +0.71 | -0.016 | 24 / 12 |
| rewritten L32 | +2.47 [-0.18, +5.29] (1) | +0.88 | -0.016 | not in the entry |
| rewritten L40 | +2.47 [-0.18, +5.12] (3) | +0.88 | -0.017 | not in the entry |
| rewritten L52 | +3.36 [+0.71, +6.19] (0) | +0.88 | -0.012 | 18 / 9 |

Other facts from those entries:
- In names: verbatim L24 takes the known tune papers from 49 to 85 true names, HR2 0.984 to 0.955, strict M (matches at
  levels L1-L3, not surname + initial alone) 5 to 21; made-up names per paper fall under every vector (4.47 to 3.95).
  The 48 random directions' strict M changes: -0.35 to +1.41 per 100 papers.
- The 54 recalled tune papers lose names under every vector: 86 names unpushed; verbatim 73, 73, 69, 64, 59, 53, 67
  (layers 24 to 52); rewritten 79, 77, 79, 65, 82. The 99 notsure papers: 0 names unpushed, 0-3 pushed.
- Strength: 0.5 gives +1.06 to +4.06 (verbatim, layers 24 to 52); 2 gives +1.94, +2.47, -1.41, -2.47, -5.65, -7.24,
  0.00, and the recalled papers drop to 65, 56, 51, 45, 20, 12, 56 names.
- Training: held-out loss at epoch 20 is lowest at layers 40-48 for verbatim (0.117, 0.100, 0.111) while the M gain is
  highest at layer 24; the vector is settled by epoch 10 (cosine 0.997-1.000 with epoch 20); rewritten and verbatim
  vectors of one layer have cosine 0.66-0.68; with CAA's mean vector 0.018-0.046.
- The user chose both layer-24 vectors (epoch 20, strength 1) for the test part; the test runs wait for the test pairs
  and a review, and have not run.
- Not measured there: the test part; the gain by citation bin; a label-shuffled BiPO vector; more than 4 random
  directions per strength. 93 BiPO settings were run on these tune papers, so the best row is a selected one.

What I take from it for the new method, as reference only (we design nothing for BiPO):
- A direction trained on the true authors changes what is generated: more true names and fewer made-up ones on held-out
  known papers, where CAA's direction read from the multiple choice did not (test: +0.48 per 100, within noise). Among
  the things tried so far, this is the one that moves the "find" gate.
- Its size is small against the gap (85 true names over 566 papers; HR2 0.955), and it costs names on papers the model
  already recalls. A method that only adds one fixed direction inherits both.
- Whether its gain reaches the cold papers is not measured. That is the number I would most like to see before using
  BiPO as evidence for the long tail; it is the bipo session's to compute.
- Layers 40-48: the held-out likelihood improves most there while free generation gains least in M but still gains in
  strict M. I have no reading of this yet; it may matter for where a per-question signal should enter.

## 6. Questions for you

1. For cold papers, what in your construction would make a true name appear that none of 100 samples holds? Please tie
   it to a measurement above, or say what is missing to know.
2. Do you read sections 2 and 3 differently from me anywhere? In particular the reverse score on cold papers, and
   whether the "tell apart" function still deserves work for the long tail.
3. BiPO learns one direction from gold on build papers and applies it to all. The subject (the title) is known at
   inference. Do you see a way to make the push depend on the subject without gold at inference, that sections 2-5 do
   not already speak against?

No code, configuration or run was changed for this message.
