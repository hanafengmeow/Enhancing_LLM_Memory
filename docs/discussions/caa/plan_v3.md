# Plan v3: steering only (proposed)

**Status: Proposed (assistant, 2026-10-13), waiting for the user's OK.** Replaces plan v2, which drifted toward
measuring recognition instead of testing steering (user, 2026-10-13). Nothing has run.

## Research question

Does activation steering make Qwen3-32B say the authors of papers it knows but cannot say?
- **Cannot say:** in the open question ("Who are the authors of the paper titled X, published in YEAR?"; no
  options), the model's answer is mostly wrong.
- **Knows:** in the multiple-choice question (the true author list among false lists), the model picks the true list.

These are the user's definitions (docs/decisions.md, 2026-10-13). The multiple-choice check is only a tool for
choosing papers.

## Why the multiple-choice check must be fixed first

In the 10/5 run (Qwen3-32B through OpenRouter, all 9,108 papers), the old multiple choice (false lists made of random
same-field names, asked twice) let the model pick the true list from cues. Example: "Non-differential interaction
between isolates of Rhizoctonia solani and Egyptian cotton cultivars" (2 citations): the only option with Egyptian
names was the true list, so the model picked it although its open answer named five wrong Egyptian people. For the
796 papers with 0-2 citations, 256 (32%) were labelled "knows but cannot say", while the open answer named the true
first author for about 5 of them. A vector built from such papers learns "pick names that fit the title", and
results on them are diluted. The check is fixed only as far as steering needs.

## Steps

| Step | What | Output | Why the steering result needs it |
|---|---|---|---|
| 1 Open question on the cluster | all 9,108 papers, greedy, the old team's prompt | who can and cannot say; the baseline | steering runs on the cluster's own weights; in the 10/8 trial only 11 of 100 open answers matched OpenRouter word for word |
| 2 Better multiple choice | all 9,108 papers. False lists = other real papers' author teams (same field, bin, number of authors, close year, no shared author); all options written "initial. surname"; 4 orders; control: the same options under the most similar other title of the same field | knows / does not know per paper | without it, "knows" partly means "guessed from cues" |
| 3 Groups and split | guard = can say; target = knows but cannot say; control = does not know. Target split per bin 50% build / 10% tune / 40% test (rule of 10/07); papers of the same author (by full name) never in two parts; guard and control split into tune and test halves | data/splits/v2/ | build, tune and test must not share papers or authors |
| 4 Vectors | C1 = CAA (the 2-option multiple-choice contrast, 4 texts per paper). C2 = the open-answer contrast: open question + true list vs + a real team of the same size, read at the separators. Under the 10/08 decision C2 is a separate method from CAA, with its own vectors folder; comparing the two answers the proposal's Q3. Before steering, CPU checks: split-half stability, separation of true vs false on unseen papers | one unit vector per layer per method | a direction that is unstable or does not generalise is not worth GPU time |
| 5 Tuning (tune papers only) | every 4th layer x 4 strengths; fast score = how much the true first author's probability rises against 19 other real first authors, compared with 40 random or label-shuffled directions of the same size; then 2-3 settings generate answers against no push, -v, random pushes and two prompts ("Title: ... Authors:", few-shot) | one chosen setting, written down before the test | picks the layer and strength without touching test papers |
| 6 Test, once | the chosen setting on test papers | first author named first (FA@1) and recall, against random pushes; guard papers must not get worse; control papers must not get more made-up names; HR2 reported; results as a curve over citations | the answer to the research question |

"Knows" rule (step 2): the true list is picked in at least 3 of 4 orders with the real title, and in at most 1 of 4
with the similar title. Check: papers with 0-2 citations are almost never known, so if more than about 5-10% of them
pass, the rule is tightened once.

## Fairness rules kept from the audit

| Rule | What would go wrong without it |
|---|---|
| fast score compares the true first author with other real first authors in the same format | the score would mostly measure name format (72.7% of true first authors are stored as initials) |
| 40 random or shuffled controls per setting; the best setting must beat the best control | among hundreds of settings some beat one random vector by luck |
| conclusions only against random pushes of the same size, not only against no push | target papers were chosen for being wrong, so any push makes some right by chance |
| FA@1 and recall instead of HR2 | HR2 = 1 for 92.5% of the old targets, so small gains are invisible |
| the push starts at the last token of the question | otherwise the first author cannot change |
| author blocks by full name | surname + initial chains 33.4% of the papers into one block |
| batched runs, speed test first | the GPU time was underestimated 3-20 times |
| prompting baselines | reviewers will ask whether a better prompt does the same |

## Removed from plan v2

Q0 and its statistics (per-paper nulls, q-values), OpenAlex post-cutoff papers, ceiling and topic groups, the
likelihood-defined target, teammate coordination, re-asking the old multiple choice, C3 (back to
docs/discussions/retrieve_vs_fabricate/), the oracle, the extra semantic controls, the two-phase screen.

## Waiting for the user

1. Is this direction right? If yes, plan v2 and its audit files are archived.
2. The "knows" rule above, with the 0-2 bin check?
3. Main result = FA@1 and recall against random pushes; HR2 reported?
4. The communication rule file and the feedback skill (proposed in chat on 2026-10-13)?
