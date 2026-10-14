# CAA plan v2: contrasts, vectors, steering, controls

**Withdrawn (2026-10-13):** replaced by [plan_v3.md](plan_v3.md) (proposed). Kept until plan v3 is approved, then archived.

**Status: Proposed (assistant, 2026-10-13), not decided.** Overview, terms and decisions: [plan_v2.md](plan_v2.md).
Stages here: vectors, screen, pre-register, confirm, test, selective steering (plan_v2.md 4).

## 1. Contrasts

A CAA vector is the average difference between the model's hidden states on two texts that differ only in the
thing we care about: the true author list vs a false one, for the same paper. Using the same paper removes topic
and fame from the difference; cross-paper vectors are not used (user, 2026-10-13). Every false list used to build a
vector is the team of a dev paper, so no test paper's team shapes a vector.

| Contrast | + side | - side | Read at | Question | Main risk | Damage to the whole |
|---|---|---|---|---|---|---|
| C1 judging (main) | 2-option question, true list vs one real team, shared name format, real title; the letter after "Answer:" points to the true list | the letter points to the false list | the letter | Q3: judging | it captures "agreeing with a shown answer", not memory | medium; the specificity check (section 5) catches it before the screen |
| C2 writing (main) | open prompt + true list, teacher-forced, shared format | open prompt + a real team of the same size | each ";" and the end of the list, where the input token is the same on both sides; averaged per paper | Q3: writing, in the format steering acts on | the difference mixes in which names were written | low; avoided by reading only at separators |
| C3 retrieve vs make up (diagnostic only) | the state before a true name in the model's own answer | the state before a made-up name in the same answer | the separator before each name | is there a "retrieving" state? (the user's 10/8 idea) | few papers, mostly famous ones | none for Update 1: not steered |

**C1 is four texts per paper.** Two different "fours" exist in this plan:
- The recognition test (measure stage) shows 4 options (true + 3 false) in 4 orders. It measures.
- C1 (vectors stage) shows 2 options (true + 1 false) in 2 orders, each followed by 2 letters: 4 texts. It builds.

Example, options "P. Shaver; H. Morgan; S. Wu" and another psychology team of three. Text 1: true list is A,
"Answer: A" (+). Text 2: true list is A, "Answer: B" (-). Text 3: true list is B, "Answer: B" (+). Text 4: true list
is B, "Answer: A" (-). Difference = mean(texts 1, 3) - mean(texts 2, 4): which letter and which position cancel out;
what remains is "the letter points to the true list".

**Why the model's own answer is not the C2 negative** (the user's question about famous papers):
- In high bins the own answer is often partly right: it names a true author for 52.5% of 4,097+ papers and 23.8% of
  1,025-2,048 papers (verified). Then the "false" side contains true names and the difference cancels them.
- It is longer: 4.8-6.2 names on average per bin, against 2.8-4.1 true authors. The difference also says "longer".
- It is in full names, the true list in initials: the difference also says "format".
- It is the model's own greedy choice: the difference also says "what I would say" (confidence).
- A real team avoids all four: same size, same format, both forced, no true names. The own answer stays for BiPO
  (user, 10/07), rewritten in the shared format.
- Averaging is not trusted blindly: the vectors stage shows whether the average is a shared direction or noise.

**Why C3 is only a diagnostic** (the user's point that it means nothing when no true name is said): correct. C3 needs
a true and a made-up name in the same answer. 92.5% of strict targets name no true author; answers with both kinds
were 688 of 9,108 on 10/5, and a true name appears in 1.9% of 0-2 answers vs 52.5% of 4,097+ answers. A vector from
them would come from famous papers and be applied to papers with nothing to retrieve. It is computed on ~400 dev
papers to see whether such a state exists and points like C1 or C2; steering with it waits until after Update 1
(topic parked in docs/discussions/retrieve_vs_fabricate/).

Removed: C0, the old-style cross-paper vector (user, 10/13); one-swap and random-list contrasts (shortcuts).

## 2. Aggregation: from many per-paper differences to one vector

Rethought after the contrasts changed: with matched negatives (same size, format, both forced), papers'
differences have similar scale, so the main reason for complex weighting is gone.

| Way | What | Decision and reason |
|---|---|---|
| mean | average difference, then scaled to length 1 | default: the CAA standard; comparable with the literature |
| one paper, one vote | each difference scaled to length 1, then averaged | the only alternative: stops a few papers from dominating |
| median per coordinate | -- | dropped: not a direction; our code took the lower middle value |
| exp(margin/tau) weights | -- | dropped: tau never tuned, weights collapse, the margin was a total log p. Weighting by the new recognition score: a check after Update 1 |
| PCA | first component of the differences | diagnostic only: it finds where papers differ most, not their shared change |
| trimmed mean, per-tercile vectors | -- | after Update 1, only if the vectors stage shows outliers or a clear split by citations |

For each contrast the vectors stage picks one way on CPU: the mean, unless one vote has a separation rate at least
0.05 higher (section 5). The screen then uses only that one, so the choice costs no GPU and no extra chances of luck.

## 3. Strength and positions

**Strength.** Every vector, null and control has length 1. alpha = a fraction of the typical hidden-state length at
that layer (median over content positions, without the first token and the chat-template tokens). The same alpha is
then the same push for +v, -v and every null: "scaled or not" is no longer a separate experiment, and every
comparison has equal length by construction. Grid: one shared set of 4 fractions, chosen in the vectors stage so
that it spans about 1-8 times the natural length of both contrasts' mean differences, the same for every vector and
null.

**Equal disruption.** For each setting the screen records the KL divergence between the steered and unsteered
next-token distributions. Across all null directions and strengths, the outcome is fitted as a smooth function of KL;
v's KL-adjusted effect = v's outcome minus that fit at v's KL. So v is compared with nulls that disturb the model as
much as it does.

**Positions.** The model writes one token at a time, and the first answer token is chosen from the state at the last
prompt position. For "Is love a 'basic' emotion?" the model starts with "Paula" (Niedenthal). In "generated only"
mode the vector is added only at answer tokens; when "Paula" is chosen there is no answer token yet, so it is chosen
unsteered, and steering acts only from the second token on, after the first author is fixed.

| Mode | Adds the vector at | Role |
|---|---|---|
| last prompt + generated | the last prompt token and every answer token | Phase A: the only mode that can change the first token without changing how the title is read |
| assistant turn | every position after the user message (template tokens and answer) | Phase B: the usual CAA choice |
| generated only | answer tokens | dropped: cannot change the first token |
| all | every token, the question included | dropped: changes how the title is read |

## 4. Controls: each one tests a rival explanation

| Control | Rival explanation it tests | Where |
|---|---|---|
| no steering, generated inside every steered job | batching or kernel noise | everywhere |
| -v | any push helps; Q1's second half | Phase B, confirm, test |
| sign-flip vectors (each build paper's difference times a random +1 or -1, then averaged) | the labels do not matter; any vector from these states helps | 20 per setting in the screen; 10 at the primary setting in confirm and test |
| random unit directions | any push of this size helps | 20 per layer and strength in the screen, shared by all vectors; 10 in confirm and test |
| v from unknown papers; v under a similar title; two wrong teams | the vector is about answering, about topic fit, or about lists in general | Phase B, test |
| KL adjustment (section 3) | the vector only flattens the output; papers chosen for being wrong gain from any flattening | every comparison |
| title hidden while steering | the vector carries a name cue | screen |
| record-style prompt, few-shot (3 build examples), empty-thinking prefill | a better prompt does as well, cheaper (AxBench) | confirm, test |
| alpha = 0 equals unsteered; a "1 name vs 6 names" vector changes the number of names; +v raises and -v lowers P(true letter) on unseen 2-option items | the pipeline is broken | vectors stage |
| oracle: each paper's own C2 difference applied to itself | no additive push can move this margin at all | vectors stage (score, fold 3); confirm (50 papers) |

So the screen has 40 nulls per setting and the confirm and test stages 20 at the primary setting. The 10/8 problems
are fixed this way, not by running more variants: equal lengths by construction, a distribution of nulls instead of
one random vector (the bar is the best null over the same grid), a position mode that reaches the first token,
labels from the same weights. More variants without these would only add lucky winners.

## 5. Vectors stage (GPU 1-2 h, then CPU)

- Hidden states from forward hooks on each layer's output (fixes the last layer being read after the final norm).
- Texts for folds 1-3 only (fold 4 stays untouched): C1 and C2 for every group, the same under a similar title, C3
  for ~400 papers. Differences saved in bf16 shards, outside git.
- "How far a state lies along v" = the dot product of the hidden state with the unit vector v.

| Check | How | Reading | Decision |
|---|---|---|---|
| Split-half stability | vector from two random halves of the build papers; cosine; 20 repeats | 0.8 = the halves agree; 0.05 = no shared direction | promote only if far above the sign-flip null |
| Separation rate on unseen papers | for each fold-3 paper, does its + text lie further along v than its - text? Share of papers where it does | 85 of 100 unseen papers = 0.85; a coin = 0.5 | promote only if it is at least 0.10 higher on targets than on unknown papers and on similar-title texts |
| C1 vs C2 | cosine per layer | high = judging and writing share a direction | Q3 |
| Topic fit | cosine of v with v built under a similar title | close to v's own stability = v is mostly topic fit | flag |
| Oracle, score only | each fold-3 target's own C2 difference applied to itself, 4 layers x 2 strengths | the most a perfectly specific push could move the margin | if even this cannot move it, stop (vectors gate) |
| Natural length per layer | -- | -- | the strength grid |
| Positive controls | section 4 | -- | fix the pipeline before any screen |

Why the specificity part matters: C1 is built from papers where the model already prefers the true list, so
"separates recognised papers" is expected by construction. A direction about memory must separate them better than
papers the model does not know, and better than the same texts under a wrong title.

## 6. Screen (score only, fold 3)

- **Outcome per paper and setting:** change in the first-author margin (selection); the list margin (secondary);
  first-token rank and flips (descriptive).
- **Phase A:** {C1, C2}, each with its chosen aggregation, x every 4th layer x 4 strengths; last prompt + generated;
  +v only; per layer and strength, 20 sign-flip and 20 random directions. Settings ranked by z against the pooled
  null; v's best setting compared with the best null setting over the same grid.
- **Phase B:** the top ~6 settings x {+v, -v} x {both positions}, plus the Phase B controls of section 4, the
  title-hidden margin, the KL adjustment and the failure signatures on every group.
- **Failure signatures (fixed now):** +v and -v both raise the true margin (not directional); true and real-team
  names rise together (style); the margin rises with the title hidden (name cue); gains on unknown papers above the
  nulls (cue or chance); more names, made-up names or refusals on unknown papers (a confidence shift); more initials
  or common surnames (format or fame drift).
- **Selection:** at most 3 settings; one primary written into prereg.md before any fold-4 answer is generated.
- **Cost:** Phase A ~1-2 h, Phase B ~2-3.5 h with settings batched per paper (per-row vectors in the hook).

## 7. Pre-register, confirm, test, selective steering

- **prereg.md** (this folder): the primary setting, the endpoints and their order, the guard margins, the analysis;
  its sha256 goes into run.json; frozen before confirm and again before test.
- **Confirm (fold 4, Update 1):** baseline; at most 3 settings; -v at the primary; 20 nulls at the primary layer and
  strength; record-style, few-shot and empty-thinking prompts; the oracle on 50 papers. Groups: target, multiple
  choice only, unknown, guard. Labelled exploratory (one fold).
- **Test (once):** the primary setting with baseline, -v, 20 nulls, the best prompt, and the primary setting on top
  of the best prompt (does steering add to prompting?). Before the 11/03 scratch wipe if possible.
- **Selective steering (optional):** only if per-paper effects split into helped and hurt in a way that a signal
  known at answer time predicts (first-token entropy, a familiarity probe at the last prompt token, the C3 detector).
