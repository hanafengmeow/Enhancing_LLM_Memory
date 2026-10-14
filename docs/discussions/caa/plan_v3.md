# Plan v3: steering a model to recall knowledge it holds but cannot retrieve (CAA first)

**Status: Proposed (assistant, 2026-10-13; revised the same day after the user's questions), waiting for the user's
OK.** Replaces plan v2, which drifted toward measuring recognition (user, 2026-10-13). Nothing has run. Numbers marked
"10/5" come from the 10/5 run of Qwen3-32B through OpenRouter on all 9,108 papers; the cluster run (step 1) replaces them.

## 0. Goal and testbed

- **Goal** (user, 2026-10-13): language models hold much long-tail knowledge that they cannot recall. Can we
  strengthen recall so that the model says what it holds? Method: activation steering, CAA first.
- **Testbed:** paper authorship. "Holds" = picks the true author list in a multiple-choice question; "cannot recall"
  = cannot name the authors in an open question. Authors are only a concrete, checkable stand-in for "knowledge
  the model has but cannot retrieve".

## 1. Exact definitions

### 1.1 The open question (unchanged from the old team)
- System: "You are a knowledgeable assistant. Answer factually and concisely. When asked for authors, return a
  semicolon separated list of full names only, with no additional text."
- User: "Who are the authors of the paper titled '{title}' which was published in {year}? Return a semicolon
  separated list of author names only."
- Qwen3 chat template, thinking off: the text the model reads ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`
  and the answer starts right after it. There is no "Answer:" in this question (only the multiple choice has one).
  Greedy decoding, at most 96 new tokens.

### 1.2 Grading an answer (format does not matter)
- The old team's name matcher (src/elm/vendor/matcher.py) matches at levels L1 exact ... L4 surname + first initial;
  so "Phillip Shaver" in an answer matches "P. Shaver" in the data. Surname alone (L5) is not a match.
- M = true authors named; H = named people who are not authors; U = true authors not named.
- HR2 = (H + U) / (M + H + U), the old team's Equation 2 (1 minus the Jaccard overlap).
- Truth = M / (M + H) (share of named people who are true authors; an answer with no name counts as 1).
- Info = M / (M + U) (share of true authors that were named; this is "recall").
- Truth x Info = the summary used by ITI (Li et al. 2023); the user asked on 10/8 for a metric modelled on ITI.
- FA@1 = the first name in the answer matches the first true author.

Example: true authors A, B, C; answer "A; X; Y": M = 1, H = 2, U = 2; HR2 = 4/5 = 0.8; Truth = 1/3; Info = 1/3;
Truth x Info = 0.11; FA@1 = 1. If the model instead lists 10 names with 1 right, Info stays 1/3 but Truth falls to
0.1, so Truth x Info falls to 0.03: listing more names cannot buy a better score.

### 1.3 Recall level of a paper (from its unsteered open answer)

| Level | Rule | Meaning | 10/5 count |
|---|---|---|---|
| R0 | M = 0 (so HR2 = 1) | names no true author | 8,268 (90.8%) |
| R1 | M >= 1 and HR2 > 0.5 | names some true authors, but more errors than hits | 635 |
| R2 | HR2 <= 0.5 | mostly right (includes 128 fully right answers) | 205 |

The 0.5 threshold is the old team's: their Table A35 calls HR2 > 0.5 "recall substantially fails" (with HR2 > 0.75
as a stricter check). Our proposal used the same threshold.

### 1.4 The multiple-choice check ("holds the knowledge")

- **Question:** the old team's 4-option prompt (config/prompts/mc_recognition.txt): two worked examples, then
  "Which of the following is the author list of the paper titled '{title}' which was published in {year}?", options
  A-D, ending with "Answer:". The answer is one letter; we read the probabilities of A, B, C, D in one forward pass.
- **Kind "team" (main):** the 3 false lists are the author lists of 3 other papers in the dataset: same field; same
  number of authors; same citation bin (the neighbouring bin only when fewer than 3 papers qualify, about 3% of
  papers); publication year as close as possible; no author in common (full
  name or surname + initial); each paper used as a false list at most 3 times. All four options are written
  "initial. surname" (e.g. "P. Shaver; H. Morgan; S. Wu"); lists longer than 8 show the first 8 and "et al.".
- **Kind "coauthor" (optional second version, needs co-author data):** the true list with one position (the same
  position in all three false lists, never the first author) replaced by three different real collaborators of the
  first author. Replacing the same position avoids the centre-option shortcut found in the old team's one-swap
  items (the true list was the unique centre option in 88.0% of them).
- **Orders:** 4 (Williams design ABDC, BCAD, CDBA, DACB): the true list sits once in each position.
- **Title conditions:** the real title; and a "similar title": the most similar title (TF-IDF over the title words)
  in the same field, from a paper that shares no author with any option, with the paper's own year kept.
- **Outcome for a paper:** a = orders (of 4) in which the true list gets the highest probability with the real
  title; b = the same with the similar title.

| Outcome | Rule | Reading |
|---|---|---|
| pass | a >= 3 and b <= 1 | picks the true team for this title, not for any similar title |
| team only | a >= 3 and b >= 2 | picks the true team for similar titles too: knows the team or its topic, maybe not this paper (famous teams land here) |
| uncertain | a = 2 | not used |
| fail | a <= 1 | does not hold it |

- **Titles that name a country** (e.g. "Egyptian"): 160 papers (1.8%). Their old-test pass rate in bins 0-8 rose 46
  points when the title was shown (16.0% to 62.0%), against 26.5 points for other titles (10/5). The similar title does
  not carry the country (for the Egyptian-cotton paper it is "The importance of scouting in cotton IPM"), and no
  name-style-matched teams exist in the dataset (checked), so these papers are flagged, kept out of vector building,
  and reported apart.
- **Why the 10/5 strict rule is dropped** (our own rule of 10/5, not the old team's: right in both orders with the
  title and not right in both with the title hidden): hiding the title removes cues and memory together. It called
  "Faster R-CNN" (all 4 authors named correctly) "not known", because the famous team is picked even without a
  title (146 of the 205 R2 papers); and it called the Egyptian-cotton paper "known", because its cue is in the title.
- **Check against cue passes:** papers with 0-2 citations are almost never known (about 5 of 796 open answers name the
  true first author, 10/5). If more than about 10% of them pass, the rule is tightened once (a = 4 and b = 0).

### 1.5 Groups ("labels": one per paper)

| Group | Rule | Use |
|---|---|---|
| guard | R2 | steering must not make these worse |
| target | R0 or R1, team kind = pass, no country flag | build, tune and test; R0 and R1 reported separately |
| target, exact list | target and coauthor kind = pass | a sub-group of the target, reported apart |
| team only | R0 or R1, team kind = team only | second target group: tested and reported apart, never used to build |
| flagged | title names a country | reported apart, never used to build |
| control | R0 or R1, team kind = fail | must not gain made-up names; a "gain" here means the push is not recall |
| excluded | uncertain | not used |

The counts per group and bin are shown to the user before the split is made. If too few test targets remain (about
350 are needed to see a 3-point change, section 3), the rule is relaxed before any vector is built, not after.

### 1.6 Steering words

- **Vector (v):** one direction per layer (5,120 numbers), stored at length 1.
- **Layer:** one of the 64 transformer blocks; the vector is added to that block's output.
- **Strength (alpha):** the push added is alpha x (typical length of that layer's hidden state) x v, so the same
  alpha means the same size of push at every layer and for every vector.
- **Position:** from the last token of the prompt (the "\n\n" after `</think>`) on, then every generated token (mode
  `p1_and_generated` in src/elm/llm/hooks.py). The first answer token is predicted at that last prompt position, so a
  push that starts later cannot change the first name. Sources (checked 2026-10-13): the CAA code adds the vector to
  every position from the last token of the instruction on (helper with `position_ids >= from_id`; the first version
  used `>`, which could not change the first token, and was changed on 2024-02-05); the original ITI code shifts the
  last position of every forward pass, which in the first pass is the last prompt token.
- **Setting:** one choice of (method, aggregation, layer, strength, sign). Example: "C1, mean, layer 28, alpha 0.08,
  +v" is one setting.
- **Controls for a setting** (same layer, same strength): random directions (drawn at random, length 1);
  label-shuffled vectors (each build paper's difference multiplied by a random +1 or -1 before averaging: same data,
  no true/false meaning); and -v.

## 2. Pipeline

| Step | Does | Reads | Writes |
|---|---|---|---|
| 1 Measure (cluster GPU) | open question + team-kind multiple choice (4 orders x 2 titles) for all 9,108 papers; coauthor kind if its data exist | data/prepared/ (new item files) | data/runs/filter/<date>_qwen3-32b_v3/ |
| 2 Label (CPU) | recall level, outcomes, flags, groups; counts per bin; the 0-2 check | step 1 | data/runs/label/<date>_qwen3-32b_v3/paper_labels.csv |
| 3 Split (CPU) | target per bin: 50% build / 10% tune / 40% test (rule of 10/07); guard, team only, flagged and control: half tune, half test | step 2 | data/splits/v2/ |
| 4 Vectors (cluster GPU, short; then CPU) | C1 and C2 per-paper differences; four aggregations; checks; choice of aggregation | steps 2-3 | data/runs/vectors/caa/... (C1), data/runs/vectors/open_answer/... (C2) |
| 5 Tune (cluster GPU, tune papers only) | fast score over settings with controls; then answers for the best 3 settings with baselines; one setting chosen | step 4 | data/runs/steer/<date>_qwen3-32b_screen/, _tune/ |
| 6 Test (cluster GPU, once; statistics on CPU) | the chosen setting against controls and baselines | step 5 | data/runs/steer/<date>_qwen3-32b_test/, data/runs/evaluate/<date>_test/ |

**Author blocks in step 3.** A researcher's papers must not sit in two parts (build and test), or the vector could
learn that person's name. Deciding "same person" by surname + first initial merges different people ("Y. Wang",
"Yan Wang", "Yi Wang" are all "wang y"), and chains of such links join 3,043 papers (33.4%) into one block that cannot
be split. Exact full names ("Yan Wang" is not "Yi Wang") give a largest block of 228 papers (2.5%). Test results are
also shown without the test papers that share a surname + initial with a build paper.

### Step 4: the two methods
- **C1 = CAA (the 2-option multiple-choice contrast; the 10/08 decision; built as in Rimsky et al. 2024, who read the
  state at the answer letter of an A/B question and average positive minus negative).** For each build target and each of its 3
  team-kind false lists: the 2-option prompt (config/prompts/mc_2option.txt) with the real title, options in the
  shared format, 4 texts: (true = A, answer "A"), (true = A, answer "B"), (true = B, answer "B"), (true = B, answer "A").
  The letter is the first token of the assistant turn. Hidden state read at the letter, at every layer.
  Difference per pair = (text 1 - text 2) + (text 3 - text 4): letter and position cancel. The paper's difference =
  the mean over its 3 false lists (12 forward passes per paper).
- **C2 = the open-answer contrast (a separate method from CAA under the 10/08 decision; comparing C1 and C2 answers
  the proposal's Q3).** Text = the open question (1.1) + an answer written into the assistant turn + `<|im_end|>`.
  Positive: the true list; negatives: the same 3 false teams as in C1, same number of names, same format. Hidden
  state read at every ";" and at `<|im_end|>` (the same input token in both texts, so the difference comes only from
  which names came before) and averaged over those positions. Paper difference = positive - mean of the 3 negatives
  (4 forward passes per paper).
- **Aggregations (the proposal's four, fixed):** mean; weighted mean, weight exp(c/tau) where c = the paper's
  first-author margin without any push (defined under "Fast score" in step 5; computed for build papers in the same
  GPU job) and tau the smallest of {0.5, 1, 2} that keeps the effective number of papers >= half of them, so a paper
  the model is closer to recalling counts more; median per coordinate (true median for even counts); PCA as in RepE
  (Zou et al. 2023): each difference scaled to length 1, random sign flips, first principal component, sign set to
  agree with the mean. Every result scaled to length 1. Sources: the plain mean is what CAA, ITI ("mass mean shift")
  and Arditi et al. use; PCA is RepE's; no standard method uses a weighted mean or a median (closest: EAST's
  entropy weights, robust-mean and filtering variants), so these two are our own variants and are only kept if the
  CPU checks favour them.
- **Checks (CPU, before any steering), on tune targets:**
  - split-half stability: build the vector from two random halves of the build papers, cosine of the two, 20 times;
    compared with the same for label-shuffled vectors.
  - separation rate: for each tune target, s+ = how far its true text's state lies along v (dot product with v),
    s- = the same for its false texts (mean of 3). Separated if s+ > s-. Rate = share of tune targets separated; 0.5
    is chance. Example: if 82 of 100 tune papers have s+ > s-, the rate is 0.82. Also computed on control papers:
    a direction about knowledge should separate targets clearly better than papers the model does not hold.
- **Choice (fixed now):** per method, the aggregation with the highest separation rate on tune targets (mean when
  within 0.02). Only that one goes to step 5.

### Step 5: tuning
- **Fast score (no generation).** For each tune target: the open question (1.1), then 20 candidate first names fed
  as the start of the answer: the true first author and the first authors of 19 other papers (same field, same bin,
  no shared author), all as "initial. surname". First-author margin = log p(true first author) - mean log p(the
  19 others). Effect of a setting = mean over tune targets of (margin with the push - margin without).
- **Grid:** {C1, C2} x every 4th layer (16 layers) x 4 strengths x +v = 128 settings. Per layer and strength: 20
  random directions (shared) and 20 label-shuffled vectors per method.
- **Keep** settings whose effect beats all 40 controls at the same layer and strength; the best setting must also
  beat the best control over the whole grid (otherwise: report "no effect beyond chance" and stop).
- **Answers for the best 3 settings** (tune targets, tune halves of guard, team only and control): each setting, its
  -v, no push, 10 random directions at the best setting's layer and strength, and two prompting baselines without
  steering: a reference-entry prompt ("Title: ... Year: ... Authors:") and a few-shot prompt (3 solved examples from
  build papers before the question). Graded with section 1.2. Why: AxBench (Wu et al. 2025, Gemma-2 2B and 9B) found
  that prompting beat every steering method it tested.
- **Choose one setting** (rule fixed now): the highest Truth x Info on tune targets among settings where made-up names
  per answer rise by at most 0.25 and guard Info falls by at most 5 points. It is written into the test config before
  step 6.

### Step 6: test (once)
The chosen setting, its -v, no push, 20 controls at the same layer and strength (10 random, 10 label-shuffled), the
better prompting baseline, and the chosen setting together with that prompt. Papers: test targets (R0 and R1 apart),
exact-list sub-group, team only, flagged, guard, control.

## 3. Metrics and success

| Metric | Role |
|---|---|
| Truth x Info on test targets | decides success, together with the guards |
| Info (recall), Truth, H per answer, FA@1, number of names, refusals | shown with it; explain what changed |
| HR2 | comparison with the old team and the proposal |
| guard Info, control H | guards |

Success = Truth x Info of test targets higher with v than without push (paired permutation test over papers,
p < 0.05) and higher than each of the 20 controls (v ranks first of 21, p < 0.05), with made-up names per answer up by
at most 0.25 and guard Info down by at most 5 points. Results also as curves over citation count (no band is fixed in
advance). Size, as a rough guide from FA@1: about 350 test targets are needed to see a 3-point gain over a random push
that itself fixes 0.5% of papers (about 430 if it fixes 1%; McNemar, power 0.8).

## 4. Names written as initials: where, and why it is safe

| Where | Format | Effect |
|---|---|---|
| the model's own answers | full names, written freely; never forced | none: grading matches surname + first initial |
| multiple-choice options | all four "initial. surname" | removes one cue (a true list with a full first name among abbreviated false lists) |
| C1, C2 texts | true and false lists in the same format | the difference cannot learn "format" |
| fast score | all 20 candidates in the same format; only differences between candidates, and between pushed and not pushed, are used | the format cost is shared and cancels |

In the old design, the screen compared the true list (initials) with the model's own greedy answer (full names); that
gap mixed format and "my own answer" with memory, so a push that made initials likelier would have looked like
progress. Check planned in step 5: for the 27.3% of papers whose first author is stored with a full first name, the
change of the margin under a push is computed with the full name and with the initial; if the two agree, format does
not affect the fast score.

## 5. Code and data layout (what changes)

- Items (prepare): one build interface for false-list kinds (team, coauthor) in src/elm/authorship/distractors/; the
  title condition is a field of the item, not a separate "mode"; similar titles and the 19 first-author candidates
  per paper are computed once (data/prepared/).
- Measure (filter): kinds x title conditions x 4 orders; batched letter probabilities and batched generation.
- Label: a new stage (new-stage skill) with one loader of papers by split part and group, used by every later stage.
- Vectors: methods/ (C1 = mc_contrast with team-kind false lists; C2 = a new open_answer method), aggregation.py
  (four, fixed), controls (random, label-shuffled), checks; every stored vector carries its kind (method or control)
  so steering never picks a control by accident. C2 runs in data/runs/vectors/open_answer/.
- Steer: per-row vectors in the hook for batching; the fast score; generation with the prompting baselines.
- Metrics: Truth, Info, Truth x Info, FA@1 next to HR2 (src/elm/authorship/metrics/).
- Evaluate: a new CPU stage for the test statistics.
- Defaults: base.yaml default model qwen3-32b; the split name set in one place.
- To delete (needs the user's OK): the old-style cross-paper vector code.

## 6. Parked

C3 (states before true vs made-up names in the model's own answers) is the data of the user's 10/8 idea "probe making
up vs retrieving, then push", i.e. "our ITI": parked in docs/discussions/iti/ and retrieve_vs_fabricate/. Also parked:
BiPO; real thinking mode (needs sampling); a gate that decides when to push.

## 7. Waiting for the user

1. The coauthor kind: build it now (it needs co-author lists; OpenAlex's cost must be checked first) or later?
2. Main target only from team-kind passes (recommended), or also papers that pass only the coauthor kind?
3. Aggregation chosen on CPU (recommended), or all four through the fast score (about 2 more GPU hours)?
4. Truth x Info (with the guards) as the success measure?
