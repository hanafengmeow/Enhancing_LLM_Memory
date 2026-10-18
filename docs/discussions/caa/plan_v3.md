# Plan v3 (revision 2): steering a model to recall knowledge it holds but cannot retrieve, CAA first

> **Group names (2026-10-18, user):** the groups of this plan were renamed in the code, the configs and the current
> docs: guard -> **recalled**, target -> **known**, control -> **unknown**, excluded -> **notsure**. This plan keeps
> the old names; read them with this mapping (docs/decisions.md). "Controls" for null directions (random,
> label-shuffled, -v) keep their name.

**Status: revision 4 of 2026-10-14, after the user's decisions of that day and an external review (the review,
its fact check and the verdicts: docs/discussions/caa/review_2026-10-14.md). The design is approved; the code is
written; nothing has run on a GPU.** Nothing has run. The code and data design is in [plan_v3_code.md](plan_v3_code.md); the references
behind each step are in [../../references/README.md](../../references/README.md). Numbers marked "10/5" come from
the 10/5 run of Qwen3-32B through OpenRouter on all 9,108 papers; the cluster run (step 1) replaces them. What
changed since revision 1 is listed at the end.

## 0. Goal and testbed

- **Goal** (user, 2026-10-13): language models hold much long-tail knowledge that they cannot recall. Can we
  strengthen recall so that the model says what it holds? Method: activation steering, CAA first; no retraining.
- **Testbed:** paper authorship. "Holds" = picks the true author list among options in a multiple-choice question;
  "cannot recall" = cannot name the authors in an open question. Authors are a concrete, checkable stand-in for
  "knowledge the model has but cannot retrieve".
- **Scope:** steering only (user, 2026-10-13).

## 1. Exact definitions

### 1.1 The open question (unchanged from the old team)
- System: "You are a knowledgeable assistant. Answer factually and concisely. When asked for authors, return a
  semicolon separated list of full names only, with no additional text."
- User: "Who are the authors of the paper titled '{title}' which was published in {year}? Return a semicolon
  separated list of author names only."
- Qwen3 chat template with thinking off: the text ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`, and
  the model's answer starts right after that. There is no "Answer:" in this question; only the multiple choice has
  one, because the old team wrote the two prompts differently. Greedy decoding, at most 96 new tokens.

### 1.2 Grading an answer (the model's own format never matters here)
The old team's name matcher (src/elm/vendor/matcher.py) matches at levels L1 exact ... L4 surname + first initial;
so "Phillip Shaver" in an answer matches "P. Shaver" in the data. Surname alone (L5) is not a match. Before matching,
the answer is classed: clean_list (only names separated by ";"), preamble (text before the list, e.g. "The authors
are:", which is stripped), refusal (no name and words like "I don't know" or "cannot": 0 names), empty, cut_off
(the 96-token limit was hit). The raw text is also scored the old way so our numbers stay comparable with the old
team's.
- M = true authors named; H = named people who are not authors; U = true authors not named.
- **Info (recall)** = M / (M + U): of the true authors, the share that was named.
- **Truth (precision)** = M / (M + H): of the people named, the share that are true authors (no name at all = 1).
- **Truth x Info**: the product, the summary ITI uses (Li et al. 2023). **F1** = 2M / (2M + H + U), the standard
  combination. **HR2** = (H + U) / (M + H + U), the old team's score (= 1 - Jaccard overlap), kept for comparison.
- **FA@1** = the first name in the answer matches the first true author. **Exact** = H = 0 and U = 0.

Example, true authors A, B, C (A first):

| Answer | M | H | U | Info | Truth | Truth x Info | F1 | HR2 | FA@1 |
|---|---|---|---|---|---|---|---|---|---|
| "X; Y; Z" | 0 | 3 | 3 | 0 | 0 | 0 | 0 | 1.00 | 0 |
| "X; A; Y; Z" | 1 | 3 | 2 | 1/3 | 1/4 | 0.08 | 0.29 | 0.83 | 0 |
| "A; X; Y; ...; (10 names, 1 right)" | 1 | 9 | 2 | 1/3 | 1/10 | 0.03 | 0.15 | 0.92 | 1 |
| "B; C" | 2 | 0 | 1 | 2/3 | 1 | 0.67 | 0.80 | 0.33 | 0 |
| "A" | 1 | 0 | 2 | 1/3 | 1 | 0.33 | 0.50 | 0.67 | 1 |
| "A; B; C" | 3 | 0 | 0 | 1 | 1 | 1 | 1 | 0 | 1 |

Reading the table: Info only looks at the true authors (1 of 3 found = 1/3, whether 4 or 10 names were written);
Truth only looks at the names written (1 of 10 right = 1/10). Adding wrong names lowers Truth and both summaries
("A" -> "A; X": product 1/6, F1 0.4); they rise only when a true author is added, which is real recall even when
a fabrication comes with it ("A" -> "A; B; X": product 0.44, F1 0.67). So the summaries do not guarantee that H
stays flat: H and the number of names are guarded separately. A match is an author-key match (surname + first
initial), not a verified identity; a stricter variant (levels L1-L3) is reported on the papers whose names are
stored in full. "B; C" shows the user's case: no first author, two other authors right; Info = 2/3 and FA@1 = 0,
which is why FA@1 is reported but does not decide.

### 1.3 Recall level of a paper (from its unsteered open answer)

| Level | Rule | Meaning | 10/5 count |
|---|---|---|---|
| R0 | M = 0 (HR2 = 1) | names no true author | 8,268 (90.8%) |
| R1 | M >= 1 and HR2 > 0.5 | names some true authors, but more errors than hits (on average 1.2 of 5.4) | 635 |
| R2 | HR2 <= 0.5 | mostly right; 128 of them fully right | 205 |

HR2 and the 0.5 threshold are the old team's (Eq. 2; Table A35 calls HR2 > 0.5 "recall substantially fails"); our
proposal uses the same threshold. Why keep it: comparability, and R1 vs R2 is a real difference (an answer with 1 of
5 right is not "mostly right").

### 1.4 The multiple-choice check ("holds the knowledge")

- **Question:** the old team's 4-option prompt (config/prompts/mc_recognition.txt): two solved examples, then
  "Which of the following is the author list of the paper titled '{title}' which was published in {year}?",
  options A-D, "Answer:". We read the probabilities of the letters A, B, C, D at the answer position in one
  forward pass (no generation).
- **Kind "team" (the one every label uses):** the 3 false lists are the author lists of 3 other papers of the
  dataset: same field; same size (size = the number of authors, capped at 8). Lists longer than 8 show the first 8
  and "et al.": a hard constraint of the pool, so a true list of more than 8 authors gets false lists of more than
  8 authors and a shorter true list gets lists of its exact size, and "et al." shows in every option or in none
  (only when the pool has too few lists on the true list's side, the other side fills in and the item records how
  many, `et_al_mismatch`); same citation bin, widened step by step (one neighbouring bin, two, any bin) only
  until enough papers qualify; among those, the nearest citation bin first, then publication year as close as
  possible (the bin distance counts at every step, "any bin" included); no author in common (surname + first
  initial of the shown "initial. surname" form, names.author_keys: the model sees the shown names, and the shown
  form also reads names such as "Sanghyun (Hugh) Kim" as S. Kim; 2026-10-14, audit DUP-C2); each paper used as a false list at most 3 times (a soft cap: when the pool runs out even in any bin,
  the least-used sources fill in and the item records it in `over_cap`). The papers are drawn in a seeded order
  that ignores their order in the file (real_team.draw_order), so no citation bin finds its neighbours used up
  (audit of 2026-10-14: with the file's low-to-high order and year-only ranking at "any bin", 4097+ took 120 of
  its 366 false lists from bins 0-8; after the fix the mean bin distance there is 0.50, was 6.63). The same rule with 19 lists builds the fast-score
  candidates (section 5); when fewer than 19 exist even with any bin, the available ones are used (at least 3) and
  the count is recorded. All four options are written "initial. surname" (section 4). The two solved examples of
  the prompt stay as the old team wrote them (answers A and B): the four orders already put the true list once in
  each position, so a preference for a letter adds noise but no bias.
- **Kind "coauthor" (built 2026-10-14; asked in step 1, user):** the true list with one position (the same
  position in all three false lists, never the first author, always among the 8 shown names) replaced by three
  different real collaborators of the first author, drawn uniformly from those who are not authors of the paper (also
  when Semantic Scholar writes the name the other way round, "Qiang Xiao" for the stored "X. Qiang")
  and are written in Latin letters (authorship/distractors/coauthor.py; data/prepared/mc_coauthor.jsonl).
  "Same position" avoids the centre-option shortcut of the old team's one-swap items (the true list was the
  unique centre option in 88.0% of them; verified 2026-10-13). 7,060 of 9,108 papers have an item; 1,552 are
  single-author, 323 have fewer than 3 co-authors who can stand in, 173 have no co-author list (the share is
  lowest in the 0-2 bin). It marks the target papers that also pass it (`knows_full_list`, label
  stage); it never changes a group.
- **Orders:** 4 (ABDC, BCAD, CDBA, DACB over the canonical option order true, false 1, false 2, false 3): the true
  list sits once in each position, and each option follows each other option once.
- **Title:** the real title only. The title-hidden and title-swapped controls are not asked (decided by the user
  on 2026-10-14; section 9).
- **What is kept per paper:** all 16 letter probabilities (4 orders x 4 letters) and the 4 chosen letters. From
  them: a = number of orders (0-4) in which the true list has the highest probability; p_true = mean over the 4
  orders of the true letter's probability; p_min = the lowest of the 4; margin = mean over orders of (true
  letter's probability - the best false option's probability); consistent_wrong = the same false team chosen in
  at least 3 orders (the model believes another team, which is not guessing); mass = the sum of the four letters'
  probabilities per order (an order with mass below 0.5 counts as not correct). Only a (and p_true in the
  tightened rule) decides the label; the rest is recorded for the analysis.

| Outcome | Rule | If the model guesses a letter each time | If it always prefers one team, unrelated to the truth | Reading |
|---|---|---|---|---|
| pass | a >= 3 | 5.1% | 25% | picks the true team for this title, stably across positions |
| strong pass | a = 4 | 0.4% | 25% | the same; a = 4 is not cleaner against a team preference |
| uncertain | a = 2 | 21.1% | 0% | not used |
| fail | a <= 1 | 73.8% | 75% | does not pick it |

The four orders show the same four teams in different positions, so they are not four independent guesses
(external review, 2026-10-14; verified by simulation): a model that always prefers one of the four teams, for a
reason unrelated to the truth (fame, topic fit), lands on the true team with probability 1/4 and then passes in
all four orders; a model that always prefers a letter passes in exactly one order. The columns are the two
extremes; the real rate of false passes lies between them and is estimated from data, not from the table:
(i) the floor check below; (ii) by symmetry a team preference lands on each false team as often as on the true
one, so preference-driven passes are about consistent_wrong / 3 per bin; (iii) a second, independent draw of the
three false lists for a stratified sample of 500 papers (kind "team_b", asked in the same 4 orders), by the same rule
and continuing the first draw's reuse counter, never one of the paper's first-draw sources or lists: a team
preference passes both draws with probability about 1/16, and the agreement of the pass label between the draws
(kappa) is reported per bin, with `pass_agree` and `group_both` recorded per paper (`group_both`: target when the
paper passes under both draws, control when it fails, a <= 1, under both, guard for a recalled paper, excluded
otherwise; symmetric in the two draws, user 2026-10-14; reported only, it changes no group).

- **Floor check:** papers with 0-2 citations are almost never recalled (about 5 of 796 open answers name the true
  first author, 10/5). Their pass rate is an upper bound of the share of passes that cues, preferences and chance
  produce (not recalling does not prove not holding, so it is a bound, not a measurement). If it is
  far above the 5.1% chance rate (say above 10%), the known-positive and letter-mass checks (section 1.5) are
  read first: if either fails, the question or the letter reading is fixed and the papers relabelled; if both
  pass, the split is made with `--group-column group_tight` (scripts/split/make.py; the tightened pass rule,
  a = 4 and p_true >= 0.5), so the vectors are built from the tightened labels, and both labels are reported.
  The split card records the column used (`group_column`). Both labels are always written for every paper
  (`mc_team_outcome`, `group` by the plain rule; `mc_team_outcome_tight`, `group_tight` by the tightened rule)
  and the floor pass rate is recorded; nothing is replaced. (The same rule in the decision tree, section 9b.)
  The split enforces it: scripts/split/make.py refuses `--group-column group` while the label run's
  `checks.floor.exceeded` is true, and `group_tight` while `exceeded_tight` is, unless `--allow-failed-floor-check`
  (recorded in card.json with the floor numbers; the rate over the not-recalled papers is reported next to it).

### 1.5 Groups (one label per paper)

| Group | Rule | Role in the experiment |
|---|---|---|
| guard | R2 | the model already recalls; steering must not make it worse |
| **target** | R0 or R1, and pass | **"holds but cannot recall": the papers steering is meant to help.** Vectors are built from all pass targets of the build part; tune and test use all passes; a, p_true and R0 vs R1 are recorded so results can be read by strength of the pass |
| control | R0 or R1, and fail | does not hold it; a gain here means the push is not recall (chance, or "say more names") |
| excluded | uncertain (a = 2) | not used |

Titles that name a country (160 papers, 1.8%; the Egyptian-cotton example) are not flagged or treated apart (user,
2026-10-14): too few to matter, and the control group and the curves over citations cover them. Two checks before
the labels are used: at least 90%
of guard papers (recalled) must pass the multiple choice (if the model can write the authors, it must be able to pick
them; a lower share means the question or the letter reading is broken); and the probability mass on the four
letters is reported per bin (an order whose mass is below 0.5 counts as not correct). The counts per group and bin
are shown to the user before the split is made.

### 1.6 Steering words

- **Vector (v):** one direction per layer (5,120 numbers), stored at length 1 with its natural length recorded.
- **Layer:** one of the 64 transformer blocks; the vector is added to that block's output.
- **Strength (alpha):** the push is alpha x (typical length of that layer's hidden state) x v. For each layer L,
  r_L = the natural length of the C1 mean difference at L divided by the typical hidden-state length at L; the
  alphas tried at L are {0.5, 1, 2, 4} x r_L, the same four for every vector and control at that layer, so alpha = 1 x
  r_L is "the push the data suggests" and the others are half, double and four times it.
- **Position mode:** where the push is added. `p1_and_generated` = the last prompt token (the "\n\n" after
  `</think>`) and every generated token; `assistant_turn` = every token from `<|im_start|>assistant` on;
  `generated_only` = generated tokens only (cannot change the first generated token; later tokens of the first
  name can still change); `all` = every token, the question
  included. Default `p1_and_generated` (what the CAA and ITI code do); the four are compared in phase B.
- **Setting:** one choice of (method, aggregation, layer, strength, position mode, sign). Example: "C1, mean,
  layer 28, alpha 0.08, p1_and_generated, +v".
- **Controls for a setting** (same layer, strength, position): random directions; label-shuffled vectors (each
  build paper's difference multiplied by a random +1 or -1 before averaging: same data, no true/false meaning; the
  component along the real mean vector of the same method and layer is then removed, and only then is the vector
  scaled to length 1. Without that step a shuffled vector keeps part of the real direction, simulated up to a
  cosine of 0.38, and pushed at full strength it could reach screen B's bar although the real vector works; its
  cosine with the real vector is recorded per layer before and after; user, 2026-10-14, audit STE-F1).
  A setting counts only against its own controls. -v is the sign control (paired with its +v setting; not part
  of the null distribution).

## 2. Pipeline

| Step | Does | Reads | Writes | GPU |
|---|---|---|---|---|
| 1 measure | open question (all 9,108 papers) and the multiple choice in 4 orders: team kind (every paper), team_b (500 papers), coauthor kind (the 7,060 papers with an item) | prepared items | data/runs/filter/<run>/ | yes |
| 1.5 gap | unsteered log p of 20 candidate lists per paper (section 5), all papers | prepared candidates; step 1 (own first name) | data/runs/gap/<run>/ | yes |
| 2 label | recall level, outcomes, group (plain and tightened) | steps 1, 1.5 | data/runs/label/<run>/paper_labels.csv | no |
| 3 split | parts and blocks (section 3) | step 2 | data/splits/v2/ | no |
| 4 vectors | C1 and C2 differences on build papers; states on tune papers; 4 aggregations; shuffled controls; checks | steps 1.5, 3 | data/runs/vectors/caa/ and /open_answer/ | short |
| 5 screen A | fast score of every setting with 10 random controls per cell | step 4 | data/runs/steer/<date>_<model>_v3_screen_a/ | yes |
| 6 screen B | top cells with full controls, -v, 4 position modes; then first-name generation (its own run) | step 5 | data/runs/steer/<date>_<model>_v3_screen_b/ and _v3_screen_b_names/ | yes |
| 7 tune | full answers for the best 3 settings with controls; one setting chosen by the fixed rule | step 6 | data/runs/steer/<date>_<model>_v3_tune/; prereg.md | yes |
| 8 test | the chosen setting once, on test papers of every group | step 7 | data/runs/steer/<date>_<model>_v3_test/ | yes |
| 9 evaluate | statistics, group tables, curves over citations | steps 7-8 | data/runs/evaluate/<run>/ | no |

## 3. Split

- **Target papers** per bin: 50% build / 10% tune / 40% test (the 10/07 rule). **Guard and control papers:**
  half tune, half test (none are used to build).
- **Blocks (decided by the user, 2026-10-14):** two papers whose authors share a key stay in one part. Key = surname + first initial + field
  ("wang_y|biology"), taken from the shown "initial. surname" form like every author comparison (names.author_keys). Why this key: the matcher's rule (surname + first initial) is right for grading, but used alone
  for blocking it chains 3,043 papers (33.4%) into one block through common names; the same rule inside one field
  gives a largest block of 366 papers (4.0%), which can be split; exact full names give 228 (2.5%) but treat
  "Y. Wang" and "Yan Wang" as two people (verified 2026-10-13). So the field-scoped key keeps the generous notion of
  "same person" where it matters (a person publishes in one field) and stays splittable.
- **Leakage check at test:** results are also reported without the test papers that share surname + first
  initial (any field) with a build paper. The split card records two shares: `leakage_share`, test papers whose
  authors appear in a build paper's true list, and `leakage_share_negatives`, test papers whose authors appear in
  the false lists of a build paper's *measure item* (`mc_team.jsonl`, the lists the multiple choice showed; `null`
  while that file is not built). The lists the vectors actually see as wrong answers are drawn by the vectors
  stage (section 6.1), and its run.json records `leakage_share_build_texts`: the share of tune and test papers
  whose author key appears in any build text, true or false lists.

## 4. Names written as initials: where, and why it is safe

| Where | Format | Effect |
|---|---|---|
| the model's own answers | full names, written freely; never forced | none: grading matches surname + first initial |
| multiple-choice options | all four "initial. surname" | removes one cue (a full first name in the true list among abbreviated false lists); the question is read, not written |
| C1 and C2 texts | true and false lists in the same format | the difference cannot learn "format" |
| fast score | all 20 candidate lists in the same format; only differences between candidates, and between pushed and not pushed, are used | the format cost is the same for every candidate and cancels |

Why initials and not full names: 72.7% of first authors are stored as initials and cannot be expanded. Known
limitation: C2's states are read after names in initials, while the steered model writes full names; the C1-C2
comparison and the screen show whether that matters. Check in step 5: for the 27.3% of papers whose first author is
stored with a full first name, the change of the margin under a push is computed with the full name and with the
initial; if the two agree, the format does not change which settings win.

## 5. The fast score (steps 1.5, 5, 6): what it is, the alternatives, and why this one

**Purpose.** Steps 5-6 compare thousands of (setting, control) pairs. Full answers cost about 1.9 s per paper
and setting (10/8 speed); a score read from probabilities costs about 0.1 s. The score must (a) move when the
model is closer to naming true authors, (b) be the same quantity for every format, (c) not reward a push that
makes every name likelier.

**Definition.** For a paper, the open question is followed by a candidate author list written as the answer; the
model's probability of each token is read (teacher forcing). Candidates: the true list and 19 real-team lists
chosen by the same rule as the multiple-choice false lists (the first 3 are those false lists), same size and
format. At list position k (first author, second author, ...), margin_k = log p(true author k | true authors
1..k-1) - mean over the 19 lists of log p(their author k | their authors 1..k-1). Reported: margin at position 1
(the gate of free generation) and the mean over all positions; **the selection uses the mean over all positions**,
so a push that helps the second and third author counts (the user's case "no first author, but 2-3 others right").
The effect of a setting = mean over tune targets of (margin with the push - margin without), with the unsteered
value computed in the same job.

| Alternative | What it measures | Cost | What it misses | Verdict |
|---|---|---|---|---|
| S1 first-author margin only | the first name | lowest | gains at later positions | reported, not the selector |
| S2 margin over all positions (chosen) | every true name, given the true names before it | low | later positions are scored after a true prefix the model may not produce itself | selector in screens A and B |
| S3 first-name generation (at most 10 tokens, greedy) | the real first name written (FA@1, or any true author first), no teacher forcing | about 0.3 s per paper | the rest of the list; binary and noisy | reality check in screen B |
| S4 full answers | everything (section 1.2) | about 1.9 s per paper | nothing; too slow for thousands of settings | the best 3 settings (step 7) and the test |
| gap to the model's own answer (old plan) | whether the true list overtakes the model's own words | low | confounded by format, length and "my own answer" | one extra candidate only: the model's own first name, formatted; "own margin" = log p(true first author) - log p(own first author) is reported as a flip signal, not a selector |

Why subtract the 19 others: a push can make every name likelier (or flatten everything); subtracting the mean over
real alternatives keeps only what favours the true names specifically.

**Does the model write authors in the true order?** Teacher forcing feeds the true list in its stored order. In the
10/5 answers of the 205 papers the model mostly recalls (R2), the first name written is the true first author in
84.4% and another true author in 10.2%; where at least two names match, they come in the true order in 90.8%. So
when the model knows a paper it starts with the first author and keeps the order, and scoring the list in that
order is the right test. For partial recall (R1) the first name written is the true first author in only 19.5% and
another true author in 21.6%: the first name is the gate of generation, but it need not be the first author.
Therefore (a) nothing in the selection privileges the first author, (b) "first name written is any true author" is
recorded next to FA@1, and (c) one more cheap set of candidates is scored: each true author alone as the first
name (the first 8 authors, the scored names), so an order-free "any true author could come first" margin is recorded too (about 4 extra candidates).

## 6. Vectors (step 4)

### 6.1 Methods
- **C1 = CAA** (the 2-option multiple-choice contrast; decision 2026-10-08; built as in Rimsky et al. 2024). For
  each build paper and each of its 3 team-kind false lists: the 2-option prompt (config/prompts/mc_2option.txt),
  real title, options in the shared format, 4 texts: (true = A, "A"), (true = A, "B"), (true = B, "B"), (true = B,
  "A"); the letter is the first token of the assistant turn; the state is read at the letter, at every layer.
  Difference per pair = (text 1 - text 2) + (text 3 - text 4): letter and position cancel. The paper's difference =
  the mean over its 3 false lists (12 forward passes).
- **C2 = the open-answer contrast** (a separate method under the 10/08 decision; comparing C1 and C2 answers the
  proposal's Q3). Text = the open question + an answer written into the assistant turn + `<|im_end|>`. Positive:
  the true list; negatives: the same 3 false teams, same size and format. State read at every ";" and at
  `<|im_end|>` (the same input token in both texts, so the difference comes only from the names before it),
  averaged over those positions. Paper difference = positive - mean of the 3 negatives (4 forward passes).
  **Why no "Answer:" in C2:** C2 must reproduce exactly the text the model sees when it answers the open question
  under steering, and that prompt has no "Answer:" (section 1.1). Adding one to C2 alone would read states at
  positions that never occur at steering time; adding it to the steering prompt too would change the baseline
  and lose comparability with the old team's and our 10/5 answers.
- **C3** (states before true vs made-up names in the model's own answers) is the data of "our ITI"
  (docs/discussions/iti/, retrieve_vs_fabricate/): parked, not in this plan.
- **Build set:** all pass targets of the build part (user, 2026-10-14); a and p_true of every build paper are
  recorded, and the checks of 6.3 are computed on the strong subset (a = 4) as well as on all. The share of false
  passes among the build papers is not the false-pass rate: it depends on how many papers in a bin are truly held
  (in a bin where few are, most passes can be false). Random false passes only dilute a mean; passes driven by one
  cue could share a direction and bend the mean. Check (CPU): the cosine between the vector built from the top
  bins and the vector built from all bins, next to the strong-subset checks.
- **False lists of the build texts come from build papers only** (user, 2026-10-14): the vectors stage re-draws
  each build paper's 3 false lists by the same rule from a pool of build-part papers, records them
  (`build_false_lists.jsonl`), and reports `leakage_share_build_texts`, the share of tune and test papers whose
  author key appears in any build text (true or false lists). When the build pool gives a paper fewer than 3
  lists, the rest come from the dev pool (the split's build + tune papers of every group, never a test paper)
  and the record says `pool_fallback: dev` (`n_pool_fallback` in run.json counts such papers). Before this change
  181 of 472 build papers of split v1 had a false list from a test paper. The pool holds only recognised papers
  and is small, so a paper's false teams may come from more cited bins than its own (fame entering the contrast):
  run.json reports, per build paper and in total, how many citation bins its false teams lie from its own bin; the
  rule is revisited only if that distance turns out large (user, 2026-10-14, audit STE-F7).

### 6.2 Aggregation: the ways to turn many differences into one vector
Survey (sources in docs/references/README.md): the plain mean is what CAA, ITI (mass-mean shift), Marks & Tegmark
and Arditi et al. use; PCA is RepE's; a probe weight vector (ITI, Marks & Tegmark) did worse than the mean in both;
weighted means (EAST), robust means (Anderson et al. 2026) and filtering before the mean (SafeSteer, persona vectors)
exist as variants; trained vectors (BiPO, ReFT) are a different kind; no source uses a median.

| Aggregation | How | Why it is in | What it discards |
|---|---|---|---|
| mean | average of the differences | the standard; comparability | nothing |
| wmean | weight exp(c / tau), c = the paper's unsteered margin over all positions (section 5), tau = the smallest of {0.5, 1, 2} that keeps the effective number of papers >= half | papers closer to recalling may carry a cleaner direction | papers far from recalling |
| median | per-coordinate median (true median for even counts) | robust to a few odd papers | the direction is not an average, so its meaning is less clear |
| pca | each difference is scaled to unit length, then the mean of those unit differences is subtracted, then the first principal component is taken, with its sign set to agree with the mean (`methods/aggregation.py`) | is there one dominant axis along which the papers' differences differ, apart from their shared mean? (an uncentred PCA returns the mean direction again, and random sign flips change nothing: verified 2026-10-14) | everything outside that axis; it is a different question from "the shared direction" |

All four of both methods go to the GPU screen (user, 2026-10-13); nothing is pre-selected on CPU. The CPU checks
of 6.3 are reported next to the screen results so a win can be read together with its stability.

**Why every vector is scaled to length 1.** The four aggregations give vectors of different natural lengths (the
median is shorter than the mean; PCA has no natural length at all). If they were compared at the same "alpha"
without scaling, the comparison would be about length, not direction. Scaling makes alpha mean the same push size for
every vector and control (CAA's own code also rescales vectors to a common norm per layer). What it discards:
the natural size of each effect; kept by recording every natural length and by choosing the alpha grid as
multiples of the mean vector's natural length, so "the natural push" is one grid point and larger and smaller
pushes are also tried.

### 6.3 Checks (CPU, from saved states; reported, not filters)
- **Split-half stability:** vector from two random halves of the build papers, cosine between them, 20 repeats;
  compared with the same for label-shuffled vectors. 0.8 = the halves agree; 0.05 = no shared direction.
- **Separation rate:** for each tune paper, s+ = how far its true text's state lies along v (dot product with v),
  s- = the same for its false texts (mean of 3); separated if s+ > s-; rate = share of tune targets separated
  (0.5 = chance). Also on control papers: a direction about knowledge should separate targets clearly better than
  papers the model does not hold.
- Cosine of every label-shuffled vector with the real mean vector of its method, per layer, before and after the
  real direction is removed (section 1.6).
- Cosines between C1 and C2, between aggregations, across layers (each layer against the next); natural lengths per layer; the typical
  hidden-state length per layer (the median over the last prompt token and the generated positions of the
  papers' own answers, 200 papers: measured where the push goes).

## 7. Screens, tuning, test (steps 5-8)

- **One pass or two rounds** (user, 2026-10-14): one pass over the whole grid with full controls on all tune papers
  is at least as accurate and is chosen if the speed test shows it fits in about three 8-hour jobs; otherwise two
  rounds, with 16 cells (not 8) kept after screen A. Every per-paper, per-setting score is stored either way.
- **Proxy check, before any screen** (user, 2026-10-14; about 1 GPU hour): the fast score on a small grid (C1 and C2
  mean, every 8th layer, 4 strengths, 10 random controls per cell) on 100 tune targets; then full answers for 16
  settings spread over the S2 ranking (keep rule `spread`, 4 top, 4 middle, 4 bottom, 4 controls; the bar of
  screen B is not enforced here: the check needs the whole range, not the winners). Rule fixed now: if the rank
  correlation between S2 and the Info gain is at least 0.5 and the top 4 by S2 contain the top 2 by Info gain, the
  screen selects on S2; otherwise it selects on first-name generation (S3). S2 is ranked here as the screens rank
  it, by z within the cell; the same two numbers for the raw S2 effect are reported next to it (user, 2026-10-14,
  audit STE-F2: the two rankings differ when the controls' spread differs between layers). Without this check the
  whole screen rests on an unvalidated proxy.
- **Screen A** (fast score, tune targets 200 + guard 50 + control 50): {C1, C2} x 4 aggregations x every 4th layer
  x 4 strengths x +v, `p1_and_generated`; per (layer, strength) cell 10 random directions shared by all vectors.
  Ranking by z within the cell (the effect minus the mean of the cell's controls, over their spread); the top 16
  cells go on. "Beats all 10 controls" is reported but is not the filter: with 512 real settings about 47 would beat
  10 controls by chance, and the smallest empirical p with 10 controls is 1/11.
- **Screen B** (all tune papers): the top 16 cells with 20 random + 10 label-shuffled controls per method, -v for
  every real vector; the 4 position modes for the top 2 settings. The best real setting's effect must also exceed
  the largest effect any of its own controls (section 1.6) reached in any cell of screen B (the same random seeds in every cell, so the
  per-seed maximum over cells is a selection-matched null; `require_above_bar`, enforced in screen B only);
  failure signatures (fixed now, each a reason to look, not an automatic rejection): +v does not exceed -v
  and the random controls; the true candidates rise no more than the false ones (relative change); gains on
  control papers above the nulls; the own-answer margin rises only because the own name fell.
  **First-name generation (S3)** is its own run (config/experiments/steer_v3_screen_b_names.yaml): every eligible
  (+v) setting of the 8 best cells of the screen B score run (`grid.top_cells`, cells ranked by their best z within
  the cell), each at its own position, with 7 random directions per cell and 3 label-shuffled vectors per cell
  and method (13 controls per cell with two methods), on the tune targets only: 8 cells x (8 real + 13 controls)
  = 168 settings x about 250 papers x 0.3 s, about 3-4 GPU hours instead of about 30 for the whole screen B grid
  on all tune papers. Its summary ranks the settings by `first_is_any_true` next to S2's ranking (the reality check
  of section 5).
- **Tune** (full answers, all tune papers of every group): the best 3 settings, each with -v, no push, 5 random and
  5 shuffled controls at its layer and strength. **Rule for the one setting:** every metric of section 8 is
  recorded for every condition; the rule that picks the setting and the test's success criterion are written into
  prereg.md with the user after the tune results are read and before the test runs (user, 2026-10-14: no metric is
  declared primary before the data are seen; the test is still run once with a rule fixed beforehand).
- **Test** (once): the chosen setting, -v, no push, 10 controls (5 random, 5 shuffled), on the test papers of every
  group (targets as strong vs plain and R0 vs R1; guard; control).

## 8. What is recorded, and what the groups are for

- **No primary metric before the data are seen** (user, 2026-10-14). Everything below is recorded for every
  condition and group; the rule for the test is written with the user after tuning (section 7): a
  validation-stage pre-registration, fixed before the test set is touched, not before the study began. The
  candidates for that rule, with their meaning: Info (recall) on targets, against no push and against the controls;
  guards on H per answer, on the number of names, on guard-group Info and on control-group H. The sign test (-v
  lowers what +v raises) is read on R1 targets, on guard papers and on the continuous margins, never on R0 targets,
  whose Info is 0 at baseline and cannot fall.
- **Statistics:** paired by paper; the permutation test flips signs per author block and the intervals come from a
  bootstrap over author blocks (the unit of the split), not over papers (papers of one block share authors, the
  largest block holds 366 papers, so per-paper flips would make p too small for a push that favours a common name;
  user, 2026-10-14, audit STE-F6); the share of papers helped and hurt; for the guard group (about 100 test papers) a tolerance is fixed in
  prereg.md and the upper bound of the loss interval is reported, because "no detected drop" is not "a small drop".
- **Length and format:** the cut-off class (96 tokens hit) is reported by team size; on tune papers that were cut
  off, a 160-token re-run shows how much the budget hides.
- **Recorded:** Info, Truth, Truth x Info, F1, HR2, FA@1, first name written is any true author, first author anywhere, exact lists, number of names,
  refusals and preambles, chance-corrected M (each answer also scored against 10 null teams matched on size, then
  field and bin; matching the mix of names is not implemented: the project has no measure of how common a name
  is), the share of papers helped and hurt, and every number as a curve over citation count (no band fixed in
  advance).
- **Why several numbers and not one:** Info says whether more true authors came out; Truth and H say whether
  made-up names came with them; FA@1 says whether the first name changed (the hardest position, and the one the
  fast score gates on); the product and F1 summarise. A single number would hide which of these moved.
- **What each group tells:** target = the effect we want; guard = the price (did recalled papers lose authors);
  control = the comparison group the multiple choice did not predict to gain (a fail is not proof of no
  knowledge: the question can miss, a false list can be hard); a target gain must exceed the control gain, and the
  null distributions come from the random and shuffled directions, not from the control group. Steering runs on
  the test part of every group, so a pooled "push every paper, no oracle" result (net gain and the share of papers
  hurt) is also reported. Build papers are never tested. The target-minus-control difference of every setting, with
  an author-block interval, overall, matched within citation bins and per bin, is in the evaluate run's
  target_minus_control.csv. The excluded papers (a = 2) have no part in the split, so no steer run pushes them
  and the pooled result lacks them (user, 2026-10-15: kept so, plan 1.5); the evaluate run.json `pooled` says so.

## 9. Why the similar-title control is dropped (revision 2; decided by the user on 2026-10-14)

Revision 1 asked each multiple choice a second time under the most similar other title (a real title from the
dataset chosen by word overlap, not generated) and labelled "team only" the papers whose true team was still picked.
The user doubted the idea; checking it shows three faults, so it is dropped:
1. **Chance alone fills the label.** With 4 orders, a model that only guesses picks the true team in 2 or more orders
   26% of the time, so about a quarter of true passes would be relabelled "team only" by noise.
2. **The similar title is weak.** Median word-overlap similarity 0.23; for the Egyptian-cotton paper it is "The
   importance of scouting in cotton IPM" (no "Egypt"), so the control cannot catch the case it was made for.
3. **The question is unnatural:** none of the four options wrote the swapped title; what the model does with such a
   question is not a clean "topic only" baseline.

What replaces it: the 0-2 floor check, the control group, and the steering controls. What is lost: a per-paper separation of "memory of this paper" from "knows the team"; the steering
question does not need it, because a push that amplifies topic guessing produces plausible wrong names (H up,
Info flat), which the guards catch, while Info rises only when true authors are written.

## 9b. Decision tree (what each outcome changes; research.md)

| After | Outcome | Next step |
|---|---|---|
| labels | the floor bin's pass rate is far above 10% | first the known-positive and letter-mass checks: if either fails, fix the question or the letter reading, relabel on CPU, no vectors until it passes; if both pass, the split is made with `--group-column group_tight` (so the vectors are built from the tightened labels) and both labels are reported (section 1.4) |
| labels | the known-positive or the letter-mass check fails (floor rate normal) | fix the question or the letter reading; relabel on CPU; no vectors until it passes |
| labels | targets for the test under about 350 | the split prints and records the count (`test_targets`, never refused; user 2026-10-14); compute the smallest detectable effect with the real counts; widen to "recognised by either draw" or accept lower power, decided with the user before the split is frozen |
| vectors | no method is stable (split-half not above the shuffled null) or specific (separation on targets not above controls) | stop the screen; report; choose the next method (ITI or BiPO) with the user |
| proxy check | S2 does not track the Info gain | the screen selects on first-name generation; the fast score is reported only |
| screen | no real setting beats the selection-matched null | report the null with its interval; stop CAA; the measurement and the checks are the result |
| tune | margins rise but names do not | one more round (other position mode or a neighbouring layer band), then stop |
| tune | names rise and a guard fails | one smaller strength; if it still fails, report the trade-off, no test claim |
| test | passes the pre-registered rule | report at the level the evidence supports (ladder below); replication (section 10) |

## 9c. What can be claimed at each level of evidence

1. The screen alone: "a direction raises the teacher-forced completion of true lists".
2. Tune answers beat the controls: "an exploratory gain in free generation, the best of about 3,000 settings".
3. The test beats no push and the matched null with block-bootstrap intervals: "steering improves author recall
   on held-out papers".
4. Plus H, the number of names and the guard bound within tolerance: "without buying it with fabrication or damage".
5. Plus a flat control group, gains not concentrated in common names or one block, the strict author match agreeing:
   "specific to papers the model recognises".
6. "Recovers stored knowledge": needs title cues, prompting, paraphrase and a second model; not claimable this round.

## 10. Future work (not now)

| Item | Why later | What it needs |
|---|---|---|
| Prompting baselines: reference-entry prompt ("Title: ... Year: ... Authors:"); few-shot with 3 solved examples; steering on top of the better prompt | user, 2026-10-13; AxBench found prompting beats steering, so reviewers will ask | one generation job |
| Steering effects split by `knows_full_list` (targets that also pass the coauthor kind vs those that only pass the team kind): tests the rival explanation that steering only adds familiar names of the team | user, 2026-10-14: the answers are stored by step 1, the analysis code is written only when the comparison is needed | the evaluate stage reads the label column and adds two groups |
| Real thinking mode as a baseline | needs sampling (the model card advises against greedy with thinking on) | sampled answers |
| A gate that pushes only when a signal says it helps | only if per-paper effects split into helped and hurt | per-paper effects from step 7 |
| ITI ("our ITI" on C3 data), BiPO | parked topics | their own pipelines |
| Replication after a positive test: vectors rebuilt from other build subsets and seeds; a paraphrased open question; a second model | steering effects vary with inputs and prompts (Tan et al. 2024); these are the generalisation evidence of level 6 | one vectors job and one generation job each |

## 11. Risks that remain

| Risk | What would show it | Guard |
|---|---|---|
| passes in low bins are mostly cue-driven; vectors learn "pick the topic-fitting team" | 0-2 pass rate far above 5%; gains on control papers | floor check; control group; bin curves; results read by a and p_true |
| C2's initial-format states do not transfer to full-name generation | C2 wins the fast score but not the answers | S3 and full answers before any claim |
| the fast score and the answers disagree | settings that win the margin lose Info | S3 in screen B; 3 settings generate; the rule uses Info |
| a push raises Info by making the model list more names | H and the number of names rise | guards |
| chance matches of common names | gains concentrated in East Asian names | chance-corrected M |
| batched and unbatched results differ | the speed test's equality check fails | fixed before any batched result |
| too few test targets | counts per bin after step 2 | rule relaxed before the split, never after |

## 12. Waiting for the user

Decided on 2026-10-14: the title controls are dropped; the block key is surname + first initial + field; no primary
metric before the data are seen; the few-shot examples stay as the old team wrote them; smoke tests run on the
cluster; the country flag is not used; the co-author fetch code is written now; the coauthor kind is built and
asked in step 1 together with the team kind (user, 2026-10-14, after the fetch finished).
Decided on 2026-10-14 (second round): build from all pass targets; the screen design of section 7 with the proxy
check and 16 cells; the code design and its changes (item 3 not now); false lists of the build texts from build
papers only; the second draw for 500 papers; PCA centred.
Decided on 2026-10-14 (third round, after the whole-codebase audit, docs/discussions/caa/code_audit_2026-10-14.md):
label-shuffled controls without the real direction (1.6); the proxy check on the z ranking (7); sign flips per
author block (8); the build pool's bin distances reported (6.1); batched results accepted only within the
tolerances of base.yaml `batching` (the speed test, docs/runs/caa_v3.md).
Decided on 2026-10-15 (user): screen B's bar, like every cell statistic, counts only the controls a setting counts
against (every random direction and the shuffled vectors of its own method, section 1.6); the excluded papers (a = 2)
get no test part, and the pooled result says which papers it covers (section 8).
Also decided on 2026-10-15 (user): the last scored name of a list keeps what follows it (the ";" before "et al." or
the end-of-turn token), although position 8 of 29 papers then compares different tokens (audit LAB-M10): changing it
would change every margin for a small effect on margin_all, the mean over 8 positions.
Still open: the tolerance values for the guards (prereg.md, after tuning); the proxy-check thresholds (0.5, top 4
/ top 2) if the user wants other numbers.

## Changes since revision 1 (2026-10-13)

| Revision 1 | Revision 2 | Why |
|---|---|---|
| similar-title control; "team only" group | dropped; country flag + floor check | 26% chance mislabelling; weak similarity (section 9) |
| first-author margin selects | margin over all positions selects; position 1, first-name generation and the own-answer flip reported | the user's case of later authors right |
| aggregation chosen on CPU | all four on GPU; CPU checks reported | user |
| blocks by full name | surname + first initial + field | keeps "same person" generous and splittable (section 3) |
| Truth x Info decides | Info decides with guards; product and F1 reported | one number hides what moved |
| prompting baselines in tune and test | future work | user |
| no references list | docs/references/README.md | user |
| code layout in one section | plan_v3_code.md | user: the pipeline must be designed before any code |

## Changes in revision 4 (2026-10-14, after the external review)

| Before | After | Why |
|---|---|---|
| chance of a = 4 "0.4%" | two columns (guessing 0.4%, a fixed team preference 25%); false-pass rate estimated from data | the four orders show the same teams (review, verified) |
| "5% false passes barely move the mean" | base-rate caveat; cosine check across bins | the share among passes depends on the base rate |
| false lists from all papers | from build papers only; leakage through false lists reported | 181 of 472 v1 build papers had a test paper's team as a false list |
| uncentred PCA with sign flips | centred PCA | sign flips did nothing; uncentred PC1 is the mean |
| screen straight away | proxy check first (1 GPU hour) | S2 is an unvalidated proxy |
| "beats all 10 controls" as the filter | z within the cell; 16 cells kept | 1/11 minimum p; ~47 chance winners |
| "-v lowers Info" | read on R1, guard and the margins | R0 Info is 0 |
| "cannot be raised by padding" | wrong names lower the summaries; a true author raises them; H guarded | the review's example |
| no decision tree, no ladder | sections 9b, 9c | research.md; the review |
