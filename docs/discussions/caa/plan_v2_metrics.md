# CAA plan v2: metrics per stage, endpoints, statistics

**Withdrawn (2026-10-13):** replaced by [plan_v3.md](plan_v3.md) (proposed). Kept until plan v3 is approved, then archived.

**Status: Proposed (assistant, 2026-10-13), not decided.** Overview, terms and decisions: [plan_v2.md](plan_v2.md).
Numbers marked "auditor" were computed by the expert auditors on 2026-10-13 and not re-run by the assistant.

## 1. What a metric must do in this project

- Rise when the model names more true authors, not when it just names more people.
- Mean the same thing in every bin, although baselines differ a lot (a true author is named in 1.9% of 0-2 answers
  and 52.5% of 4,097+ answers; verified).
- Be the same quantity from the screen to the final test where possible: the first author.
- Have a chance level: common names match by luck.

## 2. Worked example

True authors A, B, C (A first). Answer "X; A; Y; Z":
- M = 1 (A), H = 3 (X, Y, Z), U = 2 (B, C).
- FA@1 = 0 (the first name, X, is not A); first author anywhere = 1.
- R-precision = 1/3: R = 3 true authors, and 1 of the first 3 names (X, A, Y) is true.
- Recall = M/(M+U) = 1/3; precision = M/(M+H) = 1/4; HR2 = (H+U)/(M+H+U) = 5/6.

If the model appends three more names, recall and "anywhere" can only rise, and HR2 falls whenever one of them
happens to match. FA@1 and R-precision cannot be raised by appending names.

## 3. Metrics per stage

| Stage | Metric | Decides | New? |
|---|---|---|---|
| Split v2 | balance per bin and part (fields, authors per paper, year); largest author block; leakage share | the split is usable | new |
| Speed test | tokens per second; batched vs unbatched differences | batch sizes; whether batched results can be trusted | new |
| Measure | answer classes (clean list, preamble, refusal, empty, cut off at 96 tokens); probability mass on A-D; position bias; noise floor (answers that change at another batch size); agreement with the 10/5 run | the data are usable | new: refusals were scored as about 2.7 made-up names each (auditor) |
| Label (Q0) | pass rates per bin under each title; scores against the calibrated null; estimated share of non-recognised papers per bin; known-positive and post-cutoff pass rates; multiple-choice vs likelihood agreement; closeness shares (2, 5, 10 nats); group sizes; smallest detectable effect | who is a target; the label gate | new |
| Vectors | split-half cosine against its null; separation rate on targets vs unknown papers vs similar-title texts; C1-C2 cosine; oracle check; natural lengths; positive controls | which contrast and aggregation go to the screen; the vectors gate | specificity, oracle and positive controls are new |
| Screen | change in the first-author margin (z against the nulls; best v vs best null); list margin; title-hidden margin; difference against unknown papers; KL adjustment; failure signatures | the settings | new objective, replacing HR2 and summed log p |
| Confirm, test | endpoints (section 4); guards (section 5); share of papers helped and hurt; translation: does a paper's margin gain predict its FA@1 gain? | Update 1; the final claim | mostly new |

## 4. Endpoints (test stage; computed the same way on fold 4 for Update 1)

On target papers FA@1 is 0 at baseline by definition (a paper whose first author is already named first is
"recalled", not a target). So a gain over the baseline proves little: papers chosen for being wrong can gain from
any disturbance. The comparison that counts is v against the null directions on the same papers.

1. **H1, primary:** FA@1 on targets, net of chance, v vs the 20 null directions at the same layer and strength.
   Per paper: v's result minus the nulls' mean; sign-flip permutation test; v's rank among the nulls reported.
2. **H2, only if H1 passes:** R-precision (the whole list) net of chance, the same comparison.
3. **Mechanism, always reported, not part of the sequence:** the KL-adjusted change in the first-author margin, v vs
   nulls. If it passes and H1 fails, the push moves probabilities but not names.
4. **Q1's second half:** -v lowers the first-author margin of targets and FA@1 of recalled papers (where there is
   something to lose).

Secondary, reported: the same metrics against the baseline; first author anywhere; precision at 1; recall;
precision; HR2 split into the changes of M, H and U; M with the answer cut to the baseline's length.

Why FA@1 first: it cannot be raised by listing more names; the first author is the name the model most often gets
right; the screen selects on the first-author margin, so one quantity runs from label to test; and it matches
Minyan's first-author target (proposal 3.6), so the team's methods can be compared. "First author correct" must name
the position: among the old strict targets it was 1.44% at position 1 (verified) and about 2.8% anywhere (auditor).
HR2 stays for comparison with the old team only: it equals 1 whenever M = 0 and can fall by listing more names.

## 5. Guards (must not get worse; judged with one-sided 95% intervals; decision 6)

| Guard | Measured on | Margin |
|---|---|---|
| made-up names (H) | target and unknown papers | at most +0.25 per answer |
| retention: share of matched authors still matched | every non-build paper with M >= 1 at baseline | at most 5 points lower |
| number of names | all | at most 1.15 times the baseline |
| refusals | all | at most +2 points |
| valid format | all | at least 95% |
| KL on ~200 prompts unrelated to authors | -- | at most 0.1 (the final setting only) |
| repetition, cut-offs at 96 tokens, name diversity, share of common surnames | all | reported |

## 6. Chance correction

- **Problem:** common names match by luck. For answers made of East Asian names, a lucky M >= 1 happens about 6.2% of
  the time against teams with similar names, against 1.3% under a random other paper's list (auditor).
- **Method:** score every answer also against 10 null teams from the same field and bin with a similar mix of names
  (a surname-list proxy), without the no-shared-author rule. Net = observed - mean over the null teams. A
  topic-matched null is a secondary check. Sensitivity: count only names found in fewer than 5 papers.
- One chance function for every condition and for the teammates' methods.

## 7. Statistics and power

- **Paired by paper:** each paper is compared with itself under v, under the nulls and unsteered. Sign-flip
  permutation tests; intervals from a bootstrap over author blocks (papers sharing authors resampled together).
- **Selection:** v's best setting is compared with the best null setting over the same grid; anything picked on fold
  3 is exploratory until fold 4, and the claim is made on test.
- **Q4:** one model of the per-paper gain on a smooth curve of log(1 + citations) and the recognition score, with
  partial pooling across bins; no separate test per bin.
- **Power:** v beating a null direction by 3 points of FA@1 needs about 346, 434 or 608 test targets if a null
  direction alone puts the true first author first for 0.5%, 1% or 2% of targets (McNemar, two-sided alpha 0.05,
  power 0.8; recomputed by the assistant; the nulls' rate is unknown until the confirm stage, so this is inferred).
  The label gate asks for about 350 test targets; mde_table.csv gives the real number after the labels.

## 8. What changed from the earlier metric plan

| Earlier | Now | Why |
|---|---|---|
| HR2 chooses layers and strengths | reported only | blind when M = 0; rewards more names |
| gap to the model's own answer | descriptive | format and greedy-choice confound |
| rank of the true first token | descriptive | 84% of true first tokens are a lone capital letter; J, M and R alone put 21.7% of papers in a top 5 (auditor) |
| "first author correct" | FA@1 primary, anywhere secondary | the two differ by about 2x |
| gain over the baseline | gain over the null directions | target papers are chosen for being wrong |
| chance from another paper's list | null teams with a similar name mix | misses luck with common names |
| no parsing of side effects | answer classes; a refusal = 0 names | refusals counted as made-up names |
| -- | known-group validity, closeness, smallest detectable effect, helped/hurt shares | needed before any steering claim |
