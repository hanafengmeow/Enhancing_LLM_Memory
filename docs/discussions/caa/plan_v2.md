# CAA experiment, plan v2: overview

**Withdrawn (2026-10-13):** the user judged that this plan drifted toward measuring recognition instead of testing
steering; it is replaced by [plan_v3.md](plan_v3.md) (proposed). Its nine decisions in section 9 are withdrawn, and
the teammate coordination is dropped (steering only). Kept until plan v3 is approved, then archived. This version revises the draft that eight expert auditors
reviewed on 2026-10-13, and was then checked for consistency by a review agent (record:
[audit_2026-10-13.md](audit_2026-10-13.md)).

| File | Content |
|---|---|
| plan_v2.md (this file) | why, questions, definitions, stages, gates, timeline, decisions |
| [plan_v2_measurement.md](plan_v2_measurement.md) | split v2, speed test, measure stage, label stage |
| [plan_v2_steering.md](plan_v2_steering.md) | contrasts, aggregation, strength, positions, controls; vectors, screen, confirm, test |
| [plan_v2_metrics.md](plan_v2_metrics.md) | metrics per stage, endpoints, chance correction, statistics, power |
| [plan_v2_files_and_reuse.md](plan_v2_files_and_reuse.md) | outputs, code, reuse and re-runs, parallel work, risks, departures from the proposal |

Setting: Qwen3-32B, original bf16 weights on the Explorer cluster (one H200), thinking off, greedy decoding, at
most 96 new tokens, the old team's open prompt. Data: the 9,108 papers of Zhong et al. (8 fields, 13 citation
bins: 796, 799, then 800 per bin up to 513-1,024, then 665, 326, 122; the old team's stratified sample).

**Terms.** True authors A, B, C; answer "X; A; Y": M = true authors named (1), H = names that are not true
authors (2), U = true authors missed (2). HR2 = (H+U)/(M+H+U), the old team's error score (0.8 here). FA@1 = the
first name is the true first author (0 here). Strict rule = the 10/5 recognition rule: right in both orders with
the title, not right in both with the title hidden. A nat is a unit of log-probability: 2 nats apart = about 7
times less likely. Teacher forcing = feeding a given answer after the question and reading the probability the
model gives each of its tokens.

## 1. Why a new plan

The user decided on 2026-10-13 to redesign the first CAA experiment from scratch; the 10/8 cluster runs were only a
test and are not used. Four findings in data we already have force the design below. All numbers come from the
10/5 OpenRouter run of Qwen3-32B and were recomputed on 2026-10-13 (verified).

1. **The old recognition test errs at both ends.** Bottom: with random same-field false lists, the model picks
   the true list in both orders for 48.5% of 0-2-citation papers, yet names their first author for about 5 of 796.
   Showing the title adds 27 points (48.5% vs 21.4% hidden). The title can help without memory of the paper: it
   tells the model the topic, and the true team fits the topic. Example: "Non-differential interaction between
   isolates of Rhizoctonia solani and Egyptian cotton cultivars" (2014, 0-2 citations; true authors A. Aly; A.
   El-Samawaty; M. Yassin). The model answered "Ahmed M. El-Sayed; Mohamed A. El-Sayed; ...": wrong people, but it
   knows to look for Egyptian names, and among random biology teams only the true one has them. Hiding the title
   cannot catch this: it removes the cue on both sides. Top: the strict rule calls 146 of the 205 papers the model
   already mostly recalls by the old definition (HR2 <= 0.5) "not recognised", because famous teams are picked
   even with the title hidden (285 of 448 by this plan's definition of recalled, section 3).
2. **The old team's harder version has its own shortcut.** In "one author swapped" items each false list is the
   true list with a different name replaced, so the true list is the only option sharing names with all others: the
   unique centre option in 88.0% of multi-author items (6,640 of 7,545). It can be picked without memory, which is
   why it was not harder (old team: 0.789 to 0.782 at 0-2; our run: 60% both right at 0-2, above random lists' 48%).
   Our 286 co-author-swap items have the same flaw in 63%.
3. **Stored and generated names differ in format.** 72.7% of true first authors are stored as initials ("P.
   Shaver"); the prompt asks for full names. Comparing the log-probability of the true list with the model's own
   answer mostly measures format.
4. **HR2 cannot see small gains.** 92.5% of the 3,341 strict target papers name no true author (M = 0): HR2 = 1.

The 10/8 comparisons were also unfair (one random vector; unequal lengths; the "generated only" mode cannot change
the first answer token; labels from OpenRouter, steering on local weights). Plan v2 fixes each by construction
(plan_v2_steering.md, sections 3-4).

## 2. Questions (the proposal's Q1-Q4, page 3, plus Q0)

| Q | Question | Answered by | Supported if | Refuted if | Decision it changes |
|---|---|---|---|---|---|
| Q0 (new; part of the proposal's RQ1) | Can we tell, per paper, "the model holds this paper's authors" from "it guesses from cues"? | measure, label | at least 90% of recalled papers pass; the estimated share of false passes is known per bin; the two tests agree within bins above chance | many recalled papers fail; or the post-cutoff titles pass as often as the real ones | who is a target; whether the measurement becomes the headline |
| Q1 | Does adding a same-paper direction raise recall on unseen papers more than random vectors of the same norm, and does subtracting it lower recall? | screen, confirm, test | +v beats the 20 null directions on FA@1 of target papers (paired, net of chance); -v lowers the first-author margin of targets and FA@1 of recalled papers | +v inside the null range | continue CAA or stop |
| Q2 | Does one vector per layer, shared by all papers, help across fields and bins? | vectors-stage checks, test | stable on split halves; separates true from false lists on unseen papers; gains not confined to one field or bin | unstable, or works only on build papers | shared vector vs per-group or per-paper methods |
| Q3 | Does a direction read while the model judges a shown list help when it writes? | C1 (judging) vs C2 (writing) | C1 and C2 point the same way and both raise the margin | only C2 helps, or they are unrelated | which contrast ITI and BiPO start from |
| Q4 | Where along the citation range do the gains appear? | one model of per-paper gain against log citations and the recognition score | (descriptive) | (descriptive) | where the method is useful |

No band ("popular", "medium") is defined in advance (user, 2026-10-13). Results are reported per dataset bin and as
a curve over citations; the proposal's hypothesis (largest gains at medium prevalence) is read off that curve.

## 3. Definitions

| Term | Meaning | Measured by |
|---|---|---|
| Recalled | the greedy answer names the true first author first, or at least half of the true authors (448 papers on 10/5) | open answer |
| Recognised | the real title makes the model prefer the true team more than similar wrong titles do, beyond what topic fit alone gives | multiple choice (names shown) and likelihood (names written); plan_v2_measurement.md 4 |
| Forward evidence | the likelihood test passes: the real title raises the probability that the model writes the true first author | likelihood |
| Ceiling | the model picks the true team under any title (famous teams); multiple choice cannot decide | multiple choice under similar titles |
| Target | not recalled, with forward evidence | label stage |

Why the target needs forward evidence (inferred, from the knowledge auditor and Berglund et al. 2023): steering adds a
push while the model writes. It can strengthen a title-to-name link that exists but loses to other names; it cannot
create one. Multiple choice can be solved in the other direction (reading "P. Shaver" reminds the model of the
paper), which says nothing about writing. Papers recognised only by multiple choice are a separate group,
predicted not to respond (a falsification test fixed in advance).

Worked example (illustrative numbers): "Is love a 'basic' emotion?" (psychology, 1996, 154 citations; true authors
P. Shaver; H. Morgan; Shelley Wu). The model answered "Paula Niedenthal; Robert Rosenthal; Robert S. Robinson"
(M = 0). If the real title raises "P. Shaver" as first author by 2.2 nats more than two similar psychology titles
do, and unknown papers of the same team rarely reach 2.2, the paper is a target. If only multiple choice passes,
it goes to the "multiple choice only" group.

## 4. Stages

Plan stages have names, not numbers, so they do not clash with the code's pipeline steps.

| Stage | What | GPU | Writes | Code (pipeline step) |
|---|---|---|---|---|
| Split v2 | dev 60% / test 40% per bin, 4 folds in dev, author blocks by full name; before any label | none | data/splits/v2/ | split |
| Speed test | speeds at batch 1/8/32; batched = unbatched? | 0.5 h | speed table in docs/cluster_explorer.md | scripts/cluster/bench_model.py |
| Measure | open answers (2 prompts), multiple choice under 5 titles, likelihood of 20 candidate lists; all 9,108 papers | 4-6 h, 3 parallel jobs | data/runs/filter/, data/runs/gap/ | Step 1 filter + Step 1.5 gap |
| Label | scores, nulls, q-values, groups (CPU) | none | data/runs/label/ | new step: label |
| Vectors | per-paper differences (C1, C2; C3 diagnostic), vectors, checks, positive controls, small oracle check; folds 1-3 only | 1-2 h | data/runs/vectors/caa/ | Step 2 vectors |
| Screen | score only, Phases A and B, fold 3, with nulls | 3-5 h | data/runs/steer/ | Step 3 steer |
| Pre-register | one primary setting, endpoints, margins | none | docs/discussions/caa/prereg.md | -- |
| Confirm | answers on fold 4 with controls and prompting baselines; Update 1 | 3-5 h | data/runs/steer/ | Step 3 steer |
| Test | the primary setting once, on test | 5-8 h | data/runs/steer/, data/runs/evaluate/ | Step 3 steer, Step 4 evaluate |
| Selective steering (optional) | steer only when a signal says it helps; after Update 1 | 2-4 h | data/runs/steer/ | Step 3 steer |

Order: split v2 and the measure code in parallel; speed test before measure; then label, vectors, screen,
pre-register, confirm in sequence. Hours are estimates from the 10/8 speeds until the speed test replaces them.

## 5. Gates: what happens after each result

| Gate | Go | Fix and repeat | Stop or change course |
|---|---|---|---|
| speed gate | batched = unbatched; measure fits in 3 jobs | batched differs: fix before any batched result | -- |
| label gate | at least 90% of recalled papers pass; at least ~350 test targets (plan_v2_metrics.md 7) | recalled papers fail: revise the scores on CPU, relabel | too few targets: widen to "recognised by either test" with the forward score as a covariate, or make the measurement the Update 1 headline (decision 9) |
| vectors gate | a contrast is stable and specific; the pipeline control works; the oracle moves the margin | pipeline control fails: fix the hooks | no stable and specific contrast, or even the oracle cannot move the margin: stop CAA screening, report, choose the next method (ITI or BiPO) with the user |
| screen gate | +v's best setting beats the best null setting, no failure signature | -- | inside the null range: report the null with its interval; a failure signature: report it, stop CAA |
| confirm gate | FA@1 above the nulls net of chance, guards pass: freeze the pre-registration, run the test | margin rises but names do not: one more round (other position or layer band), then stop | guards fail: one smaller strength, then stop |

## 6. Timeline (to agree)

| Date | Work |
|---|---|
| Tue 10/13 | this plan; the user's decisions |
| Wed 10/14 | D3 (Introduction + Related Work, due 23:59); background: split v2, measure items, OpenAlex fetch (decision 4) |
| Thu 10/15 | speed test (30 min, approval); measure smoke test on qwen3-0.6b; measure design sent to Minyan |
| Fri 10/16 | measure stage submitted (approval) |
| Sat 10/17 | results copied back; labels; label gate |
| Sun 10/18 | vectors stage, checks, positive controls, oracle check; vectors gate |
| Mon-Tue 10/19-20 | screen, Phases A and B |
| Wed-Thu 10/21-22 | pre-registration; confirm stage on fold 4; frozen Thursday |
| Fri 10/23 | buffer |
| Sat-Sun 10/24-25 | Update 1 slides |
| before Tue 11/03 | test stage if the confirm gate says go (scratch is wiped on 11/03) |

Fallbacks. If the measure stage is not back by Sun 10/18: Update 1 = why the old test fails (the 10/5 analysis in
section 1, already done), the local recall baseline if job A is back, and the pipeline positive controls (they
need only the model); steering moves to Update 2. If the label or vectors gate says stop: Update 1 = the
measurement figure (Q0), the vectors-stage checks and the positive controls.

## 7. GPU budget to Update 1 (estimates)

Speed test 0.5 h; measure 4-6 h (about 20 h without batching); noise re-run 0.3 h; vectors 1-2 h; screen 3-5 h;
confirm 3-5 h: about 12-19 GPU hours. Every job is shown to the user and waits for a yes (experiments.md); a run
sheet lists all planned jobs so each approval is quick.

## 8. Left out of plan v2 on purpose

| Left out | Why | When it could come back |
|---|---|---|
| The old-style cross-paper vector (C0) | user, 2026-10-13 | never |
| Own-answer contrasts | format and length mismatch; partly right in high bins (52.5% of 4,097+ answers name a true author) | BiPO (user, 10/07: its unwanted answer is the own wrong answer), in the shared format |
| One-swap and random-list contrasts | centre-option shortcut; style cues | no |
| C3 steering | needs a true name in the answer: only 7.5% of strict targets have one, mostly in high bins | after Update 1, if it passes the vectors-stage checks |
| Median, exp-weighting, PCA, trimmed, per-tercile vectors | each adds settings and chances of a lucky winner (plan_v2_steering.md 2) | trimmed and weighted as checks after Update 1 |
| Co-author swap | needs OpenAlex co-author lists; must replace the same position in all three false lists | after Update 1 |
| Selective steering, real (sampled) thinking, context-contrastive decoding | not needed for the first answer; sampling is Minyan's direction | after Update 1 |
| ITI, BiPO | parked (docs/discussions/iti/, bipo/); ITI is not deprioritised (user, 10/13) | per the proposal timeline, with the user |

## 9. Decisions for the user

| # | Decision | Recommendation | Why | If not |
|---|---|---|---|---|
| 1 | Does "recognised" mean memory of this paper, or knowing which team works on the topic? | this paper; topic knowledge reported as its own group | only a paper-specific label has a known error rate per bin, which Q4 needs | similar titles become a second positive condition; labels get larger and dirtier at low bins |
| 2 | Split v2: dev 60 / test 40 of all papers in all 13 bins (makes the tentative 10/13 bin decision final), 4 folds in dev, made before labels, author blocks by full name, v1 build and tune papers kept in dev; replaces the 10/07 split rule (50/10/40 of the target) | yes | labels can change without touching a frozen split; an untouched fold confirms the choice | 50/10/40 after labels: any later label fix breaks the split |
| 3 | The measure stage as designed, after a 30-minute speed test (each job still shown first) | yes | it is the one expensive step to redo, so it collects everything once | each missing piece costs a later re-run |
| 4 | OpenAlex (free, no key) for ~400-800 papers that the same teams published after the model's release, asked like the real papers | yes, now | the only way to measure the topic fit that similar titles cannot remove; it calibrates the labels' null (plan_v2_measurement.md 4.2) | the labels' error rate is underestimated, and every label count must say so |
| 5 | Update 1 scope: the measurement figure; C1 and C2 only; at most 3 settings on fold 4 against -v, 20 nulls and 3 prompting baselines; labelled exploratory | yes | fits the 12 days with a buffer | -- |
| 6 | Primary endpoint FA@1 of targets against the null directions, net of chance; full-list R-precision second; guard margins: made-up names +0.25 per answer, retention -5 points, number of names x1.15, refusals +2 points, valid format 95%, neutral KL 0.1 | yes | FA@1 cannot be raised by listing more names; it matches Minyan's first-author target | HR2 or recall first: both reward listing more names |
| 7 | Thinking baseline | an empty-thinking prefill only; real thinking is in the generate-then-select comparison (proposal 3.6) | real thinking needs sampling (model card), Minyan's direction | ask Minyan to share that baseline |
| 8 | Propose to Minyan that the measure stage is the shared recognition measurement (one label file, one split, one metric module) and that no method picks a winner on test | yes, before the measure stage is submitted | the proposal gives recognition measurement to Minyan, and its ladder levels L1-L2 and the title-replaced control are what the measure stage runs | two recognition definitions in one report |
| 9 | If fewer than ~350 test papers are targets, the measurement is the headline of Updates 1-2 | yes | a cue-controlled answer to Q0 corrects the old "93.9% recognised" and stands on its own | steering on a weak target, likely null |
