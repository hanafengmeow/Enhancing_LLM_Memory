# CAA experiment, version 2: full plan (draft for audit)

Status: draft, 2026-10-13. Nothing here has run. Written for the project lead (non-expert) and for auditors.
Model: Qwen3-32B (64 layers, hidden size 5,120), original bf16 weights on the Explorer cluster (one H200),
thinking off, greedy decoding, at most 96 new tokens, the old team's open-question prompt.
Data: the 9,108 papers of Zhong et al. ("Dreaming Up Authors"), 8 fields, 13 citation bins (their stratified
sample: about 800 papers per bin, fewer in the top bins: 665, 326, 122).

## 0. Why a version 2

The user decided (2026-10-13) to redo the first CAA experiment from scratch. Three findings from the existing
data (OpenRouter Qwen3-32B run of 2026-10-05) force a redesign; numbers below come from that run.

1. **The recognition test cannot separate "knows" from "guesses".** The 4-option test uses false lists made of
   random same-field names. With the title hidden, the model still picks the true list in both orders for 36%
   of papers (chance 6%). The strict rule (right with the title in both orders, not right in both orders with
   the title hidden) passes 256 of 796 papers in the 0–2 citation bin (32%), papers the model is very unlikely
   to know; if the two answers were independent, title cues alone would predict about 38% (0.48 x 0.79). At the
   top (4,097+ citations) the same rule removes 62 of the 88 papers that pass the plain rule, because the model
   recognises famous teams without the title. One threshold cannot fix both ends; the test itself is the problem.
2. **HR2 cannot detect small gains.** 92% of strict target papers name no true author (M = 0), so their HR2 is 1.
3. **The 10/8 comparisons were unfair**: one random vector, matched only to one_swap_mean's norm; median and
   weighted mean not rescaled; log p summed instead of averaged per token; the "generated only" position mode
   cannot change the first answer token (explained in 5.3); labels from OpenRouter, steering on local weights.

What the old team did (for comparison): GPT-4o, one ask per paper, false lists of random same-field names, no
title-hidden control; 78.9% chance-corrected accuracy even at 0–2 citations; "93.9% of recall failures are
recognised". Their repo notes (PAPER_EXPERIMENTS.md, not the final paper) mention two harder versions: one author
swapped (accuracy barely moves: 0.789 -> 0.782 at 0–2) and a real collaborator swapped in (drops, stays above
chance); no numbers or data were shipped.

## 1. Research questions (the proposal's Q1–Q4, plus Q0)

| Q | Question | Answered by | Supported if | Refuted if |
|---|---|---|---|---|
| Q0 (new) | Can we measure "recognised but not recalled" validly, per paper? | Stage 0–1 | The new tests are near chance when the title is hidden or swapped; the two tests (MC, likelihood) agree well above chance | Hidden/swapped-title accuracy stays far above chance; the tests disagree |
| Q1 | Does adding a same-paper direction raise recall on held-out papers more than random vectors of the same norm, and does subtracting it lower recall? | Stages 3, 5 | +v beats 95% of random directions and the label-shuffled vector; -v lowers recall | +v no better than random |
| Q2 | Does one vector per layer, shared by all papers, help across fields and citation bins? | Stage 2 (split-half stability, cross-bin similarity), Stage 5 per field and bin | Stable direction; gains not confined to one bin | Direction unstable; gains only in the build distribution |
| Q3 | Does a direction read while the model judges a shown list also help when it writes the answer? | C1 (judging) vs C2 (writing) vectors | C1 and C2 point the same way and both help | Only C2 helps, or they are unrelated |
| Q4 | Where along the citation range do the gains appear? | Every result per bin and per memory level | (descriptive) | (descriptive) |

"Popular" or "medium" papers are never defined in advance: results are reported per dataset bin (fixed by the
old team) and per continuous recognition score, and any grouping is derived on the tuning set and checked on the
test set.

## 2. Overview of stages

| Stage | What | GPU | Uses | Produces | Decision at the end |
|---|---|---|---|---|---|
| 0 Measure | Open answers + new recognition tests + list probabilities, all 9,108 papers, on the cluster | ~10 h | data/prepared | per-paper measurements | Are the new tests valid (Q0)? |
| L Label | Combine Stage 0 into recognition scores, memory levels, groups (CPU) | 0 | Stage 0 | paper_labels.csv | How many target papers per bin? |
| S Split v2 | Build/tune/test per bin, author-disjoint, all 13 bins (CPU) | 0 | L | data/splits/v2 | -- |
| 1 Vectors + checks | Per-paper differences for every contrast, aggregations, diagnostics without steering | <1 h | S, Stage 0 | vectors, diagnostics | Which contrasts and layers carry a stable shared direction? |
| 2 Screen | Score-only screen (no generation): change of list probabilities under steering, with null controls | ~3–6 h (batched, parallel jobs) | 1 | per-paper score changes | Which settings beat the nulls? |
| 3 Generate (tune) | Full answers at the top settings with controls | ~4–5 h | 2 | answers + metrics | Do probability gains become names? |
| 4 Gate (only if needed) | Steer only when an internal signal says it helps | ~2–4 h | 2, 3 | trade-off curves | Threshold, if any |
| 5 Test (once) | Chosen settings + all controls + prompting baselines on the test split | ~4–8 h | 3, 4 | final numbers | Report |

GPU times are estimates from the 10/8 measurements (load 2.5–11 min; 0.16 s per MC question; ~3 s per paper for
the trial filter; ~26 teacher-forced scores per second unbatched; ~1.9 s per generated answer). Not measured.

## 3. Stage 0: measure (cluster, all 9,108 papers, no steering)

Why first: every later stage needs labels, own answers and probabilities from the same model setup that will be
steered (10.6% of OpenRouter answers matched a local run word for word; 9 of 100 papers changed group in the
cluster trial). Only a 100-paper trial ran on the cluster so far (2026-10-08); the full run was approved, then
put on hold.

### 3.1 What is asked, and why each piece is needed

| Piece | How | Why (question it answers) | Kept from before? |
|---|---|---|---|
| Open answer | Old team's prompt, greedy, <=96 tokens | Recall (M, H, U, first author, exact list); the model's own answer for C2/C3 and for the gap | Same as before, now on local weights |
| Decision-point record | In the same forward pass: rank of the true first author's first token at the last prompt position; entropy there | Cheap "how close" signal; gate signal candidate | New |
| MC, random false lists (RF) | 4 options, 4 cyclic orders, title shown; letter probabilities (one forward pass, no generation) | Comparability with the old team and with our 10/5 run; measures how much MC is solvable from list cues | Kept (2 -> 4 orders) |
| MC RF, title hidden | Same options and orders, only field and year shown | Cue baseline for RF | Kept (2 -> 4 orders) |
| MC, real-team false lists (RT) | 4 options: true list + author lists of 3 other real papers, same field, same bin (neighbour bin for 4,097+), same number of authors (capped at 8), no shared author (surname + first initial), nearest year, most similar title (TF-IDF) among candidates; 4 orders, title shown | The main recognition test: all options look like real teams, so list style cannot reveal the answer; title similarity reduces topic cues | New (97% of papers have >=3 candidates before the year/title ranking) |
| MC RT, title hidden | Same options, field and year only | Must be near chance (25% per order); checks for remaining cues | New |
| MC RT, title swapped | Same options, but the title of another paper (same field and bin) | Per-paper null: picking "the true list" under a wrong title = list preference, not memory | New |
| List probabilities (teacher forcing) | Per-token mean and total log p under the open prompt of: true list (title / title hidden), the 3 RT lists (title / hidden), own answer (title) | Likelihood recognition (no options shown, no guessing), closeness (gap), and the baseline for Stage 2 | Extends the gap stage |

Not in Stage 0: random one-name swap (old team: no harder; our 10/5 run: 71% vs 69%); co-author swap (needs
external co-author data: OpenAlex is free and keyless; to decide); sampling several answers per paper (the user
assigned sampling to the generate-then-select direction).

Difference between the two "realistic" false lists:
- Real team (RT): a whole different team. Tests "which team wrote this paper" (coarse memory). No external data.
- Real co-author swap (CS): the true list with ONE author replaced by someone who really works with the first
  author. Tests "exactly who is on this paper" (fine memory); cannot be rejected by style or topic. Needs
  co-author lists (Semantic Scholar refused our key; OpenAlex would work). Optional, decided in section 11.

### 3.2 Cost
Open answers ~7.5 h; MC 20 forward passes per paper (182k) and list probabilities 9 per paper (82k), about
1–2 h batched. Two parallel jobs: (a) open answers, (b) MC + probabilities (b needs own answers only for the
own-answer probability, run as a short third job after (a)).

## 4. Label stage (CPU): recognition scores, memory levels, groups

All statistics, no manual labeling. A manual spot check of 50 papers (read the answers, check the name matcher
and labels) is the only manual step.

### 4.1 Recognition scores per paper
- s_RT = number of the 4 orders where the true list gets the highest letter probability, title shown (0–4);
  s_hid (title hidden), s_swap (title swapped). Also mean probabilities p_RT, p_hid, p_swap.
- Likelihood score: title boost b(list) = mean log p per token with the title - without the title. z_LL = b(true)
  - max over the 3 real teams of b(team). rank_LL in 1..4. Under "no memory of this paper" the true list is just
  another real team, so rank_LL is uniform and z_LL follows the same distribution as a team-vs-teams margin;
  that distribution (from the teams themselves) is the null.

Example (Is love a "basic" emotion?, psychology, 1996): if the title raises the per-token log p of
"P. Shaver; H. Morgan; Shelley Wu" by 0.9 and the three other psychology teams by 0.1, 0.0, -0.2, then z_LL =
0.8; if only 5% of team-vs-teams margins exceed 0.5, this paper counts as recognised by likelihood.

### 4.2 Calibration (pre-specified procedure, numbers chosen after Stage 0)
- RT valid if title-hidden and title-swapped accuracy per order are near 25% overall and in every bin
  (target <= 30%; if not, rebuild the false lists with stricter matching once, then stop iterating).
- Recognised by MC: s_RT >= k and s_swap <= j, with (k, j) chosen so that at most 5% of papers would pass under
  the title-swap null. Recognised by likelihood: z_LL above the 95th percentile of the null.
- Strong = both; weak = exactly one; none = neither.

### 4.3 Memory levels (sampling-free version of the four profiles from the generate-then-select plan)
| Level | Definition | Use |
|---|---|---|
| L1 says it | greedy answer mostly right (HR2 <= 0.5) | already_right group: must not break |
| L2 almost | not L1, recognised (strong or weak), and close: true list per-token log p within delta of the own answer, or true first author's first token in the top 5 | expected to gain most |
| L3 recognised, far | recognised, not close | expected to gain less |
| L4 not recognised | none | falsification check: gains here are suspicious |
delta is set from the Stage 0 distribution (e.g., the median gap of recognised papers), before any steering.

### 4.4 Groups
- target = L2 + L3 (recognised, mostly wrong); build only from "strong", tune/test from strong + weak (reported
  separately).
- already_right = L1 and recognised (the proposal's sanity group, now with the valid test).
- unknown = L4 and HR2 > 0.5 (the proposal's negative group).
- Old-rule labels are kept as columns for comparison with the 10/5 run and the old team.

## 5. Split v2 (CPU)
- All 13 bins. Per bin: target 50% build / 10% tune / 40% test, seed 42. already_right and unknown: up to 100
  per bin, split 50/50 into tune and test (so side effects are checked on unseen papers).
- Author-disjoint: papers that share an author (surname + first initial) stay in the same split.
- Frozen once used (data.md). v1 stays as a record.

## 6. Stage 1: contrasts, vectors and checks (cheap)

### 6.1 Contrasts (per build paper, hidden states at all 64 layers)
| Contrast | + side | - side | Read at | Why | Main risks | Mitigation |
|---|---|---|---|---|---|---|
| C1 MC (CAA) | 2-option question, the written letter points to the true list | letter points to the false list; 4 texts (2 orders x 2 letters) so letter and position cancel | the letter | Standard CAA; "endorsing the true list" | Captures judging, maybe not writing (Q3) | Compare with C2 |
| C1 false-list variants | -- | RT team (primary) / own answer (papers with M = 0 only) / RF random names / one random swap | | RT isolates "this team for this title"; own answer is the real confusion; RF and one-swap show what cue-laden negatives give | RF and one-swap carry style cues; one-swap degenerates for single-author papers (108 of 472 in v1) | Only RT and own answer are promoted unless diagnostics favour others |
| C2 writing | open prompt + true list (teacher forcing) | open prompt + RT team list (primary) / own answer (M = 0 papers) | mean over answer tokens; first answer token | Same format as steering, no transfer needed (Q3); usable for every build paper | Style/length confound with own answer (model answers average 4.9 names, true lists 3.6); "surprise" confound (forced text the model did not choose); partly right own answers in high bins | RT negative (same length, real names, also forced) is primary; own answer only for M = 0 |
| C3 retrieve vs make up | the state just before a true name in the model's own answer | the state just before a made-up name in the same answer | the separator before the name (the decision point) | Tests the user's idea: a "retrieve" direction, and a detector for gating | Few papers (mixed answers: 688 of 9,108 in the 10/5 run, mostly higher bins); true names come earlier in lists (position confound); some "made-up" names are real researchers | Exploratory; position-matched comparison; split made-up names into "real researcher, wrong paper" vs "not found" |
Removed: the old-style cross-paper vector (user decision).

### 6.2 Aggregations (from the same saved differences, no GPU)
| Aggregation | Why | Changed from the proposal? |
|---|---|---|
| mean | CAA standard, comparability | no |
| unit-mean (each paper's difference scaled to length 1, then averaged) | one paper, one vote: long lists and unusual names cannot dominate (matters most for C2, C3) | new, default |
| trimmed unit-mean (drop the 10% least aligned papers) | robustness check | replaces coordinate-wise median (not rotation-invariant; no clear meaning for a direction) |
| PCA, RepE style (random sign flips, first component, sign of the mean) | is there one dominant axis? | replaces centred PCA (which finds where papers differ most, not the shared effect) |
| subsets: strong-only vs all; per citation tercile | does a cleaner or bin-specific set give a better direction (Q2, Q4)? | replaces exp(margin/tau) weighting (more interpretable, no weight collapse) |
All vectors are stored at length 1 with their natural norm recorded.

### 6.3 Checks before any steering (all CPU, from saved differences)
| Check | How | Example of reading | Decision |
|---|---|---|---|
| Split-half stability | build the vector from two random halves, cosine; 20 repeats | cosine 0.8 = the halves agree; 0.05 = no shared direction | Promote only if far above the label-shuffled null |
| Held-out sign agreement | for each tune paper, does (h+ - h-) point along v? share of papers, AUROC | 85% of new papers point the same way = the direction generalises as a "reading" | Promote only if well above 50% |
| C1 vs C2 cosine | per layer | high = judging and writing share a direction (Q3) | Report |
| Cross-tercile cosine | low vs mid vs high citation vectors | low = bins need different directions (Q2, Q4) | Consider subset vectors |
| Fame cosine | vector vs the direction that predicts log citations from the last prompt token | high = the vector may encode fame | Add a fame-removed variant |
| Natural norm / typical state norm | per layer | sets the strength grid | -- |
Null for every check: the label-shuffled vector (each paper's difference multiplied by a random +1/-1).

## 7. Steering settings and controls (Stages 2–5)

### 7.1 Strength
alpha is a fraction of the typical hidden-state norm at that layer, applied to a unit vector. The same alpha then
means the same push for every vector, every aggregation, every layer and every random control. Grid: about
0.5x, 1x, 2x, 4x the median natural relative norm from 6.3. (Answers "scaled or not scaled": everything is the
same length by construction, so "unscaled" is not a separate experiment.)

### 7.2 Positions
| Mode | Adds the vector at | Note |
|---|---|---|
| all | every prompt and answer token | also changes how the question is read |
| generated | answer tokens only | cannot change the first answer token: the first token is predicted at the last prompt position, which is not steered. Example: the model starts "Paula ..."; steering can only act from the second token on |
| last prompt + generated | last prompt token and answer tokens | the only mode that can change the first answer token without changing the question |

### 7.3 Controls
- No vector (baseline); -v; label-shuffled vector; 10 random directions per (layer, alpha) in screens, 20 at the
  final settings (empirical p-value = share of random directions that do as well).
- Prompting baselines (Stage 5): thinking on (more tokens allowed); a citation-style prompt (e.g., BibTeX
  author field). Reviewers expect them; thinking recovered 40–65% of encoded-but-not-recalled facts in Calderon
  et al. 2026.

## 8. Metrics, per stage

Example: true authors A, B, C; answer "A; X; Y; Z" -> M = 1, H = 3, U = 2.

| Metric | Formula | Example | Stage | Why we need it | Caveat |
|---|---|---|---|---|---|
| HR2 | (H+U)/(M+H+U) | 0.83 | 3, 5 (secondary) | comparability with the old team and the proposal | 1 whenever M = 0; can drop by listing more names |
| Recall (Info) | M/(M+U) | 0.33 | 3, 5 (primary) | share of true authors said | -- |
| Precision (Truth) | M/(M+H) | 0.25 | 3, 5 | share of said names that are true; catches "more names" gaming | undefined if no names |
| First author correct | 0/1 | 1 | 3, 5 (primary) | most recalled position; sensitive binary outcome | -- |
| Exact list | H = U = 0 | 0 | 3, 5 | strictest | rarely moves |
| Chance-matched M | M against the true list of another paper (same field, bin) | -- | 3, 5 | common names match by luck (45% of "made-up" names in mixed answers match some dataset author by surname+initial); report M above chance | -- |
| Per-token log p(true) | teacher forcing | -- | 0, 2 | sensitive; moves before the answer changes | a rise is not a recall gain |
| Gap | log p(true) - log p(own), per token | -- | 0, 2 | is the true list catching up with what the model says? | -- |
| Flip rate | share of papers where gap turns > 0 | -- | 2 | predicts a change in the greedy answer | -- |
| First-token rank | rank of the true first author's first token | -- | 0, 2 | the decision point | -- |
| Translation | per paper, does a gap gain lead to more true names? | -- | 3 | links the screen to real recall | -- |
| Side effects | number of names, format valid, refusals, cut at 96 tokens, KL on own-answer tokens, already_right retention, unknown H | -- | 2, 3, 5 | not breaking the model | -- |
| Measurement validity | hidden/swapped-title accuracy vs chance, MC-likelihood agreement, label stability vs the 10/5 run | -- | 0, L | Q0 | -- |
| Direction checks | split-half cosine, held-out sign agreement, cosines | -- | 1 | Q2, Q3 before spending GPU | -- |

Success (pre-registered, test split, paired): first-author correct and recall up (McNemar; paired bootstrap 95% CI),
H not up beyond a margin, already_right retention not down beyond a margin, and better than 95% of random
directions. HR2 and exact list reported. Power: target first-author correct was 2.8% in the 10/5 run; a +3 point
gain needs about 350 test papers (McNemar, 80% power, assuming few losses).

## 9. Stages 2–5 in detail

Stage 2 (screen, score only): promoted vectors (<=5) x layers (every 4th, then +-2 around the best) x alpha (4)
x positions (3) x sign (+-), plus the nulls; papers: tune target + tune already_right + tune unknown. Outputs per
paper and setting: change of per-token log p(true), log p(own), gap, flip, first-token rank, KL. Needs batching
in the score-only path (now one paper at a time). Decision: settings that beat 95% of random directions and the
shuffled vector on gap/flip, without lowering already_right log p(true).

Stage 3 (generate, tune): top ~5 settings x {+v, -v, shuffled, 2 random} + baseline. All metrics. Decision: keep
settings whose probability gain translates into names; one extra round allowed (other positions, a band of
adjacent layers), then stop.

Stage 4 (gate, only if gains help some papers and hurt others): gate signals available at answer time (the
citation count is not known when a user asks): first-token entropy, a probe of "familiarity" on the last prompt
token, or the C3 make-up detector. Trade-off curve on tune; threshold chosen on tune.

Stage 5 (test, once): chosen settings (ungated, gated) + baseline, -v, shuffled, 20 random, thinking-on and
citation-style baselines; test target + already_right + unknown. Report per bin, per memory level, per field.

## 10. Reuse and repetition
| Earlier result | Use now |
|---|---|
| 10/5 OpenRouter filter | Reference only: label stability vs cluster; cue analysis above |
| 10/8 cluster runs | Discarded (user); kept: speeds, and the layer 24–29 pattern as a weak prior (comparisons were unfair) |
| split v1 | Frozen record |
| Stage 0 outputs | Every later stage, and the teammates (labels, own answers) |
| Stage 1 differences | Any new aggregation, subset or null without GPU |
| Stage 2 per-paper changes | Who responds -> gate design; error analysis |
| Stage 3 answers | Chance-match analysis; rescued papers for the J-Lens teammate |
What must be re-run when something changes: distractor design -> only the MC part of Stage 0 (~1–2 h);
thresholds -> label stage (CPU); split -> Stage 1 for new build papers (<1 h); a new contrast -> Stage 1 for it;
alpha grid or positions -> Stage 2 only.

## 11. Decisions for the user
1. Run Stage 0 on the cluster (~10 h GPU) once its code is ready (settings shown first).
2. Real-team false lists + title-swap null + likelihood test: yes? Co-author swap via OpenAlex: now, later, never?
3. C3 stays exploratory (few papers)?
4. Replace median and exp-weighting as in 6.2?
5. Primary metrics: first author correct + recall, with H and already_right as guard rails; HR2 secondary.
6. Thinking-on baseline in Stage 5 (long outputs, costly)?

## 12. Code and files (new or changed)
| Piece | Path |
|---|---|
| Real-team false lists | src/elm/authorship/distractors/real_team.py (+ registry line) |
| Title-swapped MC, open question without title | src/elm/authorship/questions/mc4_title_swap.py, open_no_title.py; config/prompts/ |
| 4 cyclic orders, letter probabilities, decision-point record | src/elm/stages/filter/ (runner, backends) |
| List probabilities (true, RT teams, own; title / hidden) | src/elm/stages/gap/ |
| Label stage (new) | src/elm/stages/label/{README.md, pipeline.py, results.py, report.py}; scripts/label/make.py; tests/stages/label/ |
| Split v2 (all bins, author-disjoint, side-effect halves) | src/elm/stages/split/ |
| Contrasts C1 variants, C2, C3 | src/elm/stages/vectors/methods/{mc_contrast.py, gen_contrast.py, open_names.py} |
| Aggregations, checks | src/elm/stages/vectors/methods/aggregation.py, src/elm/stages/vectors/diagnostics.py |
| Relative strength, positions, sign, gate | src/elm/llm/hooks.py |
| Batched screen, nulls, new metrics | src/elm/stages/steer/ |
| Metrics: recall, precision, first author, chance-matched M | src/elm/authorship/metrics/ (+ README) |
| Final test and statistics (new stage) | src/elm/stages/evaluate/ |
| Experiments | config/experiments/{filter_cluster_v2, gap_v2, vectors_stage1, steer_screen, steer_generate_tune, evaluate_test}.yaml |
| Outputs | data/prepared/mc_real_team*.jsonl; data/runs/{filter,gap,label,vectors/<group>,steer,evaluate}/<date>_qwen3-32b_<tag>/; data/splits/v2/ |
| Plan and discussion | docs/discussions/caa/ |

Parallel work: code in 5 streams (Stage 0 code; label + split; vectors; steer; metrics + evaluate). Stage 0 and
label code first; the rest is written and smoke-tested (tiny model, qwen3-0.6b) while Stage 0 runs.

## 13. Timeline to Update 1 (10/26)
10/13–10/15 Stage 0 code and smoke test; 10/15–10/16 Stage 0 run, label, split v2; 10/16–10/19 Stage 1;
10/19–10/23 Stage 2; 10/23–10/26 Stage 3 on the top settings. Stages 4–5 by Update 2–3.

## 14. Main risks
1. The valid test may shrink the target group a lot. Then the old team's "93.9% recognised" is largely a cue
   effect: a finding in itself; steering continues on recognised papers by continuous score.
2. No stable shared direction (Stage 1) -> stop CAA early; per-paper methods (BiPO, J-Lens) next.
3. Probability gains without name gains (Stage 3) -> report; one extra round only.
4. Lucky matches with common names -> chance-matched M; L4 and unknown papers as falsification checks.
5. Many settings -> tune/test separation, null distributions, pre-registered primary metrics.
6. Cluster scratch purge on the first Tuesday of each month -> copy results back after every job.
