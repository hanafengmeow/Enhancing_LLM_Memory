# BiPO: what the proposal promises, one inconsistency to fix first, and the memorisation risk

## 1. What the submitted proposal promises (Fact)

Source: `~/Downloads/Project_Proposal.pdf` (submitted 2026-10-08T14:59:54Z), section 3.4.4 with Eq. 15-17, Tables 2,
4 and 6, Eq. 18-19, Figure 1. Written in session B (16e4e147) on 2026-10-08 (07:03, 09:24, 09:52 and 10:29 UTC).

- **Why BiPO:** "An averaged difference describes how the model's state changes when it reads a correct list, which
  need not be the change that makes it write one. BiPO does not average: it trains the vector directly while the
  model stays frozen."
- **Objective (Eq. 15)**, averaged over the build papers, with P_sv = the model with s·v_L added at layer L:
  E over s ∈ {+1, -1} of log sigmoid( s β [ log P_sv(y+ | x) / P(y+ | x) - log P_sv(y- | x) / P(y- | x) ] ).
  Adding the vector should make y+ more likely than y-; subtracting it should do the opposite. β "controls how
  sharply the preference is enforced".
- **Pairs:** x = the open question; y+ = the true author list; y- = "the model's own wrong answer to that question",
  "so the vector is trained to move the model away from the specific names it invents and toward the stored ones".
- **Layers and training:** "we train BiPO only at the two layers where CAA works best on the tuning set, and we choose
  β and the number of training epochs on the tuning set" (also Table 4: "BiPO layer and training: the two best CAA
  layers; β and number of epochs: tuning set").
- **Applying:** like CAA, h_{L,t} <- h_{L,t} + α v_L at the positions in P (Eq. 18); α ∈ {1, 2, 4, 8} on tune
  (Table 4: "Strength α (CAA, BiPO)"); the setting with the lowest mean HR2 on tune wins (Eq. 19).
- **What differs from the original (Table 2):** "the unwanted answer is the model's own wrong answer, and each paper
  has one exact correct answer"; the original "trains a style of answer, which many answers can satisfy".
- **List log-probability (Eq. 16-17):** "BiPO, the weighted mean, and the evaluation all use the probability that the
  model assigns to a given author list": ℓ(y | x) = (1/T) Σ_t log P(y_t | x, y_<t), "the average log-probability per
  token"; the gap m_i = ℓ(y+ | x) - ℓ(y- | x).
- **Role in the research questions:** Q3 (does a direction read while judging a list help when writing?) is answered
  by comparing the MC-contrast vectors with the open-answer contrast and with BiPO. Risks paragraph: "the open-answer
  contrast and BiPO are built to cover it" (the transfer risk).
- **Outcome table (Table 6):** "Only the log-probability of the true list rises" -> "larger strengths, other layers,
  or BiPO"; "Open-answer and BiPO vectors help, multiple-choice vectors do not" -> "reading a list does not transfer to
  writing one (Q3)"; "BiPO helps on build papers but not on test papers" -> "the vector memorized the build papers" ->
  "fewer training steps or more build papers".
- **Timeline (Figure 1):** "BiPO: train the vector", weeks of 11/2 to 11/16. An earlier, steering-only version of the
  chart (09:55) had the milestone "Update 2: ITI and first BiPO results"; the final chart says only "Update 2" (11/9).
- **J-Lens part (3.5.4, Zhiqi's):** alignment of the CAA or BiPO vector with each paper's readout direction (cosine).

## 2. How each choice was made

| Choice | State | Source |
|---|---|---|
| y- = the model's own wrong answer | Decided 2026-10-07 ("It is the error the model actually makes") | docs/decisions.md |
| y- must be the cluster model's own answer, not the OpenRouter answer (only 10.6% of OpenRouter answers match a local run word for word; "BiPO pushes away someone else's wrong answer") | Rule since 2026-10-08 | `.claude/rules/experiments.md`; session A (78154130), 2026-10-08 08:27 |
| Train only at the two best CAA layers; β and epochs on tune | Proposed (assistant, 2026-10-08 10:21); written in after the user's general "change the proposal"; the user never commented on the values | session B |
| Use the per-token average for list log-probabilities | Proposed (assistant) in the reviewer pass (09:41, data-checked); the user answered "change everything" (09:43) | session B |
| One `bipo.py` with an option for the negative (own wrong answer or a one-swap false list); each BiPO run in its own folder; changing the construction = a new run | Answer (08:27) to the user's question "So does this go in a separate data folder just for BiPO? Because we might change how BiPO is constructed later?" (08:23); now in docs/decisions.md (2026-10-08, "a method with its own pipeline (e.g. BiPO) gets its own folder"), `.claude/rules/code.md` and `.claude/rules/structure.md` | session A |

## 3. Open: per-token or whole-list log-probability?

The proposal contradicts itself (item 24 of [../caa/proposal_vs_code_2026-10-13.md](../caa/proposal_vs_code_2026-10-13.md),
"decide before writing BiPO"):
- Eq. 15 is written with P(y | x), the probability of the **whole list** (a sum of token log-probabilities).
- The next paragraph says BiPO "uses" ℓ(y | x), the **average per token** (Eq. 16).

How it happened (session B):
- 09:13: the plan was "add up the log-probability of every token of the list" (sum).
- 09:39-09:41: the reviewer pass found that "the longer the list, the smaller the summed probability"; data check:
  true lists 3.56 names on average, the model's answers 4.90, 48% of target papers differ by 2 or more names, so
  comparing summed probabilities "mainly compares length". Fix proposed: the per-token average.
- 09:52: the "List log-probability" paragraph was rewritten with the average; Eq. 15 kept P(y | x).

Worked example (assistant, 10:21): the true list has 12 tokens, the model's answer 20, every token at log-prob -2.
Sums: -24 vs -40, gap +16, so the true list looks "almost said" only because it is shorter. Averages: -2 vs -2,
gap 0. With summed gaps the weighted mean's exp(m) weights can differ by e^38, leaving one paper.

Code today: the gap stage stores both totals and per-token means, but its margin uses the totals
(`src/elm/stages/gap/pipeline.py`: margin = logp_true_total - logp_own_total); the 10/8 layer screen's baseline of
-52.3 was a summed log p (session A, 21:50). Item 15 of the CAA list is the same issue for the weighted mean.
**Not decided.** Algorithm 1 in [../retrieve_vs_fabricate/math_and_algorithms.md](../retrieve_vs_fabricate/math_and_algorithms.md)
has the same open point.

## 4. The memorisation risk

- Proposal: "The main risk is that the vector memorizes the build papers instead of learning how to retrieve; the
  held-out test set measures whether it generalizes." Next step if it happens: "fewer training steps or more build
  papers" (Table 6). β and the number of epochs are chosen on tune.
- Related leak (Proposed (assistant, 16:46), not decided): the same author can appear in build and test papers;
  split so that authors do not overlap. The closest-work report lists as a reviewer worry "authors shared between
  build and test papers, or steering that injects build-set names", and "author-disjoint splits" as a strength.
- Contrast (Proposed, 21:36): algorithm 4 has only 4,096 parameters (one gain per head), "cannot store author
  names", so it cannot cheat by memorising; a BiPO vector has 5,120 numbers per layer.

## 5. Links to the math notes (Proposed (assistant, 2026-10-08 17:10 and 21:36), not decided)

- "BiPO's first step from zero goes exactly along ḡ", the average gradient of "true list more likely than own
  answer"; CAA (Δμ), BiPO and the KL-optimal direction F^-1 ḡ are three approximations of one problem.
- Algorithm 1 = "BiPO's first step plus a KL constraint", in one backward pass per paper; also an upper-bound test.
  See [../retrieve_vs_fabricate/math_and_algorithms.md](../retrieve_vs_fabricate/math_and_algorithms.md).

## 6. Literature

- BiPO = Cao et al., NeurIPS 2024, arXiv 2406.00045. The steering report did not extract its numbers and found no
  open-ended recall results for ReFT or BiPO ([../literature/report_steering_for_recall.md](../literature/report_steering_for_recall.md)).
- The user's own reading notes on the BiPO paper ("Related Paper: BiPO") are in the Google Doc, tab Hana -> Oct 1,
  copied from Lark on 2026-10-08 (session D, 58531d5f). Their content is not in the sources used here.
