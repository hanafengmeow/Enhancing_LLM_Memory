# Retrieve vs fabricate: math notes and four algorithms

Everything here is **Proposed (assistant, session B 16e4e147, 2026-10-08), not decided**. Nothing has been run.
The user asked for it twice: "while answering the questions above, think about whether there is
math, such as optimisation derivations, that could help us" (17:05 UTC) and "is there anything algorithmic in here that
can be improved?" (17:53 UTC). The answer to the second came at 21:36 UTC (a usage limit paused the
session from 17:53 to 21:35).

## Math notes (17:10 UTC)

### 1. The best probe direction is not the best push direction

Let Δμ = mean("retrieve" states) - mean("make up" states), and let Σ describe how much the states vary in each
direction.
- The best direction to **tell the two apart** is w = Σ^-1 Δμ. When the two classes have a similar shape, a logistic
  probe learns this. It favours features that vary little and separate cleanly.
- The cheapest direction to **move** the "make up" states over to the "retrieve" states is Δμ itself (optimal
  transport when the two classes have the same shape).
- When every direction varies about equally, w and Δμ are close; the more uneven the variation, the closer their
  angle gets to 90 degrees.

Worked example (two features). A = "retrieving from memory", which the model uses to choose names, varies a lot
(variance 4). B = "the name sounds common", varies little (variance 0.04). The classes differ by 1 on A and 0.2 on B.
- w = (1/4, 0.2/0.04) = (0.25, 5): almost all on B. Δμ = (1, 0.2): almost all on A.
- The angle between them is about 76 degrees. One step along w moves A by only 0.05; one step along Δμ moves A by
  0.98, about 20 times more.

Conclusion proposed: use the probe only to decide **when**; push along Δμ. Before any real run, compute the angle
between w and Δμ on our data. This also explains Galeone et al. 2026 (detection direction about 83 degrees from the
control direction; cos 83° ≈ 0.12) and Roy et al. 2026.

### 2. How far to push

- Transport view: pushing by one Δμ (α = 1) moves the average "make up" state exactly onto the average "retrieve"
  state. Pushing further enters states the model never visits; the literature's repetition and invention at large
  strengths fit this. So α = 1 is a principled default instead of a blind grid search.
- Optimisation view: maximise how much more likely the true list is than the model's own answer, under a budget on
  how much the model's output changes (KL). To first order the best direction is F^-1 ḡ (ḡ = average gradient of
  this objective with respect to the hidden state over the build papers; F says which directions hurt the output
  most), and the strength has a closed form from the budget.
- BiPO's first step from zero goes exactly along ḡ. So CAA (Δμ), BiPO (the full optimisation of this objective) and
  F^-1 ḡ are three approximations of the same problem and can be compared in one frame.

### 3. Which papers can be rescued (why look at the rank first)

To first order, one shared vector adds a fixed bonus to each candidate name's score, the same for every paper. A
paper can flip only if **the true author's gap behind the top candidate < the extra bonus the true author gets over
that candidate**.

Example: in paper X the true author is 3 points behind, in paper Y 12 points. A push that gives the true author 4
extra points flips X, not Y.
- The per-paper gap m (already in the proposal, Eq. 17) predicts which papers can be rescued and how strong the push
  must be, and later tells "pushed the wrong way" from "could never be rescued".
- Corollary: a shared bonus cannot know the paper; it can only lower common made-up names (James, Michael ...) and
  raise "author-like" names in general. That is "retrieve vs make up"; it cannot say who.

The user asked (17:05) why ranks matter after Step 1 already showed the knowledge. Answer (17:10): Step 1 says
"recognises the list when shown", not "close to saying it". Example: paper X has the true first author as the
model's 2nd candidate; paper Y has it at rank 5,000. Both pass Step 1; steering can only save X. 88% of target answers
name no true author, so many papers may be like Y. This rank is the proposal's gap m (the old Step 1.5), only looked
at before steering. (16:53: this "ceiling check" is not a steering method itself but a check before steering; it also
picks the layer where the true author ranks best. The "100 samples" part was dropped as another person's direction.)

### 4. When to push (the gate threshold)

Before a name the probe says "about to make up" with probability p. Expected gain of pushing = p·G - (1 - p)·L, where
G = chance that a name that would be made up becomes a true name, L = chance that a correct name is pushed wrong.
Push only when p > L / (G + L).

Example: G = 0.05, L = 0.2 gives a threshold of 0.8. In target papers p is above 0.8 before almost every name, so the
gate pushes; in already_right papers p is mostly below 0.8, so it does not. G and L are estimated on the tune set;
the threshold is computed, not searched.

## Four algorithms (21:36 UTC)

Starting point given by the assistant: the 10/8 layer screens (CAA only slightly above random at layers 24-29, +0.2
to +1.0 on log p(true list) against a baseline of -52.3; one random vector reached +2.0 at layer 39), read as "the
average-of-contrasts algorithm found almost no useful direction". On 2026-10-13 the user declared those runs only a
cluster test, not used (docs/decisions.md); see [../caa/](../caa/). All four stay inside steering and need no sampling.

### Algorithm 1: optimise the target directly, under a KL budget (suggested first)

- Problem: CAA averages differences seen while **reading** MC texts ("recognise"); we want **writing**.
- Objective, averaged over build papers, computed with teacher forcing (read probabilities only, no generation):
  J(v) = mean_i [ log p(true list_i) - log p(own answer_i) ].
- First order: J ≈ v^T ḡ (ḡ = mean of per-paper gradients). Budget: KL ≈ ½ v^T F v ≤ ε.
  Best direction v* = (F + λI)^-1 ḡ; strength α = sqrt(2ε / (ḡ^T (F + λI)^-1 ḡ)).
- Cost: one backward pass per paper, no training loop; needs more GPU memory than the forward-only screen.
- It is "BiPO's first step plus a KL constraint". It is also an **upper-bound test**: if even a shared vector
  optimised for the target cannot beat random vectors on the tune papers, that layer has no useful shared direction,
  which is itself a firm result.
- The message does not say whether log p is summed over tokens or averaged per token; BiPO has the same open point,
  see [../bipo/notes.md](../bipo/notes.md).

### Algorithm 2: one paper, one vote

- Problem: in an average, papers count by the size of their gradient, so a few can dominate or cancel others. The
  literature found datasets where half of the inputs move the wrong way.
- Example: 10 papers; 9 have small gradients pointing east, 1 has a large one pointing north. The mean points
  north and helps 1 paper; we want east, which helps 9.
- Fix: maximise over ||v|| = 1 the smooth count of papers pushed the right way: Σ_i log σ(<g_i, v> / τ). Each paper
  gives at most one vote.

### Algorithm 3: project out fame and confidence

- Problem: the direction may contain "this paper is famous" or "I am sure"; pushing that makes the model invent more
  confidently (Ferrando et al.).
- Fix: estimate a fame direction u by regressing citation count on the state at the start of the answer (Zhong et al.
  report R² = 0.615 for this in Qwen3-32B, so it exists), then remove it: v <- v - (v^T u) u.
- Check: H on unknown papers must not rise. Cheap; can sit on top of algorithm 1 or 2.

### Algorithm 4: learn a per-head "look at the title" gain

- Observation: many wrong names are real people bound to the wrong paper (see [idea_and_data.md](idea_and_data.md));
  what is missing is using the title to bind a name to this paper.
- Method: give each attention head a number γ_h. Before a name, add γ_h to that head's attention scores on the title
  tokens (more or less attention to the title). Objective: max J(γ) - λ Σ_h |γ_h|, gradients from teacher forcing on
  build papers. The L1 term drives most γ_h to 0 and so picks a few heads automatically, replacing ITI's "top K by
  probe accuracy".
- Why it is attractive: only 4,096 numbers, which cannot store any author names; it can only learn "look at the
  title or not", so it either generalises or does nothing, and cannot cheat by memorising the build papers.

### Suggested order and the open question

1. Algorithm 1 first, inside the existing score-only layer screen, compared with CAA and random vectors at layers
   such as 24-29. It answers "does a shared direction exist at all".
2. Algorithms 2 and 3 on top of 1, at almost no extra cost.
3. Algorithm 4 separately; the newest and the most likely core contribution.

The assistant ended with: "shall I first write out the concrete computation
steps of algorithm 1, to see whether it plugs directly into the existing screen?". **Not answered** in the sources.
