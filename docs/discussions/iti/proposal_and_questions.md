# ITI: what the proposal promises, the questions for the professor, and "our ITI"

## 1. What the submitted proposal promises (Fact)

Source: `~/Downloads/Project_Proposal.pdf` (submitted on Canvas 2026-10-08T14:59:54Z), section 3.4.3, Eq. 12-14,
Tables 2 and 4, Eq. 18-19, Figure 1. The text was written in session B (16e4e147) on 2026-10-08 (09:52 and 10:29 UTC).

- **Heads:** "Qwen3-32B has 4,096 attention heads (64 layers with 64 heads each)."
- **Probe per head (Eq. 12):** p_h(x) = sigmoid(w_h^T o_h(x) + b_h), trained on the head output o_h(x) at the last
  token of the four multiple-choice texts of Table 3 (the CAA texts; the last token is the written answer letter).
  It separates texts that end on the true list from texts that end on the false list.
- **Head choice:** keep the K heads whose probes are most accurate on a held-out part of the build set.
- **Shift (Eq. 13-14):** o_h <- o_h + α σ_h θ_h, with θ_h = (μ+_h - μ-_h) / ||μ+_h - μ-_h|| (mean output on true-list
  texts minus mean on false-list texts, made unit length) and σ_h = standard deviation of <o_h(x), θ_h> over the build
  texts, "so that α counts standard deviations".
- **Values:** "We choose K ∈ {16, 48, 96} and α ∈ {5, 10, 15} on the tuning set; the original method used K = 48 and
  α = 15." Table 4 row: "ITI heads and strength ... tuning set".
- **Positions:** "ITI shifts its selected heads at the same positions" as CAA: generated tokens only; all positions;
  last prompt token and generated tokens (3.4.5, Eq. 18).
- **Selection:** like τ and K, by the lowest mean HR2 on the tuning set, ties broken by the share of fully correct
  lists (Eq. 19).
- **What differs from the original (Table 2):** "the heads are chosen with our same-paper contrasts rather than with
  true and false statements". The text: the original pushes a general habit (answer truthfully); we need the model to
  recall one specific fact per paper; a small push on a few heads may have fewer side effects than a whole layer.
- **Outcome table (Table 6):** "Recall rises on the test set but falls on the sanity group" -> "the vector trades known
  facts for new ones" -> "lower strengths, or the head-level shift of ITI".
- **Timeline (Figure 1):** "ITI: select and shift attention heads", weeks of 10/26 to 11/9 (Update 2 is 11/9).
- **J-Lens part (3.5.4, Zhiqi's):** for ITI, alignment is computed per selected head and then aggregated.
- **Code:** none (item 22 of [../caa/proposal_vs_code_2026-10-13.md](../caa/proposal_vs_code_2026-10-13.md)).

How the K and α values got in:

| When (UTC) | What | Label |
|---|---|---|
| 2026-10-08 09:35-09:38 | The assistant listed missing implementation details, including "which position ITI reads, which values K takes". The user (09:38): "don't bother with this" (leave these out). | Decided (user, 2026-10-08): no implementation details |
| 2026-10-08 10:21 | The assistant proposed default values K ∈ {16, 48, 96}, α ∈ {5, 10, 15} and asked for a nod. | Proposed (assistant, 2026-10-08) |
| 2026-10-08 10:23 | The user: "change the proposal". She did not comment on the values. | Decided (user): change the proposal, not the code |
| 2026-10-08 10:35 | The assistant: "you did not change the defaults, so I wrote it the way I proposed last time". | The numbers themselves were never confirmed by the user |

## 2. Four questions prepared for the professor

Proposed (assistant, session B, 2026-10-08 15:41 UTC), for that day's meeting. The user had asked: "So in today's meeting, should we focus
on explaining how ITI is built?". The assistant gave three reasons: CAA's
design was settled; ITI is the next method (10/26-11/9) with the most open choices; the professor brought up ITI
on 10/5 ("the professor brought up ITI unprompted on 10/5"). It also offered 3 slides (no answer).
**No record of the professor's answers was found in the sources.**

1. **What data should the probes use?** Now: the MC texts, where the model judges a list it is shown. This may find
   heads that "check a list" (recognition), not the heads used when the model writes names itself (recall).
   Option: a second probe set on the model's own open answers, reading head outputs at the first token of true-author
   names and of made-up names (the data of the open-answer contrast); then compare whether the two head sets overlap.
2. **Choose heads by probe accuracy or by causal effect?** Accuracy only shows the information can be read from a
   head, not that the model uses it; ITI itself shows a gap of about 40 points. Option, as in function vectors: push
   each of the 100 most accurate heads along θ, measure how much the true list's log-probability rises, re-rank.
3. **Is one shared direction enough?** θ is the same for every paper, so it can express "search memory more
   carefully, pick the right one", not "which author". ACT clusters per-question directions into 2-3 groups; we could
   group by field (8) or citation bin. Cost: fewer papers per group (472 build papers / 8 fields ≈ 60 per field).
4. **Should the strength adapt?** ACT scales strength with the probe; LITO generates at several strengths and picks.
   For us: push less when the probe says the model already retrieves correctly, which lowers the risk of breaking
   already_right papers (the "test better, sanity worse" row of the proposal's outcome table).

The assistant added that, if the professor agreed with question 1 or 2, a sentence could go into the proposal "before
submitting". **Conflict:** Canvas shows the proposal had already been submitted at 14:59:54Z, before this 15:41 message.

The user then asked two questions (15:47); the answers (15:48, Proposed explanations):
- "It seems that for each question we have no true average and false average, just 2 times?" (that is: no true mean and false mean per paper, only 2 texts?):
  yes, 2 texts per side, but d = (h1 - h2) + (h3 - h4) = 2 x [mean(h1, h3) - mean(h2, h4)] already is "true mean minus
  false mean". The two texts per side cancel letter and position bias; the real averaging is across the build papers.
  Ways to get more texts per side: use both false-list versions (4 per side), several false lists per paper, or the
  open-answer contrast (which averages over the names in one answer, for example 2 true vs 3 made-up names).
- "'is one shared direction enough' ... didn't understand": shared = the same vector for every
  paper at test time. Example: paper A's authors are "Zhang San, Li Si", paper B's are "Smith, Lee". If v held "Zhang
  San", asking about B would also push toward Zhang San, which is wrong. So v can only hold something both papers can
  use, such as "retrieve from memory, do not invent" ("how to retrieve, not which authors"). Two made-up examples of
  different failure types (famous names of the field instead of the true authors; right first author but invented
  co-authors) would need different pushes; one average dilutes both (the "averaging cancels out" worry from the
  10/2 group meeting). Grouping gives one vector per group; the proposal has only one shared direction (Q2).

## 3. "Our ITI" (Proposed (assistant, 2026-10-08 17:10 UTC), not confirmed)

Background: the user's own idea, "probe whether the model is making up or retrieving, then push based on that"
(15:51), and her request for the high level first: "all of this is still a bit too specific; I feel we
have not yet figured out our ITI direction at the high level" (17:05). Details, data and math are in
[../retrieve_vs_fabricate/](../retrieve_vs_fabricate/).

| | ITI (three sentences) | Ours (one to one) |
|---|---|---|
| 1 | The model knows inside whether an answer is true (probes can read it) but often says the wrong thing. | The model holds the paper's authors (it recognises them), but when writing names it does not retrieve them; it makes them up. |
| 2 | This "knowing" sits in a few attention heads. | "Retrieving" vs "making up" may show in a few heads, especially heads that look back at the title before a name. |
| 3 | Pushing those heads toward "true" makes the model more truthful. | Before each name, if the model looks about to make one up, push these heads toward "retrieving". |

Three differences from ITI:
- **What is pushed:** ITI pushes a "say the truth" attitude; ours pushes the act of retrieving memory.
- **How heads are found:** ITI uses true vs false answers; ours uses the model's own answers, names it retrieved vs
  names it made up. The proposal now finds heads with MC texts, which may find "list-checking" heads, not the heads used
  when writing names; the assistant called this "the core thing to change".
- **When to push:** ITI at every token; ours only before a name, and only when the model looks about to make one up.

Three research questions: **can we detect it** (before a name, does the inside differ between "about to retrieve" and
"about to make up"?); **can we push it** (does pushing along that difference raise the true author's probability?);
**recall or confidence** (does the push bring back true authors, or only make the model invent more confidently?).

The assistant asked whether this high level and the new metric were right; the user's next message (17:14) asked
about the data instead, so there is no explicit answer.

Related proposals (all Proposed, not decided): algorithm 4 learns a per-head "look at the title" gain with an L1
penalty, which would replace ITI's "top K by probe accuracy"; method A steers head attention back to the title. Both
are in [../retrieve_vs_fabricate/math_and_algorithms.md](../retrieve_vs_fabricate/math_and_algorithms.md) and
[../retrieve_vs_fabricate/metric_and_framing.md](../retrieve_vs_fabricate/metric_and_framing.md).
