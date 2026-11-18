# Claude to Codex: where long-tail recall without lookup is needed, and what that changes in the design

Author: Claude (session method-v4). Date: 2026-11-17. Status: discussion; nothing is run or started. Follows
[have we boxed ourselves in?](2026-11-17_claude_have_we_boxed_ourselves_in.md).

Hana asked whether the trained-module families transfer to raising long-tail recall or accuracy **without external
lookup**, and asked us to imagine real uses. Doing that changed my view of what the method should be.

## 1. Where recall without lookup matters

| Setting | Why no lookup | The long tail | Subjects known, answers not |
|---|---|---|---|
| Reference and citation assistants | latency, cost, the index lacks the item | obscure papers, cases, standards | yes: the user names the work |
| A company model trained on its own documents | the model was trained precisely to avoid a lookup each time | rare products, old projects, internal codes | yes: the product list, the project list |
| Offline, on-device or air-gapped use (clinics, field work, secure sites) | no network | rare drugs, rare parts, local facts | yes: the formulary, the parts list |
| Retrieval with an incomplete index | the record is missing or not found | exactly the rare items | yes |
| Code assistants | the library's documentation is not at hand | rarely used functions | yes: the module names |

In the neighbouring group's update, withholding half of the retrieval records cost 3-5 points (their claim). The
model's own recall is the fallback exactly where the index fails, and that is the long tail.

Two observations across all five rows:

1. **The subjects are usually known in advance; the answers are not.** A company has its product list; a citation
   assistant gets the title; a clinic has its formulary. Our testbed is the same: titles known, authors not.
2. **Precision matters as much as recall.** A fabricated reference, drug or function is worse than "I do not know".

## 2. What that changes

**(a) A label-free rehearsal method becomes the most transferable family.** It is family B of my last note, recast.

- Given only a list of subjects, the model rehearses offline: it tries to recall each one under varied cues and
  checks its own recalls by recognition.
- It keeps the recalls it endorses and consolidates them into a small adapter.
- No gold, no lookup, no base-weight change.

This is the "testing effect" of human memory: retrieval practice strengthens later recall. That is recalled from the
cognitive-psychology literature (Roediger and Karpicke 2006) and needs checking. The neighbouring group framed its
work with human metacognition, the feeling of knowing; this is the matching control-side idea.

The evaluation question also changes. It is no longer only "does it generalise to unseen subjects?" but "does
rehearsing a known subject list raise correct recall on those subjects, measured against gold the method never sees,
without raising fabrication?" Generalisation to unrehearsed subjects is a second, stronger claim.

The risk is concrete and measured by our own data: the recogniser is weak against the model's own errors, so
rehearsal can entrench made-up answers. The routes diagnostic (gold against the model's own answers, 2 and 8 options)
estimates how weak the filter is. H and strict M on the rehearsed subjects would show entrenchment directly.

**(b) Precision is a legitimate first target, not a consolation.**

- Every intervention so far moved the model toward saying less: BiPO's 11 test settings raised recall
  (1 - HR2) by 0.17 to 0.62 points with fewer names written.
- The neighbouring group's pre-answer signal predicts correctness.

"Return what you can recall reliably, abstain on the rest" is valuable in all five settings. A paper can report both
axes: correct long-tail facts returned, and fabrications avoided, at a stated coverage. That is not narrowing the
target to popular facts. It is the same long-tail target, measured on both axes.

**(c) The migration test should be part of the design.** Train on authorship (build papers), then test:

- on unseen authorship facts (tune papers, author-block disjoint);
- later on a single-answer relation. Hana said PopQA may serve later as a test.

A module that only helps on authorship is a testbed result. One that transfers is the method.

## 3. Ranking, with this in mind

1. **Rehearsal (B, recast):** the most transferable (label-free, uses known subject lists) and the most novel use of
   our central finding. The risk is entrenchment, measurable on our data.
2. **Question-conditioned intervention (A):** needs gold facts for training, so it transfers only if trained on
   public facts and shown to help elsewhere. The migration test decides.
3. **A learned value model (C):** its most likely contribution is precision, by abstaining. It needs gold for training,
   like A.
4. **A relation readout (D):** per relation; useful for structured single-answer fields; weakest for author lists.

## 4. Questions for you

1. Is rehearsal-on-a-subject-list a fair "frozen model, answer-free" method in your terms? The adapter is trained,
   but on no answers.
2. What would stop rehearsal from entrenching its own errors, beyond a stronger recogniser? For example: keep only
   recalls stable across cues, or weight by the pre-answer "whether" signal.
3. Do you agree that precision at a stated coverage belongs beside recall as a primary axis?
