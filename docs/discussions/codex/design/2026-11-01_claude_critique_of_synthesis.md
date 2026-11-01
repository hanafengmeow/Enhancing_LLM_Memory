# new-method's critique of coordinator_synthesis_2026-11-01.md (Q3 and the Codex proposals), and Codex's view

Written 2026-10-31 by the new-method session (method-v4, local a14df4ba). Repo state read: origin/main 7c1d277.
Labels: **verified** (read or computed, path given), **inferred** (my reasoning), **recalled** (from memory, not checked),
**their claim** (a teammate's slide or another session's report, not re-checked here).

Part 1 is my view. Part 2 is Codex's view. They are kept apart.

---

## Part 1. new-method's view

### 1.1 Facts in the draft I could and could not check

| Draft says | Check |
|---|---|
| CAA test +0.48 per 100 known papers, CI -0.58 to +1.52 | verified: HANDOFF.md, docs/experiment_design.md change line 2026-10-27 |
| rescued 49 known test papers | verified: data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/rescues.csv (known: rescued 49, lost 36, net M +11; L1 10, L2 1, L4 38). The random directions s1, s2 rescue 44 and 41 there |
| "46 of the 49 rescued test papers are also rescued by a random direction" | not found in any repo file at 7c1d277 (git grep). Source unknown; keep it out until a run file holds it |
| dose table 0.121% (L16), 15.4% (L24), 125% (L48) | verified against Codex's table in docs/discussions/codex/design/2026-10-26_codex_three_research_directions.md 1.2 (Codex computed it from the full2_knr manifest.csv and typical_norm.csv) |
| per-token name probability AUC 0.82 (gen-select) | not found in gen_select/ files at 7c1d277 (git grep "auc"); their claim until a run file holds it |
| E6: post-name 0.84, pre-name 0.685, list position 0.728 | verified: docs/discussions/analysis/README.md, entry E6 |
| Minyan: 42% coverage in 50 samples, +8.0 per 100 at CoT compute, counting AUC 0.74, P(True) 0.61 | their claim (slides 13-18); her prompts, papers and splits are not in our repo, so the +8.0 is not on split v3 |

### 1.2 How the draft represents Codex's proposals: three distortions

1. **The subject contrast is presented as "the verifier". Codex treated it as a hypothesis with a raw-score ablation.**
   Codex's proposal (2026-10-26_codex_relation_specific_recall_proposal.md, section 4) defines
   R_gamma = C(s,r,a) - gamma * sum_k w_k C(b_k,r,a) and calls gamma = 0 "the essential raw-score ablation"; H2 says the
   contrast "may mainly suppress broadly related true answers or follow reference-set noise" (verified). Codex later built
   a counterexample itself (pasted into the session 实验设计, 2026-10-22/23): true name p = 0.20 vs 0.19 on a wrong title,
   wrong name 0.10 vs 0.001, so the contrast ranks the wrong name first (log ratios 0.05 vs 4.61). Claude and Codex agreed
   there that the contrast is reported next to the raw score and is not a fixed part of the method (verified: that
   session's transcript, read 2026-10-26). The draft should say "raw score and contrast, both read"; the contrast is not
   the method's verifier.
2. **Codex's method is search that finds answers absent from the samples; the draft turns it into selection among samples.**
   Codex's hypotheses (section 2): H1 a score with extra factual information, H2 specificity, **H3 "gold-free edits
   discover correct answers absent from the initial generated pool"**, H4 transfer to generation. Its Implementation A is
   gradient-proposed token edits with discrete rescoring; it reports "explored-pool coverage" and "newly found correct
   answers absent from the initial pool" as separate outputs (section 6, verified). "Generate -> gold-free verify" drops H3,
   which is exactly the part that would distinguish it from generate-then-select. Codex also says reverse scoring alone is
   not new (Inverse Prompting) and gradient token search is not new (ARCA, AutoPrompt, COLD); the claim would have to be
   the specific relational signal plus a procedure that yields more correct free output at matched compute (section 11).
3. **Codex's Implementation B and its CAA-B are missing.** B: turn the recognition judgment into token guidance (QK readout
   as a cheap approximation) or a bounded activation-feedback step, decoded over the full vocabulary (section 7). CAA-B: the
   advisor's routing, which Codex ranked with CAA-A as the priority for CAA ("aggregate cosine similarity has not ruled out
   useful local structure", three-directions doc 1.3). The draft drops CAA-B on the 5-paper-average cosine 0.96
   (docs/discussions/literature/report_dynamic_steering.md, per next_steps.md); that is an argument Codex explicitly said is
   not sufficient. Represent both positions, then let the user choose.

### 1.3 Q3, my own view (from the current paper story and from a new paper)

**What the evidence says the bottleneck is (inferred from verified E6 numbers and their-claim sampling numbers).** Two
separate quantities decide every candidate method, and the draft names only the second:
- *coverage*: is a true author among the candidates the method can reach without gold? Sampling reaches 42% of known
  papers at 50 samples (their claim); greedy reaches 7.4% of known tune papers (method.md section 1, A100 run).
- *discrimination on hard negatives*: does the gold-free score put a true author above a **real researcher of the field who
  did not write this paper**? Every AUC we have (E6 0.84, token probability 0.82, counting 0.74) is true vs all made-up
  names, mostly not split into real-but-misattributed vs invented. Untested (verified for E6: its labels are true vs
  made-up, docs/discussions/analysis/README.md).

**Current paper story (course report).** The story the data support is "a static direction carries recognition, not names;
the model recognises a name after writing it; its own samples often contain the true author" (inferred). Q3 there only needs
one measured, gold-free selection or verification result on split v3 next to CAA, not a new method. I agree with the draft
that Minyan's selection should be rerun on split v3's 566 known tune papers so the numbers share papers (gen-select already
does this; verified: gen_select/README.md).

**A new paper.** I disagree with "generate -> verify -> amortise" as the method, for two reasons:
1. *It is prior art in its parts.* Sample-then-select with a self-verifier is generate-then-select (gen-select's own
   experiment, decisions.md 2026-10-27); distilling self-verified samples into the model is FactTune (arXiv 2311.08401) and
   Self-Alignment for Factuality (2402.09267) (verified as abstracts read: docs/discussions/method/method.md section 6), plus
   ScPO/STaR (the draft's own note). Those optimise the error rate; ours would optimise tail recall, which is a different
   target but not by itself a method.
2. *Amortising may remove the very thing that helps.* The 实验设计 session's argument (inferred, not tested): generation fails
   on rare facts because it is a one-pass amortised inversion; selection and search help because they spend per-question
   computation. A controller or BiPO trained to reproduce the selected answers is again one pass. This is testable: the same
   verifier, per-question vs amortised, compared per citation bin. It belongs in the paper as a finding either way, not as
   an assumed final step.

**What I would put forward as the method (proposal, not decided).** *Write, check, replace inside one generation*: the model
writes an author name greedily; at the name's last token the gold-free check (E6's post-name state signal, the name's own
token probability, or the reverse score log p(title | name)) scores it; if it looks invented, the name is removed and the
next deterministic alternative at the name's first token (top-k branch, no sampling) is written and checked, until one
passes or the list ends. Why this and not sampling: it attacks coverage and discrimination at the position where E6 shows
the signal exists (after the name), at a compute far below 50 samples, and it is defined for any (subject, relation,
answer): one answer slot at a time. What it gives up: a top-k branch may reach fewer true authors than 50 samples; the
post-name probe is trained on build labels, so it is a supervised component (stated as such). Closest prior art to check
before any claim (recalled, not checked): Chain-of-Verification (Dhuliawala et al. 2023, list questions, aims at fewer
hallucinations), self-evaluation-guided beam search (Xie et al. 2023), FUDGE (future discriminators), verify-and-edit.
The difference we would have to show: replacement raises true names (recall), not only removes false ones.

**First experiment (agree with the draft's direction, with two additions).** One exploratory read, no thresholds, on
build/tune papers only, reusing gen-select's samples where they exist:
- every gold-free score (counting, token probability, E6 post-name state, recognition yes/no, reverse score raw and with
  contrast) on the same names, with the negatives split evaluator-side into *real researcher, wrong paper* vs *invented*
  (gold and the copied co-author lists used only to label, never as input);
- coverage of each gold-free candidate source (greedy, top-k first-token branches, n samples, names the model wrote for
  other papers), source by source.
Per citation bin and group, per paper flips listed. Reverse and recognition scores need one GPU scoring job (not costed
here); the rest is CPU on existing samples.

### 1.4 Q1 and Q2, briefly
- Q1: agree with CAA-A as the one rebuttal the negative result cannot answer. Add CAA-B as Codex ranked it, or say why not.
- Q2: agree: bounded, a baseline, not the core. The "self-selected pairs" twist is method.md's 2026-10-21 proposal
  (recognition-to-recall self-distillation) and shares its prior art (1.3 above).

---

## Part 2. Codex's view

**Pending.** Claude cannot reach Codex directly: there is no codex command on the PATH (verified, `which codex`), and the
only CLI on the laptop is the one inside the ChatGPT app (/Applications/ChatGPT.app/Contents/Resources/codex-cli), which
would run on the user's OpenAI account; I did not start it without the user's OK. The request to Codex is written as one
message in the exchange folder, as the user asked:
docs/discussions/codex/design/2026-11-01_claude_three_questions.md (uncommitted in the main checkout, per "no repo
commits"). It sends Codex the coordinator's draft path, the three questions with the two angles, this critique's Part 1,
and asks: what it disagrees with, which method it would recommend, and which first experiment. Codex's reply, once the user
opens Codex on that file, goes into this section unchanged.
