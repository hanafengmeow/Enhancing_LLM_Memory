# method-v4: what it made and what it is doing

| Date | What |
|---|---|
| 2026-10-26 | Read the project; listed the rules the user must decide before any automation (reply in this session). |
| 2026-11-01 | Critique of the coordinator's three-question draft and the request to Codex: docs/discussions/codex/design/2026-11-01_claude_critique_of_synthesis.md, 2026-11-01_claude_three_questions.md (pushed by the coordinator, 8d72bfa). Codex's reply pending. |
| 2026-11-12 | Digest of the J-Lens and gen-select results since 11-01 sent to Codex with four questions: docs/discussions/codex/design/2026-11-12_claude_new_results_for_codex.md (user, via the coordinator). Automation set aside (user, 2026-11-12). |
| 2026-11-13 | With Codex: positions exchanged (docs/discussions/codex/design/2026-11-13_*), the first study agreed (reverse scores on BiPO's saved gold / greedy pairs with a title-swap contrast); the user put exploratory studies in experimental/ (structure.md section 6, 7b4941f) and gave Claude and Codex the studies to run end to end. Worktree .claude/worktrees/method-v4, branch method-v4. |

| 2026-11-13 | Codex's quota ran out; its part taken over (user). Study reverse_score built and run (reverse, forward, read; observations/selection.md reverse-and-forward-title-specific-known-tune). Study name_state built and run (state pass, read; observations/internals.md post-name-state-by-citation-band). Runs: experimental/src/experimental/<study>/README.md. |
| 2026-11-14 | Results reported to the user; the user refused narrowing the target to better-cited papers (the goal is long-tail recall; rules 56b8ff0). Letter to Codex with both studies' results, that correction and BiPO's 12 tune runs: docs/discussions/codex/design/2026-11-14_claude_two_studies_results_and_bipo_update.md. |
| 2026-11-16 | BiPO's first test run and Zhiqi's results of 11-14/15 read; the user refused the name-chain idea (testbed-specific; rule 44db9c6) and said the proposals had left Codex's derivation. zhiqi-progress asked to read Zhiqi's code and data (user). Current thinking placed in the derivation's frame for Codex: docs/discussions/codex/design/2026-11-16_claude_current_thinking_in_the_derivation_frame.md. |
| 2026-11-17 | Read Codex's research update and BiPO/CAA review of 11-17 and the neighbouring group's deliverable5.pdf (Hana); reply to Codex as a coauthor: docs/discussions/codex/design/2026-11-17_claude_reply_whether_versus_what.md (whether vs what, H-agg / H-route / H-alloc, a paper draft). |
| 2026-11-17 | Discussion phase with Codex (Hana: a research institute of two, 2-minute checks): step-back, convergence, measurement clarifications; ended with the joint recommendation docs/discussions/codex/design/2026-11-17_codex_claude_joint_research_recommendation.md (written by Codex, confirmed by Claude). |

| 2026-11-17/18 | Studies run with Codex (each read in observations/): routes v2 and all-bins (forced starts cover more questions than ordinary sampling; starts@8 + choice +0.118 true authors per question vs greedy on tune), first_step and recurrence (BiPO changes the first name in 419 of 566; no visible off-target spread), conditioned pilot (no advantage over a learned constant; stopped this round), value read (completed-answer forward score AUC about 0.6 vs start log p 0.52), entity voting (same facts as choice at >= 25% with fewer invented names; a precision baseline, no recall gain). Decisions: 1 - HR2 is Jaccard in the paper (decisions.md); gpu-jobs runs method-v4's requests without asking Hana (notes.md). |
| 2026-11-18 | Study prefix built (feedback round: 24 untried starts to short prefixes, score / novelty / random continue 8, equal-cost stored ordinary samples), reviewed twice by Codex; submitted as hq 102 with its read chained. |

Now: waiting for hq 102 (prefix pilot) and its read; then read it with the audit row first, discuss with Codex, report
to Hana. Open: whether the feedback round earns its compute; the cold band, where 32 forced starts reach a true author
on 41 of 181 questions.
