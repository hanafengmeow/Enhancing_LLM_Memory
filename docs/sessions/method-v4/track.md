# method-v4: what it made and what it is doing

| Date | What |
|---|---|
| 2026-10-26 | Read the project; listed the rules the user must decide before any automation (reply in this session). |
| 2026-11-01 | Critique of the coordinator's three-question draft and the request to Codex: docs/discussions/codex/design/2026-11-01_claude_critique_of_synthesis.md, 2026-11-01_claude_three_questions.md (pushed by the coordinator, 8d72bfa). Codex's reply pending. |
| 2026-11-12 | Digest of the J-Lens and gen-select results since 11-01 sent to Codex with four questions: docs/discussions/codex/design/2026-11-12_claude_new_results_for_codex.md (user, via the coordinator). Automation set aside (user, 2026-11-12). |
| 2026-11-13 | With Codex: positions exchanged (docs/discussions/codex/design/2026-11-13_*), the first study agreed (reverse scores on BiPO's saved gold / greedy pairs with a title-swap contrast); the user put exploratory studies in experimental/ (structure.md section 6, 7b4941f) and gave Claude and Codex the studies to run end to end. Worktree .claude/worktrees/method-v4, branch method-v4. |

| 2026-11-13 | Codex's quota ran out; its part taken over (user). Study reverse_score built and run (reverse, forward, read; observations/selection.md reverse-and-forward-title-specific-known-tune). Study name_state built and run (state pass, read; observations/internals.md post-name-state-by-citation-band). Runs: experimental/src/experimental/<study>/README.md. |
| 2026-11-14 | Results reported to the user; the user refused narrowing the target to better-cited papers (the goal is long-tail recall; rules 56b8ff0). Letter to Codex with both studies' results, that correction and BiPO's 12 tune runs: docs/discussions/codex/design/2026-11-14_claude_two_studies_results_and_bipo_update.md. |

Now: no study running and none proposed; waiting for the user's direction and Codex's reply (the 5-minute watch is on).
Open with the user: whether "the model checks and selects its own answers" is closed for the long tail; the method
discussion with Codex then turns to how a true name gets generated at all for cold papers.
