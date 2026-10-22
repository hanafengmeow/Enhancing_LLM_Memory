---
name: meeting-report
description: Use whenever the doc-slides session is asked to plan, frame or write a meeting note, a progress slide deck or a course update report for the Enhancing_LLM_Memory project ("组会", "meeting note", "构思框架", "slides", "update report", "Oct 22 的 doc"; the user writes in Chinese). Gathers what changed since the last report from the repo, the other sessions, the last doc tab and the slides, builds a ledger of experiments, results, interpretations, decisions and open questions, picks the skeleton for the report type, shows a headings-only framework first, then fills it section by section with the user.
---

# Meeting report: from "what changed" to a framework to the filled doc

Read first: docs/sessions/doc-slides/notes.md (the user's rules for docs: they override anything below),
docs/sessions/doc-slides/track.md (what was already written).

## 1. Set the boundary
- The boundary is the last entry in the team Google Doc (Team Tracker, tabs under Hana; the newest dated tab).
  Everything after it is new, including slides or talks given between two doc entries (e.g. the Oct 19 deck,
  presented but never written into the doc): those go into the next doc.
- Write down what the advisor has already seen (the last tab, the slides) and the advisor's feedback on it: it is
  not repeated, and the feedback must be answered in the new report.

## 2. Gather (background agents for the long reads; never read a transcript whole)
In this order, numbers copied exactly with their run or file:
1. The last doc tab and the slides since (built-in browser; Google Slides gives text with get_page_text; Docs is a
   canvas: use screenshots or ask an agent).
2. HANDOFF.md, docs/experiment_design.md ("This round" and the "Changes" since the boundary), docs/next_steps.md,
   docs/decisions.md and docs/runs/gpu_log.md rows since the boundary.
3. Results: docs/discussions/analysis/README.md and every file it links for entries dated after the boundary;
   docs/discussions/<topic>/ touched since (`git log --since=<boundary> --name-only`).
4. Other sessions: SESSIONS.md (who does what), then their transcripts since the boundary:
   `python .claude/skills/meeting-report/extract_sessions.py --since <YYYY-MM-DD> --out <scratchpad>/sessions`
   (the user's own messages and decisions, the last replies of each day). Meeting transcripts the user pasted are
   in there too: the advisor's comments come from them.

## 3. The ledger (in the scratchpad, not in the repo)
One row per item, each with its source (file, run, session and date) and a status: verified (read in a run or a
results file), inferred, open.

| Kind | What it holds |
|---|---|
| Ran | experiment, papers, settings, state (done, running, queued) |
| Result | the number, its unit, its baseline and control, the run |
| Interpretation | what we think it means, and its rival explanation |
| Decision | what the user decided, the date |
| Open | what waits for the user or the advisor |

Mark what the advisor already saw. Leave out what notes.md says the advisor knows or does not need.

## 4. Pick the skeleton for the report type
| Type | Skeleton |
|---|---|
| Weekly meeting note (doc tab) | 0 one-line status; 1 what ran since the last entry (one table); 2 results (one sub-section per finding, each opened by its conclusion); 3 what we think it means (interpretations and hypotheses, marked as such); 4 next experiments (each tied to the hypothesis it tests); 5 questions for the advisor |
| Results deck (slides) | the question; setup (one slide); the main result figure with intervals; controls and robustness; examples (gains and losses); limits; next |
| Design or decision doc | the question; options (purpose, output, cost, risk); recommendation and fallback; who decides what |
| Course update (Update 1-3, draft) | the course's required format; the content from the three above |

## 5. Show the framework, headings only
- One line per section saying what it syncs with the advisor; no details yet.
- Check it against notes.md (concise, what the advisor knows is left out, English in the doc) and show it to the
  user in Chinese; change it until the user says to write it; then write only the headings (layout of the tab
  Oct8: Arial, Heading 1 20pt, Heading 2 16pt, Heading 3 14pt, body 11pt).

## 6. Fill it with the user, section by section
- Before a section with statistics: propose which statistics, what each shows and which later step it serves;
  write after the user picks.
- Each table: one bold conclusion line above it; at most one line under it. Every number from the ledger's source,
  checked again before typing. A screenshot after writing.
- One session per tab: if another session works on the tab, stop and tell it what the tab holds.

## 7. After writing
Update docs/sessions/doc-slides/track.md (what was written, where, what is left) and commit only that file.
