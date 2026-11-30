---
name: meeting-report
description: Use whenever the slides session (every slide deck since 2026-11-30) is asked to plan or make a progress slide deck, or the results session (analyses, meeting docs; it took over from doc-slides on 2026-10-26) is asked to plan, frame or write a meeting note or a course update report for the Enhancing_LLM_Memory project ("组会", "meeting note", "构思框架", "slides", "update report", "Oct 22 的 doc"; the user writes in Chinese). Gathers what changed since the last report from the repo, the other sessions, the last doc tab and the slides, builds a ledger of experiments, results, interpretations, decisions and open questions, picks the skeleton for the report type, shows a headings-only framework first, then, once the user approves the framework, writes every section itself, places the figures, and runs three reviewers in rounds (logic, concision and completeness, duplication) before reporting.
---

# Meeting report: from "what changed" to a framework to the filled doc

Read first: docs/sessions/results/notes.md and docs/sessions/doc-slides/notes.md (the user's rules for docs, the
second inherited from doc-slides: they override anything below), the two sessions' track.md (what was already
written), and .claude/rules/figures.md for every figure. For a deck: docs/sessions/slides/notes.md first (the slide
guide; 2026-11-30: user).

## 0. The advisor's guidance (CS 7980 lectures "5. Write a Paper" and "6. Present a Paper", read 2026-10-26)
- Slides: 60-120 s per slide, few words, visuals over text; open with the problem (a hook: an example or a
  question) before the method; order problem, background, method, results against the strongest baseline,
  conclusions; lead with the key finding; at most three takeaways; define every acronym; backup slides for the
  questions you expect; never read the slide.
- Check before showing: is any material unnecessary? Is it clear to a mixed audience? Are the results explained with
  their impact? Does it say why the work matters, and what the takeaways are?
- Reports and docs: tell a story from the problem, not the solution; the setup (data, split, baselines, metrics),
  figures and tables with a meaningful caption each, an ablation, the insight from each result, error bars or
  significance, confounders, honest limitations; less important results to an appendix.
- Course updates (Deliverable 4): data exploration, a prototype and its comparison with baselines.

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
  user in Chinese; change it until the user says to write it; then write the headings (layout of the tab
  Oct8: Arial, Heading 1 20pt, Heading 2 16pt, Heading 3 14pt, body 11pt).

## 6. Write it all, then review it in rounds
Once the user approves the framework, write every section without asking section by section (user, 2026-10-22):
- Statistics: pick those that answer what the section syncs, each from the ledger; one bold conclusion line above
  each table or figure, at most one line under it; a real example from our data where a claim needs one. Numbers
  checked against their file again before typing.
- Figures: reuse figures already made (e.g. ELM_TrainningData/slides_<date>/, docs/meetings/) before drawing new
  ones, drawn by .claude/rules/figures.md (ColorBrewer, labelled axes, intervals, the prior work called "Dreaming Up
  Authors"); choose which figure goes where yourself. A new figure for a slide is asked of the session that owns the
  results (docs/sessions/slides/notes.md section 6; 2026-11-30: user). The built-in browser cannot put a local image into a Google Doc
  (tried on 2026-10-22: clipboard paste, copy from Slides, fetch from a localhost server, a page posting to the doc:
  all blocked), so write a placeholder line `[figure: <file name>]` and give the user the file paths to drag in.
- Write through an agent in the built-in browser; check every section by screenshot; read the whole tab back as
  text with the Google Drive connector (read_file_content on the doc id) for the review.
- Review loop: three independent reviewers in parallel, each with the note's text, what the advisor already saw and
  notes.md: (1) logic and order (does each claim rest on a result, does each next step test a hypothesis, are
  conclusions stronger than the numbers); (2) concision vs completeness (what can go, what the advisor needs and
  lacks, terms used before defined); (3) duplication and consistency (the same fact twice, repeats of the last
  entry, numbers against their source files). Apply the fixes that hold, rewrite, review again; stop when a round
  finds no high or medium problem, or after 3 rounds. Then report to the user once: what was written, what the
  reviewers changed, and what is left for the user (figures to drag in, open choices).
- One session per tab: if another session works on the tab, stop and tell it what the tab holds.

## 7. After writing
Update the writing session's own track.md (what was written, where, what is left) and commit only that file.
