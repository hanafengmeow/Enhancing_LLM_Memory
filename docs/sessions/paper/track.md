# paper: track

## Made
- (nothing in Overleaf yet)
- 2026-10-30: skills review (read-only; nothing installed; tarballs in this session's scratchpad only): Research Desk
  (najikay/claude-research-skills, usable without its hosted server), phd-skills paper-check (fcakyon/phd-skills,
  the skill file alone), claim-ledger / null-result ideas from Citation Needed, claude-scholar, Hermes; skipped:
  research-superpowers, the claude-scholar and phd-skills plugins (hooks), PaperJury.
- 2026-10-30: section-by-section plan for hana's parts given to the user in the session (numbers checked against
  evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24 tests.csv and rescues.csv, analysis
  2026-10-26_..._both-L16 e5.csv, 2026-10-21_..._recall-states-known, label/2026-10-18_qwen3-32b_v3, split v3).

- 2026-10-31: the results deck (Google Slides "Capstone-Research result", hana's slides 1-12) and the local decks
  read; they settle the framing (takeaways slide), the test's HR2 in the main table, the tune-choice caveat ("best of
  ~300"; tune baseline 7.8 vs test 13.4 per 100), E6 and dynamic steering as next steps. Only what was done is
  updated (user).
- 2026-10-31: caa-next checked the CAA facts list (side-session notes, caa-next_check_for_paper_2026-10-31.md): items
  1-3, 5 OK; tune grid = 96 cells, 384 real + 480 control settings (e5_settings.csv); the deck's "~300" = the 328 real
  settings looked at when the test setting was chosen on 10-22; test HR2 is a mean change of -0.0021 in HR2 [-0.0042,
  -0.0003], p 0.039, uncorrected, not "per 100 papers"; tests.csv's HR2 rank and share_helped/hurt are reversed (AC-1,
  not fixed): use rank 0 of 21, fell for 4.0% / rose for 3.4% of known papers; strict M +0.26 per 100 [-0.11, +0.59].

- 2026-10-31: draft of the steering Methods and Results (LaTeX, English; 5 tables' worth of numbers, HR2 first, every
  number re-read from the run files) in this session's scratchpad, paper/methods_results.tex; figures F0-F5 requested
  from results-present through the coordinator.

- 2026-10-31: Overleaf read (download zip, read only): sigconf.tex = the D3 text (Introduction, Related Work 2.1-2.5),
  no Methods or Results yet; main_minyanxu.tex is Minyan's own document; references.bib has rimsky2024caa.
- 2026-10-31: figures F0-F5 from results-present (ELM_TrainningData/paper_figures_2026-10-31/, outside git) put in the
  draft; the draft compiles locally with acmart sigconf (4 pages, no overfull box; the test table is full width).
- 2026-10-31: skills: the user wants no outside skill installed; extract their essentials into our own skill
  (plan shown to the user, not written).

- 2026-10-31: skill paper-check written (ae65532); a fresh subagent ran it on the draft: about 285 numbers, 281
  matched; 11 number/fact and 12 wording findings plus the missing hypothesis and "what it rules out", all fixed in
  the draft (23 edits; the draft before the check: scratchpad paper/methods_results_before_check.tex).
- 2026-10-31: Methods (section "Methods: Activation Steering") inserted into Overleaf sigconf.tex before the
  bibliography; compiles, 6 pages; the only error is figures/f0_pipeline.pdf not yet uploaded.

- 2026-10-31: the 6 figure PDFs uploaded to Overleaf folder figures/ (Overleaf's upload endpoint from the built-in
  browser, files served once from a localhost server in the scratchpad, stopped after); recompiled: 6 pages, no error.

- 2026-10-31: reread for logic (user): Methods fixed in the draft and in Overleaf (false lists defined, shuffled
  control described as the code builds it, h(t) per text, natural norm defined, Dreaming Up Authors cited, US
  spelling); Results: tune figure sentence, third reason reworded, a summary paragraph; Overleaf Methods = draft
  (sha256 equal), compiles, 6 pages, no error.
- 2026-10-31: the user wants all our figures and tables: F6-F12 requested from results-present; tables T5-T8
  (examples, tune vs test, all 16 test measures, Step 1 per bin) to be written here.

- 2026-10-31: Results with F1-F12 and 8 tables; second paper-check (about 300 numbers, 2 off; 6 claim and 2
  caption findings), all fixed; the main one: the test HR2 drop comes mostly from the 104 papers whose M changes
  (-3.86 of -4.87 summed), not from fewer made-up names (the draft had said the opposite). Methods + Results in
  Overleaf sigconf.tex (sha256 of the section = local draft), F2 redrawn and F6-F12 uploaded; compiles, 12 pages,
  no error. PDF: scratchpad paper/overleaf_2026-10-31.pdf.

- 2026-10-31 (user): \clearpage at the end of the steering sections; F0-F12 redrawn by results-present with one
  colour meaning per colour (Dark2 aggregations, the vector #1b9e77, controls grey, RdBu better/worse and true/made-up,
  Purples reading points) and Libertine; F0 now a two-column method figure (figure*, panels a-c); all 13 uploaded,
  Overleaf section = local draft (sha256 b09196c4...), compiles, 13 pages, no error.

- 2026-10-31 (user: reread for logic, AI-sounding and roundabout wording): Methods and Results rewritten sentence
  by sentence (19 paragraph edits: shorter sentences, fewer colons, no run-file jargon, a repeated sentence removed,
  the test choice now justified by the largest lead over controls of all 384 settings, 3.3 per 100 over their mean,
  checked in e5.csv); F12 caption colours fixed (blue/red). Overleaf section = local draft (sha256 1dc09169...),
  compiles, 13 pages, no error.

- 2026-10-31: third paper-check on the rewritten text (about 470 values recomputed, no number changed by the
  rewrite; 9 findings, 6 of them meaning changes the rewrite had introduced), all fixed; Overleaf section = local
  draft (sha256 081af2a5...), compiles, 13 pages, no error.

## Doing now (2026-10-31)
- Waiting for the user to read Methods and Results in Overleaf.

## Waiting for the user
- Overleaf access (the built-in browser is not signed in; the 10-13 PDF in ~/Downloads was read instead).
- The choice of a skill, if any; RQ3; figure redraws by results-present; then edits one section at a time.

## 2026-12-15/16: the final report in the new Overleaf project (6b21cd5d5c8c4294d646721d)
- Hana's sections 5.1, 5.4, 5.5, 5.7 filled from her handoff, then expanded; slide figures (ELM_TrainningData/slides_2026-12-14)
  as two-column figures; main.tex switched to the ACM sigconf template (user); 16 references added after checking
  each against its arXiv page (two citation audits with the Citation Integrity Auditor procedure).
- User, 2026-12-16: Abstract, Introduction, new Section 2.6 (citation-matched multiple choice, label run bin_table.csv)
  and Conclusion written; Section 2 changed only by one phrase and one pointer sentence; other authors' text intact
  (checked after every edit).
- paper-check on the new text (about 165 numbers, 158 matched; 15 findings) fixed the same night. Open: the PopQA
  best-of numbers (34.3/38.5/42.9) come from a scratch read and are marked preliminary in the text; no source comments
  in the Overleaf text.

