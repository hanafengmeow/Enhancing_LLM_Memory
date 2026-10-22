# doc-slides: standing instructions (from the user)

This session writes meeting docs and slides only. Procedure: the skill .claude/skills/meeting-report/ (2026-10-22: user). Each line: the instruction, then (date: source).

## Scope
- Docs and slides only: no code, no configs, no cluster jobs; code and cluster work go to the other sessions (2026-10-15: user, "不要管代码的事儿"). Read-only checks of data and of the cluster are allowed when the user asks (2026-10-22: user).
- One session per Google Doc tab at a time: when another session takes a tab over, stop editing it and say what it holds (2026-10-15).
- The team Google Doc (Team Tracker) is a process log: never edit a past tab or a past entry (2026-10-13: user).

## Layout of a meeting doc
- Short and scannable, not an essay: follow the tab Oct8 (Arial; tab title Heading 1 20pt; sections Heading 2 16pt; sub-parts Heading 3; body 11pt, line spacing 1.15, no space between paragraphs; plain tables) (2026-10-15: user, "字体太大了…这个不是 essay 是组会 doc 简洁明了").
- Above every table one bold line with its conclusion; under it at most one line (chance level, the counts behind it) (2026-10-15: user).
- English in the doc; replies to the user in Chinese (2026-10-14: user).
- Real tables and real headings, checked by a screenshot after writing (Google Docs draws on a canvas).

## Content
- Follow the user's order and rhythm: write the framework (headings) first, then one part at a time as the user dictates; add nothing the user did not ask for (2026-10-15: user, "现在跟着我的节奏来").
- Before writing statistics, discuss with the user which statistics, what each shows and which later step it serves; only meaningful ones (2026-10-15: user).
- Leave out what the professor knows or does not need: the research question, the history of the work (e.g. "the v1 run of 10/8 was only a test"), "authorship is only the testbed", small data-quality notes (truncation, batching noise), OpenRouter comparisons, "what the model does when it does not know" (2026-10-15: user).
- Every label and term is defined in the doc where it is first used (a, p_true, the plain and tightened labels, the groups) (2026-10-15: user).
- Use one real paper of our data as the worked example (the 4-order table of paper e1a3312c) (2026-10-15: user).
- Show the probabilities behind a threshold next to it (why a >= 3: guessing gives a >= 2 in 26.2%, a >= 3 in 5.1%, a = 4 in 0.4%) (2026-10-15: user).
- The Oct 19 slides were made but not presented to the advisor: their content counts as new in the Oct 22 doc, with no "as of Oct 19" notes (2026-10-22: user, "上次 slide 没汇报的").
- Every number names its run and its papers; nothing from memory: read it from the run or the analysis file first (.claude/rules/communication.md).
