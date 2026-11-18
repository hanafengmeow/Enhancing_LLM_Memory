# results: standing instructions (from the user)

This session presents the results: it reads the runs, runs the CPU analyses, draws the figures and writes the
meeting docs and slides (user, 2026-10-26; it took over from doc-slides, whose notes.md still applies to docs).
Procedure: the meeting-report skill; figures: .claude/rules/figures.md. Each line: the instruction, then (date: source).

- Scope: analyses, figures, meeting docs and slides; the MLflow session keeps MLflow, other sessions keep the methods (2026-10-26: user, via the main session).
- Ignore GPU card differences (A100 vs H200) when comparing runs (2026-10-26: user, via the main session).
- HR2 is written as the prior work defines it, (H + U) / (M + H + U), so results compare with the prior work (2026-10-26: user, "must match the prior work").
- The prior work is called "Dreaming Up Authors", never "Zhong et al." (2026-10-26: user).
- No Gantt chart and no course report PDF from this session (2026-10-26: user, "不需要").
- Figure B (the layer curve) shows the push strength plainly as multiples of the natural norm; captions never claim that early layers "do not work" (2026-10-26: user, via the main session).
- Slides use plain words, never our shorthand: "N papers newly name a true author" and "no longer name any", not "rescued" / "lost"; no "advisor's idea" labels; every term defined on the page (2026-10-26: user, second time: "same problem again").
- No speaker notes on slides; the presenter pill of the team template stays (2026-10-26: user).
- Figures fill the page; the slide's own text may be smaller. In the layer curves each aggregation is shifted sideways so every error bar shows (2026-10-26: user, "I like the first version").
- Every result page shows true authors named and HR2 (the prior work's main measure); the test page by citation bin comes right after the tune curves, with a tune-vs-test statistics table (2026-10-26: user).
- In example tables the names that count as right are highlighted (2026-10-26: user).
- A "next steps" page goes: what we found → the ways to improve that follow → the literature (paper names, method, result); an experiments page goes: what we ran → results → what it implies, with each method (ITI, BiPO) explained in one line (2026-10-26: user).
- No edits under src/elm/stages/steer/ or src/elm/stages/vectors/: caa-next owns them; a figure that needs something there asks caa-next (2026-10-27: the coordinator, for the user).
- Code changes are made in this session's own worktree (`git worktree add .claude/worktrees/results -b results origin/main`), never in the shared main checkout; tests with the main checkout's .venv and PYTHONPATH=<worktree>/src:<worktree>/core/src:<worktree>/gen_select/src (the .venv's editable installs point at the main checkout, so without it pytest imports main's code; working.md 9fd6751); commit only my paths, rebase on origin/main, `git push origin HEAD:main`. Doc-only edits may stay in the main checkout, committing only their paths (2026-10-28: user, via the coordinator).
- Run data goes to Hugging Face (hanafeng/elm-data), never into git; analyses read run data fetched from Hugging Face; no run data committed (2026-10-28: user, decisions.md a033e49, via the coordinator).
- Answer the user only in this session; after a reply, send the coordinator ONE short line (what changed, what waits for the user). Never message other sessions directly: anything another session needs goes through the coordinator (2026-10-28: user, via the coordinator).
- Observations log (observations/, 5bf225a): before designing an analysis read the "Newest entries" table of observations/README.md; when an analysis or figure shows something worth noting, add an entry in the README's format at the top of the file for its kind and one row at the top of the README table; commit only those files and push. Facts only, no meaning or next step (2026-11-01: user, via the coordinator).
- Paper naming (docs/decisions.md 36da20c): in the paper 1 - HR2 = M/(M+U+H) is "Jaccard" and "recall" is only M/(M+U); finished runs and column names unchanged. Slides and figures not re-decided: keep the slide rule (recall = 1 - HR2) and change no slide or figure until Hana decides (2026-11-18: Hana, via the coordinator).
