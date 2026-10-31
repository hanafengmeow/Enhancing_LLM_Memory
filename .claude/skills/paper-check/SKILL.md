---
name: paper-check
description: Use before any text of the course report (Overleaf sigconf.tex, or a local draft of a section) is put into Overleaf or called done, again after every rewrite of it (wording-only rewrites included: diff before and after for meaning changes), and whenever the user asks to check, verify or review the paper's numbers, claims or citations ("查一遍", "核对", "paper check"). Read-only: traces every number to the run file it came from and recomputes it, checks that each sentence claims no more than its statistics allow (null results, uncorrected p, selection after seeing data), and checks every citation against references.bib and a public record. Reports a table of findings; never edits the text, never commits.
---

# Checking the report before it goes into Overleaf (user, 2026-10-31)

Written for this project from the essentials of outside skills the user chose not to install (phd-skills
paper-check, Research Desk citation-check and paper-critique, claude-scholar's results rules, Hermes' null-result
structure): no hooks, no background agents, no hosted servers, no commits. The check reports; the paper session
fixes; the user approves every Overleaf edit.

## 0. Input and ground rules
- Input: the .tex text to check (a local draft, or sigconf.tex read from Overleaf: download the project zip in the
  built-in browser, read only). Check only hana's sections; Zhiqi's and Minyan's text is never checked or changed.
- Every number in a draft carries a `%` comment naming its source (run folder and file, or a deck slide). A number
  without one is a finding by itself.
- Read run files from origin/main (`git show origin/main:<path>` or a detached worktree in the scratchpad); data
  files kept only on Hugging Face or in ELM_TrainningData/ are read in place, never copied into the repo.
- Known traps: tests.csv's HR2 (and H, U) `rank`, `share_helped` and `share_hurt` are reversed (code review AC-1,
  not fixed): never quote them; recompute from papers.csv. Tune intervals (analysis e5.csv) resample papers; test
  intervals (evaluate tests.csv) resample author blocks: say which. HR2 changes are changes in HR2 (0 to 1), not
  "per 100 papers"; M changes may be written per 100 papers.

## 1. Number trace
For every number in the text (counts, means, intervals, p-values, AUCs, percentages, layer and strength values):
recompute it from the named file with a short script (pandas, in the scratchpad) and fill one row of

| # | Text (quote) | Source file, column, filter | Recomputed | Match |
|---|---|---|---|---|

Rounding to the text's precision is a match; anything else is a finding. Derived numbers (a range over controls,
a count of settings below all controls) are recomputed from their parts, not taken from a slide or a message.

## 2. Claims against evidence
For every sentence that states a result, fill one row of

| # | Claim (quote) | Evidence (number, interval, p, n) | Strongest wording allowed | Finding |
|---|---|---|---|---|

Wording rules:
- Interval includes 0: "no reliable change" or "within noise"; never "improves", "helps", "a trend toward".
- Interval excludes 0 but the effect is one of several measures or groups tested on the same setting: give the
  number, say the p-value is uncorrected and how many measures were tested; never "significant" alone.
- A setting chosen after seeing tune data: say it was chosen after looking at N settings; its tune effect is
  exploratory; only the test run confirms.
- An effect that the controls (random directions, label-shuffled vector) also show is not the vector's effect:
  state the controls' range next to it.
- "The model names more people" (n_names up) and "writes fewer names" (n_names down) must be checked before any
  claim about M or HR2 at that setting.
- Never present a positive steering result: the CAA test is within noise (docs/sessions/paper/notes.md).
- A comparison with another method (gen-select, J-Lens) is "not a direct comparison" unless both ran on the same
  papers with the same labels and measure.

## 3. Citations
- Every `\cite{key}` exists in references.bib (read from the Overleaf zip); every key used has author, title, year.
- A reference added or changed by this session is checked against a public record (the arXiv abstract page or
  OpenAlex `api.openalex.org/works?search=<title>`, fetched directly): title, first author and year match. Never
  write a reference from memory; never send references through a third-party hosted service.
- What a cited paper is said to show is checked against its abstract or the passage, not recalled.

## 4. Null-result structure (sections that report no gain)
Check that the section states, in this order: the hypothesis tested; the method and its controls; what was found
with intervals; what the result rules out; the likeliest reasons it did not work, each backed by a number from our
runs (selection on tune, a harder tune set, effects shared with the controls).

## 5. After any rewrite, even "wording only" (user, 2026-10-31)
A rewrite for plain or less machine-like wording is checked again before it goes into Overleaf: keep the text from
before the rewrite, diff the two, and for every changed sentence check that the meaning did not move. On
2026-10-31 a wording-only pass that changed no number still changed the meaning of 6 sentences; the third check
caught them:

| Before (correct) | After the rewrite (wrong) | What moved |
|---|---|---|
| "two settings at layer 24 gained more" | "two settings gained more" | a scope dropped: over all layers there were four |
| "the four vectors are nearly one direction (cosine 0.93-1.00 at layer 24)" | "the four vectors of a cell point almost the same way" | a scope dropped: at layers 0-16 the median's cosine is -0.07 to 0.43 |
| "34 fewer names and 38.5 fewer made-up ones" | "34 fewer names, 38.5 fewer of them made up" | a part made larger than its whole |
| "(-0.21 to 0.00, within noise)" | "(-0.21 to 0.00)" | a qualifier dropped from an interval that includes 0 |
| "whether the same held on tune is not in a run file" | "we did not check this on tune" | a fact changed: the check was done, only not saved |
| question quoted, then "with the prior work's system message" | "with its system message: <question>" | the user turn reads as the system message |

For each changed sentence ask: is a scope (layer, group, strength, "at layer 24", "from layer 24 on") still there;
is every qualifier still there ("within noise", "uncorrected", "almost", "most"); did "most" become "all" or
"some" become "none"; are parts still smaller than their wholes; is a "we did not" or "we found" still true; did
a quotation or a number move to another subject. Also read the new sentence alone for a self-contradiction
("M = 0, HR2 0.999"). A finding of this kind is reported as a meaning change, with the sentence before and after.

## 6. Report
Give the user (in Chinese, communication.md) the three tables with only the rows that are findings, plus the count
of rows that matched ("57 numbers checked, 55 match, 2 findings"). Each finding says what the text says, what the
file says, and the proposed fix. Nothing is edited until the user agrees.
