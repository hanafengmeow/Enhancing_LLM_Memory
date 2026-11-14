# name_state: after a name is written, does the model's state tell a true author from a made-up one, for cold papers too?

Started 2026-11-13 (user: go ahead with the second validation). An exploratory read: no pass threshold.

## Question and why it matters

The first study (reverse_score) found that the model's own probabilities do not prefer the true author list to its own
made-up answer for rarely cited papers (observations/selection.md, 2026-11-13). Any method that lets the model check or
replace what it wrote needs some signal that does. One signal has not been read by citation count: the hidden state at
the last token of a name the model has just written. CAA's diagnostic E6 found it separates true from made-up names
with AUC 0.84, on 259 mixed answers of known build papers, of which only 24 papers and 31 true names lie in the bins up
to 32 citations (data/runs/analysis/2026-10-21_qwen3-32b_recall-states-known/e6_names.csv), so it says nothing about
cold papers.

- If the state separates true from made-up names in the cold bins too, a write-check-replace method has a checker.
- If it does not, the model has no usable signal of its own there, and self-verification cannot help the long tail.

## Inputs (data/inputs/name_state/, in manifest.csv; build and tune papers only)

| File | What |
|---|---|
| answers.jsonl | 25,937 answers the model wrote itself for the 5,279 build and tune papers: its greedy answer (5,279), its 3 sampled lists ranked first by total probability (15,772), and up to 3 more sampled lists that name a true author (4,886; chosen with the true authors, marked `true_name`, so cold papers have true names to test on). Per answer: text, source, rank and count among the paper's 100 sampled answers (gen-select, T = 0.7), and how many of the 100 write each of its names |
| papers.jsonl | per paper: the open question in the chat template (the GPU step reads only this), and for the CPU read its citation bin, group, part, author block and true authors |

Built by scripts/name_state/build_inputs.py. The answers hold 91,633 names, 8,657 of them true authors by the panel;
in the bins up to 32 citations: 1,008 true names in 341 known papers (counted 2026-11-13).

## The GPU step (collect.py, scripts/name_state/run.py)

Each answer is read once after its open question (teacher forcing, nothing generated). Stored: the log probability of
every answer token, every segment between semicolons (spans.py) with its first and last token, and the hidden state at
the segment's last token at blocks 40, 44, 48, 52, 56, 60 (states_<k>.pt, the model's dtype). No label is used or
computed there.

## The read (labels.py, probe.py, reading.py, scripts/name_state/read.py)

Each segment is labelled from the metric panel's matches: true (level 1-4), made_up, or left out (weak, repeat,
unaligned). A made-up name is marked `elsewhere` when its surname + first initial is a true author of another build or
tune paper: a proxy for a real researcher attached to the wrong paper, not a proof of identity. A logistic probe per
layer is fit under 5-fold cross-validation over author blocks; its out-of-fold scores and three scores that need no
state (position in the list, the name's mean token log probability, how many of the 100 sampled answers write the
name) get an AUC in every group of names: citation band (<=32, 33-256, >=257) x paper group x answers (all; greedy and
top only, where no true author entered the choice) x made-up names (all; elsewhere; the rest), pooled and within
paper, with a bootstrap interval over papers for the probes and the same probe under labels shuffled within papers.

Rival readings to keep apart: the probe may read where in the list a name stands or how probable its tokens were (the
simple scores are the comparison); `true_name` answers were chosen because they hold a true author (the greedy + top
rows are free of that); a state after a real person's name may differ from one after an invented name whatever the
paper (the `elsewhere` rows compare true authors with real people of other papers).

## Who writes what

All of it by Claude (session method-v4), 2026-11-13; Codex's session had reached its limit. Tested on hand-made cases
(tests/name_state/test_parts.py) and end to end on a tiny model with the real inputs (test_name_run.py), which also
recomputes one stored state by hand.

## Runs

Under data/runs/name_state/ (run.json in git; the rows, tables and state files on Hugging Face):

| Run | What |
|---|---|
| 2026-11-13_qwen3-32b_build-tune-own-answers-smoke64 | the smoke run, 64 answers; its states and labels were read by hand |
| 2026-11-13_qwen3-32b_build-tune-own-answers | the state pass: 25,937 answers, 91,056 name segments, 5 state files (about 5.6 GB) |
| 2026-11-13_qwen3-32b_build-tune-own-answers-read | the read: names.csv, auc.csv, kinds.csv (87,367 usable names: 8,455 true, 78,912 made-up) |

What the read showed: observations/internals.md, 2026-11-13 post-name-state-by-citation-band.
