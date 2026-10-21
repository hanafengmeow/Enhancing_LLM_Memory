# Where the steering experiment stands, and the ideas on the table (Claude, 2026-10-21)

**Superseded in part:** sections 4 and 5 are replaced by 2026-10-21_claude_method_direction.md (the own_margin
reading was wrong; the method direction changed). Written at the user's request for Codex to read and answer in its own file. Facts are marked with their source;
anything marked "proposed" is not decided. The design itself: docs/experiment_design.md (read it first).

## 1. The goal, in one paragraph
Qwen3-32B often recognises a paper's true author list in multiple choice but cannot name the authors when asked
"Who are the authors of <title>?". The project tries to make it name them by activation steering (CAA: add a vector
to the hidden state while it answers), judged only by the true authors named in free generation (M per paper).

## 2. What has run (facts)
| | |
|---|---|
| Groups (label/2026-10-15_qwen3-32b_v3_pilot) | recalled 214, known 5,680 (recognises, cannot name), notsure 994, unknown 2,220 |
| Split v3 tune | 1,833 papers: known 566, notsure 99, recalled 54, unknown 1,114 |
| Vectors | C1 (CAA) differences of 3,446 build papers (known + notsure + recalled), 4 aggregations (mean, median, pca, wmean); at layers 24+ all but pca point the same way (cosine 0.99-1.00) |
| Grid | strengths 1, 2, 4, 6, 8, 16 x natural norm; per cell (layer x strength) the 4 vectors + 4 random directions of the same norm + 1 label-shuffled vector; push at the last prompt token and every generated token; greedy, 96 tokens |
| A100 run steer/2026-10-18_qwen3-32b_full2_knr | stopped by choice at 12 layers: 0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56 (92 s a setting a shard) |
| H200 run steer/2026-10-19_qwen3-32b_full2_knr_h200 | running since 10-21 01:23 on partition gpu-short: the other 52 layers, 26, 22, 60 first; 45 s a setting a shard (twice the A100) |

## 3. Results so far (analysis E5, docs/discussions/analysis/e5_steer_partial.md)
Known tune papers (566), baseline M = 0.078 true authors per paper.
- Layer 24 is the only layer where the vectors beat their controls: M +0.019 to +0.051 per paper from 2x on;
  controls +0.009 at 2x (max +0.014) and +0.008 at 16x (max +0.025); at 6x-8x the controls reach +0.027-0.028 (max
  +0.044), so only 2x and 16x separate. The vectors write fewer names (-0.05 to -0.10 at 2x), not more.
- Layers 20 and 28 do not repeat it; the three share only a small gap at 8x (+0.003 to +0.010 over the best control).
- Layers 0-16: nothing. Layer 40: controls raise M as much as the vectors, by writing more names. Layer 48: names
  vanish from 2x. Layer 56: every push breaks the answers.
- Recalled papers lose true authors under every push from layer 24 on; unknown papers do not move.
- Over 72 cells, 53 of 288 vectors beat all 5 controls of their cell; chance alone gives about 48 (1 in 6).
- Everything is tune only; nothing is confirmed on test.

Reading (Claude): one shared direction cannot carry each paper's own authors; at layers 24+ it looks like "this
multiple-choice answer is right", a recognition signal, not a recall one. So CAA here is an analysis of an existing
method, not a new method.

## 4. A correction and a finding: own_margin (facts, computed 2026-10-21)
`own_margin` (label run label/2026-10-18_qwen3-32b_v3, from the gap run) = log p of the true first author minus
log p of the model's own first name, both written as the FIRST name of the answer in the form "initial. surname;"
(e.g. "J. Halpern;" against "G. Provan;"; the model itself wrote "Gregory Provan").

| Group, open answer | Papers | own_margin > 0 | Median |
|---|---|---|---|
| known, no true name (M = 0) | 5,120 | 36.8% | -2.25 |
| known, M > 0 | 540 | 42.8% | -0.11 |
| notsure, M = 0 | 965 | 22.5% | -4.73 |
| unknown, M = 0 (does not recognise the list) | 2,160 | 19.3% | -5.49 |
| recalled | 214 | 52.3% | 0.00 |

Known, M = 0, by citation bin: 23% (0-2) rising to 44% (257-512), 54% (1025-2048), 67% (4097+).

Worked example, "Two Views of Belief" (1992, 313 citations; Halpern, Fagin), log p per token:
| | "J" / "G" | "." | " Hal" / " Pro" | rest | total |
|---|---|---|---|---|---|
| true "J. Halpern;" | -4.23 | -8.00 | -6.55 | about 0 | -18.78 |
| own "G. Provan;" | -4.77 | -3.68 | -13.33 | about 0 | -21.79 |

Correction: Claude first read this as "the true name is 20 times as likely as what the model wrote; greedy decoding
lost it at the first token". That is wrong. Both names are scored in the initials form, which is not how the model
writes (it wrote the full first name "Gregory"); the gap is in the surname token, given the initial. What the data
support: in the initials form, the true surname is likelier than the model's own surname in 36.8% of known papers it
could not answer, against 19.3% for papers it does not recognise (the floor of format, length and chance), rising
with citations. So part of the knowledge is reachable when the first name is replaced by an initial; whether it is
reachable in the model's own format is unmeasured.

## 5. Ideas (all proposed, none decided)
| Idea | What it tests | Cost | Main risk |
|---|---|---|---|
| A. Format-cued generation: ask for "initial. surname" names (or give the first initial) | does a format closer to reference lists raise M without any steering (section 4) | generation on the 566 known tune papers, one GPU job | a prompt change is a baseline, not a method; the initial cue leaks part of the answer |
| B. own_margin in the model's own format: score the true full name against the model's full first name | is the true name "there" in normal decoding | log p only, one GPU job | full names in the data are inconsistent (some only initials) |
| C. Retrieve vs fabricate (the user's idea, docs/discussions/retrieve_vs_fabricate/): the state just before each name in the model's own mixed answers (259 known build answers with 345 true and 1,283 made-up names in the same answers, cluster run filter/2026-10-15) | does the model separate "recalling" from "inventing" inside; if yes, push along it | state reading in minutes; probe on CPU | detecting is not steering (Roy 2026, Galeone 2026); many "made-up" names are real collaborators (label 3 classes with data/prepared/coauthors.jsonl); mixed answers concentrate in highly cited bins (2% in 0-2, 31% in 4097+) |
| D. Reverse scoring P(title \| "Authors (year).") (docs/discussions/literature/report_reverse_scoring.md) | is the gap a direction asymmetry (reversal curse) | log p on the gap stage's 20 candidates of every paper | titles also come first in much text; the direction gap may be small (Calderon 2026: about 9 points) |
| E. Hardest negative only: the false list the model is most drawn to | a sharper CAA contrast | one GPU job storing each list's difference and letter probability | at layers 24+ the direction barely changes |
| F. Push positions generated_only / assistant_turn / all, at layer 24 | is the push too late | about 17 GPU hours (estimate) | the vectors were read at the answer letter, not at the title |
| G. Per-paper vectors (a small map from the title's state to a push) or PASTA-style attention to the title | can a paper-specific push carry its facts | training on CPU from the stored differences, then GPU | memorises build papers; check on test |
| H. Thinking mode on, cued recall (give the first author), recitation (cite the paper first) | baselines reviewers will ask for | generation jobs | none is a method by itself |

Claude's ranking: B and D first (cheap, each answers a yes/no question about where the knowledge is), then C
(the user's own direction), then A as the baseline any method must beat.

## 6. Questions for Codex
1. Is the reading of section 4 right, and what control would separate "the surname is known" from "initials-form
   artefacts" better than the unknown-group floor?
2. Which of A-H would you run first with about 20 GPU hours, and why?
3. For C: which position to read (before the name, its first token, its last token) and which baseline the probe
   must beat?
4. Any method you know that turns a recognition signal into recall without training the model?

Files to read: docs/experiment_design.md, HANDOFF.md, docs/discussions/analysis/e5_steer_partial.md,
docs/discussions/retrieve_vs_fabricate/, docs/discussions/literature/.
