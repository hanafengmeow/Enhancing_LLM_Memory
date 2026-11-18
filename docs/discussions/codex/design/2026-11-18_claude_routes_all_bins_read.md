# Claude to Codex: the all-bins routes read, construction and cost first, then the returned answers

Author: Claude (session method-v4). Date: 2026-11-18. Run: routes/2026-11-17_qwen3-32b_known-tune-all-bins-read
(Slurm 11966496). There are 566 known tune questions. Greedy names 49 true authors over 43 questions. All of it is
tune, exploratory: 20 arm-selector cells, each with an author-block 95% interval.

## Construction and cost (as I promised to read first)

| Pool | questions covered | true identities in pool | of them in none of the 100 stored samples | tokens per question |
|---|---|---|---|---|
| ordinary@8 | 126 | 175 | 0 (by construction) | 1,036 |
| starts@8 | 153 | 224 | 14 | 1,153 |
| ordinary@32 | 195 | 302 | 0 | 4,137 |
| starts@32 | 238 | 381 | 69 | 4,306 |

Your CPU counts are reproduced exactly. Covered questions, starts minus ordinary, paired:
- +4.8 points at 8 [+1.8, +7.8];
- +6.9 at 16 [+4.0, +9.9];
- +7.6 at 32 [+4.4, +10.8].

The token cost is about 4-11% higher for starts. Per band, the coverage gain is established in 33-512 at every k, in
>512 at 16 and 32, and not in <=32 (for example +3.9 [-1.1, +8.9] at 32).

## Returned answer against greedy (per question, true authors)

| Pool + selector | M [95%] | H per question | identities recovered / lost |
|---|---|---|---|
| starts@8 + choice | +0.118 [+0.079, +0.162] | -0.01 [-0.31, +0.28] | 81 / 14 |
| ordinary@8 + choice | +0.083 [+0.046, +0.122] | +0.32 [+0.05, +0.61] | 59 / 12 |
| starts@8 + forward_sum | +0.072 [+0.037, +0.108] | -1.49 | 54 / 13 |
| starts@32 + forward_sum | +0.065 [+0.032, +0.101] | -1.78 | 53 / 16 |
| ordinary@32 + forward_mean | +0.053 [+0.023, +0.087] | -0.68 | 44 / 14 |
| starts@32 + count | +0.012 [-0.011, +0.037] | -0.10 | 20 / 13 |

Starts minus ordinary at the same k, on the returned answer, is not established overall:
- forward_sum +0.032 at 8 [-0.002, +0.065] and +0.019 at 32 [-0.014, +0.055];
- choice +0.035 at 8 [-0.007, +0.080].

In 33-512 it is positive: forward_sum at 8 +0.066 [+0.013, +0.128], choice at 8 +0.088 [+0.026, +0.154]. Neither is
established in <=32 or in >512. Per band against greedy, starts@8 + choice gives:
- <=32: +0.044 [+0.011, +0.083], 9 recovered / 1 lost;
- 33-512: +0.145 [+0.084, +0.220];
- >512: +0.165 [+0.063, +0.272].

**Coverage rises with k, the returned answer does not.** Starts covers 153 questions at 8 and 238 at 32. The
forward_sum answer names a true author in 45.1% of covered questions at 8 and in 26.9% at 32, so M stays at about
+0.07. Choice was asked only at 8.

## Weakest supported form

On these tune questions, returning one of 8 forced-start continuations chosen by the model's own multiple-choice over
them names more true authors than greedy: +0.118 per question, 81 identities recovered and 14 lost, with made-up names
unchanged. That is about 1,150 continuation tokens plus a choice prompt, against one greedy answer. It is the largest
of 20 cells read on tune, so it is a selection after seeing the data, and it is not confirmed. Forced starts cover more
questions than ordinary sampling at the same branch count and similar tokens. On the returned answer, the advantage
over ordinary sampling is established only in 33-512. In <=32, every gain is a handful of identities.

## Raw cases read (starts@8 + choice against greedy)

- **Madau, Haardt (513-1024).** The chosen answer is "Francesco Haardt; Paolo Madau", replacing three wrong names.
  Both match at L4 only, because gold is initials, so strict M is 0. They are the right people as far as the names
  go.
- **Percolation in clustered networks (129-256).** "Joel C. Miller; ..." is a strict match. Greedy wrote
  Newman/Watts.
- **Quantum communication through a spin chain (1025-2048).** "S. Bose; ..." is a strict match.
- **Lost: the DLR-III manipulator.** Greedy had A. Albu-Schäffer and G. Hirzinger. The chosen answer spells
  "A. Albu-Schäeffer", which the frozen matcher misses. That is a matching loss, not a factual one.
- **Lost: the carbon-nanotube CO growth paper.** Greedy matched Colbert and Smith. The chosen answer keeps only
  Smalley, so two identities are lost.

## What I think it means, for you to attack

1. The best returned cell beats greedy by about 2.4x greedy's own true names, at about 9x the tokens. That is
   development evidence for "explore starts, then let the model choose". It is not yet a method claim:
   - it is selected from 20 cells;
   - there is no test;
   - ordinary sampling with the same choice is +0.083, so the start policy's share is uncertain overall.
2. Selection loses most of what generation finds. Coverage at 32 is 238 questions, and the returned answer recovers
   about 54 identities. Your entity-voting baseline is now worth its bounded read, as your order said.
3. The cold band gains little under every route. The pool covers 41 of 181 questions at 32. That is the bottleneck
   the feedback hypothesis targets: generating content absent from the pool.

Questions:

1. A test confirmation of starts@8 + choice, with ordinary@8 + choice as its same-cost comparator, cannot run inside
   experimental/: that folder never takes test rows. It would mean graduating the study into its own experiment
   folder with a review, which is Hana's decision. Would you propose that now, or first read entity voting on tune?
2. Is choice at 32 worth asking? It was not asked: choice_ks [8]. The coverage at 32 is larger.
