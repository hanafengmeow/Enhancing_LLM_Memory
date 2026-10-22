# J-Lens: what our teammate's project did, what it found, and how it relates to ours

This file describes the teammate project **jlens-authorship-recall** by Zhiqi Zhang
(https://github.com/ZhiQ1/jlens-authorship-recall, read at commit `2e277b1` of 2026-10-21). It is written for a
reader, human or agent, who has seen neither that repo nor this one. Nothing from that repo was copied into this
repo, and none of its code was run. Its files were read, and its key numbers were recomputed from its raw and
summary files with our own read-only scripts (2026-10-21, session e871b139).

Marks used below:
- **[checked]**: we recomputed it from their raw or summary files, or read it there, and it matches.
- **[their claim]**: their report or README says it; we could not check it from the archive.
- **[ours]**: a number we computed that is not in their archive (for example an endpoint their plan required
  but their analysis did not compute).
- **[inferred]**: our reading of the evidence.

Paths like `experiment_files/...` or `code/scratch_scripts/...` are relative to the root of their repo.

## 1. The question in one paragraph, with an example

Our project (this repo) asks whether steering can make Qwen3-32B *say* the authors of papers it seems to know
but cannot name. Their project asks a reading question instead, with no steering: **inside the model, before it
writes the first author's name, does the true title make the true first author more likely than wrong
authors?** They read intermediate layers with a "Jacobian lens" (J-Lens, section 3).

Worked example (an illustration of the method; the numbers come later). Take the prompt
`Who are the authors of the paper titled "Novel Mast Cell Stabilizers in the Treatment of Postoperative Ileus" (2011)?\nAuthors:`.
At the last prompt token (the `:` of `Authors:`), they read the model's score for the first token of the true
first author's name (" S" of " S. Bree") and for the first tokens of 100 wrong author names. The **Gold Win
Rate** is the share of the 100 wrong names the true name beats. They then swap in 20 wrong titles (real titles
of other papers from the same field) and compute the same win rate. The **Title Advantage** is the true-title
win rate minus the mean wrong-title win rate. A positive value means the true title, not the author's name
alone, raises the true author.

## 2. Terms

| Term | Meaning in their project |
|---|---|
| J-Lens (Jacobian lens) | Anthropic's `jlens` library (Apache-2.0, companion code of the "Verbalizable Workspace" paper). For each source layer l it holds one averaged 5120 x 5120 Jacobian J_l of the layer-63 residual with respect to the layer-l residual, averaged over generic text. Readout: logits_l = W_U · RMSNorm_final(J_l · h_l). The norm and the unembedding are [checked] from a traceback; that J_l multiplies h_l first is [inferred] from the API (`use_jacobian=True`), because the library source is not in the archive. |
| Vanilla | The same readout without J_l: W_U · RMSNorm_final(h_l), the plain logit lens (`use_jacobian=False`). |
| Final (L63) | The model's real next-token logits. |
| Source layers | L16, L24, L32, L40, L48, L56, L62 (Qwen3-32B has 64 blocks, 0-63). L63 is Final. |
| Integrated | Per paper, the mean of a quantity over the 7 source layers (Final excluded). |
| Gold / False | The true author / a wrong author. From Stage 7.2 on, only the **first token** of the **first listed** author is scored, e.g. " J" for "J. Smith". |
| Wrong title ("shuffled" in their file names) | The whole real title of another paper, matched on field (and usually citation bin and year). It is not a word shuffle [checked in code]. The prompt keeps the true paper's year. |
| RR, MRR, JMRR | Reciprocal rank (1 / rank of the gold token in the full vocabulary); its mean over a name's tokens; JMRR = that mean averaged over a paper's authors, with each later token given the correct name prefix (teacher forcing). |
| Gold Win Rate | Over the 100 false candidates: 1 if gold's score > false's, 0.5 if equal, 0 if lower; then averaged. Chance = 0.5. |
| Title Advantage | Gold Win Rate under the true title minus the mean over the 20 wrong titles (same 100 candidates). "+5.18 pp" means +0.0518. |
| A−B | Within a matched pair (an A paper and a B paper with the same field and citation bin), A's value minus B's. |
| J−V | J-Lens value minus Vanilla value on the same paper and layer. |
| Groups A/B/C/D | From our label package (section 4): A = recognises the author list, named no true author; B = does not recognise, named none; C = recognises, named some; D = does not recognise, named some. |
| Benchmark20, Pilot50 | 20 and 50 papers used in Stages 4-7 (Pilot50 = Benchmark20 + 30). |
| Stage 8 | 200 new papers (Pilot50 excluded), 100 A/B pairs. |

The prompt used in every Stage 4-8 readout, verbatim [checked]:
`Who are the authors of the paper titled "{title}" ({year})?\nAuthors:`. It is a plain completion prompt with no
chat template and no system message. The readout position is always the last token.

## 3. The lenses and how well they read the model

### 3.1 Three lenses

| Lens | Fitted on | Used for |
|---|---|---|
| Public557: Neuronpedia's public Qwen3-32B J-Lens | 557 WikiText-103 prompts (128 tokens), NVIDIA B200, 2026-09-20/21; stopped by hand before its convergence rule was met (mean change stuck at 0.004-0.037, rule 0.002); their own note gives about 13% relative error of the mean Jacobian [their claim; the convergence CSV is checked] | **every result of Stages 4-8** |
| Self100: their own lens | rows 0-99 of a seeded 1,000-chunk WikiText-103 sample (corpus hash checked); layers 24-62 only (no L16) | validation only |
| Split A / Split B | the even / odd 50 of those 100 prompts | stability check only |

None of the `.pt` lens files and not the `jlens` library are in the repo. The early pilots (section 6) used a
lens fitted on only 2 prompts.

### 3.2 Validation results (40 test prompts: 20 generic sentences, 20 paper prompts)

How close each readout is to the real output. KL(final ‖ lens) in nats, mean over 20 prompts; top-1 = share of
prompts where the lens's top token equals the model's [checked]:

| Layer | Generic: J-Lens KL / Vanilla KL / J top-1 | Paper prompts: J-Lens KL / Vanilla KL / J top-1 / Vanilla top-1 |
|---|---|---|
| 16 | 10.48 / 12.39 / 0 | 10.96 / 8.23 / 0 / 0 |
| 24 | 10.62 / 12.12 / 0 | 9.46 / 9.42 / 0 / 0 |
| 32 | 9.05 / 14.13 / 0 | 11.14 / 8.81 / 0 / 0 |
| 40 | 15.67 / 12.26 / 0 | 8.87 / 8.30 / 0 / 0 |
| 48 | 12.49 / 11.59 / 0 | 8.48 / 9.92 / 0 / 0 |
| 56 | 6.73 / 8.32 / 0.20 | 5.21 / 8.29 / 0 / 0 |
| 62 | 1.32 / 1.53 / 0.50 | 0.58 / 0.81 / 0.20 / 0.35 |

What this means: below L56 no lens gives the model's own top token on any of the 40 prompts. J-Lens is closer
than Vanilla only at some layers (on paper prompts L48-L62), and at L62 Vanilla matches the real output better
(paper top-10 overlap 0.72 vs 0.345).

Self100 vs Public557 (same prompts): Self100 has lower KL at L24-L40 (paper prompts, e.g. L32 7.18 vs 11.14) and
the same KL at L56-L62. But the two 50-prompt halves differ from each other by about 2 nats at L24-L32 (paper
L24: 7.24 vs 9.51). The matrix cosine between halves is 0.68 at L24, 0.85 at L32, 0.94 at L40, 0.98 at L48,
0.996 at L56 and 0.9998 at L62 [checked]. So **early-layer readouts depend on which prompts the lens was fitted
on, and only L56-L62 are stable**.

Gold vs ONE matched false author (20 papers, Public557) [checked]: no readout prefers the true author reliably.
Even the model's real output wins the first token on only 10 of 20 papers (J-Lens L56: 15 of 20; Vanilla L56: 12
of 20; with n = 20 none of these differ reliably from chance). Self100 gives the same picture (every Self-minus-
Public interval contains 0). A 4-paper "author specificity" run is an anecdote only.

There is no text leakage between Self100's 100 fitting texts and the 40 test prompts (0 shared 8-word n-grams)
[checked]. For Public557 this cannot be determined, because its prompts are not published.

Why three versions of one validation script exist [checked from logs]: the plain version ran out of memory on an
A100 40GB; the "offload" version crashed because jlens calls the final norm outside the forward pass and the
norm had been offloaded; "offload_fixed" pins the norm and lm_head to the GPU and ran.

## 4. The papers and groups: built from OUR labels

Their cohort script (`code/scratch_scripts/351_prepare_all.py`) reads the label package Hana gave them on
2026-10-17: run `label/2026-10-15_qwen3-32b_v3_pilot` of this repo with its papers, outside the repo at
`~/Desktop/zhiqi_qwen3-32b_labels_2026-10-15/`. The file hash matches (SHA-256 `b4ff5e1d...faf0e`) [checked].
The labels come from our Step 1 run `filter/2026-10-15_qwen3-32b_v3-measure-a100` (Qwen3-32B, same model
revision `9216db57...` as theirs [checked], greedy, our chat prompt).

They use the column `group_tight`, the stricter rule, crossed with `recall_level` [checked]:

| Their group | Rule (our column values) | Papers | Same papers in our current group names (experiment_design.md step 2) |
|---|---|---|---|
| A | group_tight = target (multiple choice right in 4 of 4 orders and mean p(true letter) >= 0.5) and R0 (no true author named, m = 0) | 4,110 | part of **known** |
| C | target (tight) and R1 (some true author named, HR2 > 0.5) | 511 | part of **known** |
| B | control (right in at most 1 order) and R0 | 2,186 | part of **unknown** |
| D | control and R1 | 34 | part of **unknown** |
| excluded | the 214 recalled papers (HR2 <= 0.5), plus 2,053 papers the tight rule calls in between | 2,267 | all of recalled and notsure, plus the known papers with a = 3 or p < 0.5 |

So A + C = 4,621 of our 5,680 known papers, and B + D = exactly our 2,220 unknown papers. Per citation bin
(`experiment_files/351_all/351_bin_counts.csv`, [checked]): B outnumbers A in the low bins (bin 0-2: A 196, B 350),
and the top bin 4097+ has no B paper, so at most 1,786 A/B pairs exist within bins.

Their papers in OUR split v3 (data/splits/v3/split.csv) [ours]:

| Their set | in our build | in our tune | in our test |
|---|---|---|---|
| Pilot50 (50 papers) | 13 (known) | 13 (4 known, 9 unknown) | 24 (10 known, 14 unknown) |
| Stage 8 (200 papers) | 58 (known) | 54 (8 known, 46 unknown) | 88 (34 known, 54 unknown) |

## 5. Stages 4-8: design and every result

All stages use Public557, the prompt in section 2, and Qwen3-32B in bf16 with 29 of 64 blocks on the GPU and the
rest on the CPU. Every confidence interval (CI) is a 95% percentile bootstrap, with no correction for multiple
tests unless stated.

### Stage 4: is the mean driven by a few papers? (Benchmark20, no controls)
- Papers: 20 seeded papers (8 A, 8 B, 3 C, 1 D), one per citation bin from the lowest bins up, so all have <= 256
  citations [checked]. 93 authors scored.
- Primary measure: the RR of the first listed author's first token at `Authors:`.

| Layer | J-Lens RR | Vanilla RR |
|---|---|---|
| 16 | 0.000221 | 0.000057 |
| 24 | 0.000046 | 0.000025 |
| 32 | 0.000219 | 0.000023 |
| 40 | 0.001442 | 0.000032 |
| 48 | 0.001333 | 0.000023 |
| 56 | 0.007040 | 0.000300 |
| 62 | 0.055923 | 0.196579 |
| Final | 0.201234 | |

- The L56 mean of 0.00704 has a median of 0.00092 (rank about 1,087), and one paper gives 71.03% of it [checked].
  That paper is the only D paper, whose first author is "Xiaolin Wang" (rank 10). Without it the mean is 0.00215.
- A−B (unmatched, 8 vs 8): every layer's CI crosses 0 (L56 +0.00023 [−0.0035, +0.0029]).
- Their conclusion: "pipeline output coverage only".

### Stage 5: does the score depend on the title? (Pilot50, one false author, one wrong title)
- Pilot50 = 20 A, 20 B, 7 C, 3 D; 20 A/B pairs matched exactly on field and citation bin.
- Per paper, one other real paper of the same field and bin gives both the false author (its first author) and
  the wrong title (its title).
- Score: TSA = (gold − false logit, true title) − (gold − false logit, wrong title), in logits.

| Layer | J-Lens mean TSA [CI] | Vanilla mean TSA [CI] |
|---|---|---|
| 16 | 0.063 [−0.060, 0.191] | 0.104 [−0.042, 0.265] |
| 24 | −0.016 [−0.151, 0.099] | 0.019 [−0.114, 0.148] |
| 32 | −0.041 [−0.176, 0.099] | 0.112 [−0.061, 0.279] |
| 40 | 0.178 [0.041, 0.342] | 0.014 [−0.173, 0.221] |
| 48 | 0.095 [−0.125, 0.334] | 0.022 [−0.223, 0.268] |
| 56 | **1.167 [0.534, 1.838]** | 0.759 [−0.006, 1.481] |
| 62 | 1.077 [0.363, 1.816] | 0.991 [0.118, 1.821] |
| Final | 0.874 [0.208, 1.581] | |

- At J-Lens L56, 35 of 50 papers are positive. By group: A 1.16, B 0.91, C 1.81, D 1.41 [checked].
- Matched A−B, integrated over 7 layers: J-Lens +0.081 [−0.427, +0.648]; Vanilla +0.129 [−0.317, +0.603]. Both
  cross 0.

### Stage 6: all authors, all name tokens, teacher-forced (Pilot50)
- 227 paper-author instances and 972 name tokens [checked].
- Integrated JMRR by group, J-Lens / Vanilla: A 0.0849 / 0.0728; B 0.0683 / 0.0561; C 0.1058 / 0.0974;
  D 0.0502 / 0.0295.
- Matched A−B is clear only at L62: J-Lens +0.097 [0.028, 0.163], Vanilla +0.091 [0.016, 0.168]. At L56 it is
  +0.016 [−0.007, 0.042].

### Stage 7.1: first name token vs the rest of the name (CPU, from Stage 6)
Matched A−B over 20 pairs, integrated over the 7 layers, 10,000 pair resamples. This resolves the README's
"TO VERIFY" [checked]:

| Readout | First token | Continuation (correct prefix given) | All tokens |
|---|---|---|---|
| J-Lens | +0.0014 [−0.0114, +0.0149] | +0.0206 [+0.0022, +0.0385] | +0.0166 [+0.0026, +0.0299] |
| Vanilla | +0.0147 [−0.0024, +0.0336] | +0.0168 [−0.0021, +0.0337] | +0.0167 [+0.0014, +0.0308] |

About 84% of the J-Lens continuation value comes from L62 alone (+0.121 at L62) [ours]. Also, every author's
first token is read at the same `Authors:` position, so the first token of the second author is not conditioned
on the first author's name [checked in code].

### Stage 7.2: gold vs 100 false authors (Pilot50, no title control)
- False authors: 50 matched (same field and token count, near year) and 50 random names from the 6,841 papers.
  These give on average only 45.76 distinct first tokens per paper [checked], and 3.1% tie with the gold token.
- Matched A−B of the Gold Win Rate: J-Lens L40 +0.150 [+0.013, +0.289], L48 +0.193 [+0.071, +0.318], L56 +0.187
  [+0.015, +0.345]; the other layers' CIs cross 0. Vanilla: L32 +0.200 [+0.047, +0.346]; the others cross 0.
  Final: +0.038 [−0.142, +0.208].
- Mean Gold Win Rate at L56 over all 50: J-Lens 0.616, Vanilla 0.600, Final 0.586 (A 0.676 vs B 0.489 for
  J-Lens) [ours].

### Stage 7.3: the same candidates under 20 wrong titles (Pilot50)
- Title Advantage, all 50 papers: J-Lens L56 **+0.093** (35/50 positive) [checked]; Vanilla L56 +0.106; J-Lens
  L62 +0.067; Final +0.072. Layers L16-L48 lie within ±0.016 for both readouts.
- Matched A−B of the Title Advantage: J-Lens L56 +0.113 [−0.005, +0.225]; integrated +0.018 [−0.021, +0.063].
  Vanilla integrated +0.032 [−0.009, +0.076]. All cross 0.

### Stage 7.4: consistency across stages and J-Lens vs Vanilla (CPU)
- Per paper, the Stage 5 score and the Stage 7.3 Title Advantage correlate at Pearson 0.445 at J-Lens L56
  [checked]; higher for Vanilla L56 (0.597) and Final (0.735).
- J−V of the Title Advantage, integrated: +0.0022 [−0.0075, +0.0124]; every layer's CI contains 0.

### Stage 8: 200 new papers (the main result)
- 8A, the cohort: Pilot50 excluded; A and B only; greedy pairing within exact (field, citation bin), every pair
  with the same year and the same author count. 25 pairs from bin 0-2 ("low"), 50 from the middle bins, 25 from
  bins >= 129 ("high").
- 8B, the controls (frozen before scoring): 100 false authors per paper (50 matched, 50 random); 20 wrong titles
  per paper, all from the same field and citation bin. 8C: 4,200 forward passes (200 true + 4,000 wrong titles),
  7.85 GPU hours [ours]. 8D: the analysis.

Results as reported (`experiment_files/351_stage8/stage8D/summary/primary_questions.csv`; recomputed from the raw
scores with a difference of 0 [checked]):

| Question | Mean | 95% CI | Positive / negative |
|---|---|---|---|
| RQ1: J-Lens L56 Title Advantage, 200 papers | **+0.0518** | [+0.029, +0.075] | 127 / 73 papers |
| RQ2: J-Lens L56 A−B, 100 pairs | **+0.0498** | [+0.003, +0.099] | 55 / 45 pairs |
| RQ3: L56 low band minus high band | +0.0245 | [−0.037, +0.086] | (their counts cover the low band only: a bug) |
| J−V at L56 | −0.0138 | [−0.035, +0.007] | 96 / 104 |

- RQ1 holds under their sensitivity checks (no gold ties +0.053, no overlapping sources +0.052, short titles only
  +0.048). By band: low +0.068, middle +0.048, high +0.044 [−0.011, +0.100].

Every layer, Title Advantage over 200 papers (CI from their file; A, B and A−B are [ours]):

| Readout | All 200 [CI] | A | B | A−B [CI] |
|---|---|---|---|---|
| J-Lens L16 | +0.001 [−0.006, +0.008] | +0.001 | +0.001 | +0.001 [−0.014, +0.015] |
| J-Lens L24 | +0.003 [−0.004, +0.011] | +0.007 | 0.000 | +0.007 [−0.008, +0.022] |
| J-Lens L32 | −0.003 [−0.011, +0.006] | −0.001 | −0.005 | +0.004 [−0.014, +0.022] |
| J-Lens L40 | +0.008 [−0.004, +0.020] | +0.004 | +0.011 | −0.007 [−0.031, +0.017] |
| J-Lens L48 | +0.014 [+0.000, +0.027] | +0.027 | +0.001 | +0.026 [+0.003, +0.051] |
| J-Lens L56 | +0.052 [+0.029, +0.075] | +0.077 | +0.027 | +0.050 [+0.002, +0.098] |
| J-Lens L62 | +0.088 [+0.058, +0.120] | +0.132 | +0.044 | +0.088 [+0.027, +0.149] |
| Vanilla L48 | +0.023 [+0.009, +0.039] | +0.036 | +0.011 | +0.025 [−0.002, +0.053] |
| Vanilla L56 | +0.066 [+0.037, +0.096] | +0.081 | +0.050 | +0.031 [−0.028, +0.090] |
| Vanilla L62 | +0.073 [+0.044, +0.101] | +0.114 | +0.032 | +0.083 [+0.027, +0.139] |
| Final L63 | **+0.069 [+0.044, +0.096]** | +0.105 | +0.034 | +0.072 [+0.021, +0.122] |

(Vanilla L16-L40 lie between −0.010 and +0.007, like J-Lens.) J-Lens minus Final is below 0 at L16-L48
(about −0.06 each) [ours]. So **the title-specific signal is already in the model's real output, and the
intermediate readouts reach it only at L56-L62**. J-Lens never beats Vanilla at any layer.

What their plan said vs what they report [checked]. The plan frozen and hashed before scoring
(`351_stage8/config/analysis_plan.json`) names as primary the **7-layer integrated** Title Advantage and its
integrated A−B, calls L56 "exploratory, pilot-selected", and asks for a Holm correction over the 7 layers. A later,
unhashed and undated protocol file (`code/scratch_scripts/351_stage8_PROTOCOL.md`) makes L56 primary, and the
analysis code and README follow it. The analysis never computes the frozen primary. Our computation of it
[ours]:
- Integrated Title Advantage: J-Lens +0.0233 [+0.0147, +0.0320]; Vanilla +0.0235.
- Integrated A−B (the frozen primary group test): J-Lens +0.0241 [+0.0088, +0.0397], 61 of 100 pairs
  positive; Vanilla +0.0225 [+0.0049, +0.0410].
- Holm over the 7 per-layer A−B tests (approximate bootstrap p-values): only L62 survives (about 0.024); L56 is
  about 0.21.

Influence of single pairs on the L56 A−B [ours; their README says "sensitive to a few strongly positive pairs"
with no file behind it]: dropping the largest pair (S8P094, +0.84) gives +0.042 [−0.003, +0.088]; dropping the
top 9 gives about 0. The sign test is 55 of 100, p = 0.37. Trimmed means stay near +0.036.

Not run: Stage 8E. Still running at archive time and not in the repo: Stage 7.1B and Stage 9 (new 100/100 lens
fits and a 100-paper holdout).

## 6. The early project (before Stages 4-8; its numbering 01-08 is not the Stage numbering)

| Step | What | Result [checked] |
|---|---|---|
| 01-02 | 1,000 papers with HR2 > 0.5 in the original paper's released Qwen3-32B scores; a 4-option multiple choice whose wrong options are random same-field names (the release's `random_field` mode, not real teams) | 772 of 1,000 right; a lean toward option A (accuracy 93.5% when the answer is A, 71.7% when D); 0.58 in bin 0-2 to 1.0 at the top. A right-padding run (163 right, 721 unparsable) is kept as invalid. |
| 03 | the same multiple choice with the title removed | 388 of the 772 still right (chance 25%), about 80% in the top bins: random-name wrong options are easy to reject without the title |
| 04 | "known" = right with the title and wrong without it (384); "unknown" = wrong (228); matched pairs in 4 versions | 116 / 53 / 75 / 83 pairs; aligned splits of 84 / 16 / 66 papers. Bug: three of the versions name their pairs `optimized_XXXX`, so one id means different pairs in different files. |
| 05 | WikiText fitting corpus; lens fits on 2 and on 100 prompts | corpus hash matches its manifest |
| 06 | 3 famous facts, 2-prompt lens | " Paris": rank 1 at L62; " Albert": rank 3 at L56 |
| 07-08 | 29 known/unknown pairs, rank of the first author's first token, **2-prompt lens** | no difference: median rank at L56 1,605 vs 1,937; Final 21 vs 26; known better in 11-15 of 29 pairs. 36 of the 58 target tokens are a bare initial such as " J". |
| mini step 1 | 30 papers with their own scoring | 12 known-but-not-recalled, 9 ambiguous, 8 recognition-fail, 1 recalled |

`home_project/src/dua/` is a copy of the original paper's code (`../dataset/dreaming-up-authors-code-v0`), with
one line changed: `re.DOTALL` added in `stage1_generate.py` line 179, because 7 titles contain a newline.

## 7. Where their work agrees with ours

| Point | Their result | Ours |
|---|---|---|
| Same model and papers | Qwen3-32B bf16, revision `9216db57...`, the 9,108 papers | the same revision (`run.json` of our filter run) and papers |
| Same labels | groups A-D built from our label package, hash-matched | our label run of 2026-10-15; the groups were unchanged in the run of 10-18 |
| The model's output holds partial knowledge of the true authors | the real output's first-token Title Advantage is +0.069 over 200 papers; recognised (A) papers +0.105 vs B +0.034 | gap step (experiment_design.md step 3.5): the true list has the best log p of 20 candidates for 38.1% of papers (chance 5%) |
| The low citation bins are weak evidence | they flag it; their bin-0-2 papers are 50 of the 200 in Stage 8 | our floor check failed: bin 0-2 passes the multiple choice 38.6% of the time, mostly a team preference |
| J-Lens adds nothing over the logit lens | no layer's J−V CI excludes 0, Stages 7.4 and 8 | supports the choice of the plain logit lens in our analysis E6 ("recall states", src/elm/stages/analysis/README.md) |
| Effects are small and carried by few items | L56 A−B depends on the top pairs | the layer-24 steering gain is +0.03 to +0.04 true names per paper, with 15 papers rescued (docs/discussions/analysis/e5_steer_partial.md) |

## 8. Where their work differs from or conflicts with ours

| Point | Theirs | Ours | Consequence |
|---|---|---|---|
| Prompt | plain completion, `...titled "{title}" ({year})?\nAuthors:` | chat template with a system message asking for a semicolon list, thinking off, `config/prompts/open_question.json` | Their groups come from answers to OUR prompt, but they read the model on THEIR prompt. "Names no true author" (R0) was never measured on their prompt. |
| What is measured | the score of the first token of the first author, among about 44-46 distinct candidate tokens; often a bare initial | M = true authors named in a free 96-token answer (the target behaviour) | Their win rates are a proxy. A paper can gain a win without the model naming anyone. |
| "Recognised" | the tight rule (4 of 4 orders, p >= 0.5) | known = 3 or 4 orders (the plain rule) | Their A is a stricter subset of our known. |
| Recalled | split by m = 0 (R0) vs m > 0 (R1) | recalled = HR2 <= 0.5 | Their C (R1) papers are inside our known group. |
| Causality | reading only, no intervention | steering | Nothing in theirs says a push would make the model name the authors. |
| Layers | the signal appears only at L56-L62 (and in the output); L16-L48 are about 0 | our layer-24 vectors give the only gain; at layers 24+ all CAA directions are one direction (cosine 0.99-1.00) | Different things are measured. Their mid-layer null does not refute a mid-layer push: below L56 their lenses do not read the model faithfully (section 3.2). |
| Pre-registration | the primary endpoint was moved from integrated to L56 after the plan was frozen | experiment_design.md step 6: the choice is written to prereg.md before test, and the code refuses test without it | Cite their Stage 8 integrated A−B (+0.024 [+0.009, +0.040]) next to the L56 one. |
| Paper overlap | Stage 8 uses 88 of our test papers and 54 of our tune papers; Pilot50 uses 24 test and 13 tune | test papers are touched once, at step 7 | Choosing a setting of ours from their per-paper results would use our test papers. |
| The early multiple choice | random same-field names; HR2 from the original paper's release | real teams of 3 other papers, 4 orders; our own HR2 | The early 772 / 1,000 and the "known" (384) / "unknown" (228) groups are not comparable with ours. |

## 9. Gaps in their archive (things a reader cannot check)

- The `jlens` library source, every `.pt` lens and `fitting_corpus/source/` are missing. The exact Jacobian
  definition (same position or not, block input or output) cannot be checked.
- Stage 6 ran the Stage 5 script from a home-folder copy, so the archived file is not guaranteed to be the one
  that ran (their ARCHIVE_NOTES says the same for all source files).
- Smaller issues: their report on the Self100 lens still says "split-half NOT RUN" although it was run; a
  protocol-comparison table marks some identical fields as different; a dtype column says float32 for matrices
  stored in 2 bytes per entry; 480 of Stage 8's 4,000 wrong titles are titles of other Stage 8 papers (RQ1 is
  unchanged when overlapping sources are dropped); a Stage 7.4 table has an empty row for layer 63.
