# CAA-2: design

The question: does a steering direction read from the model's own generation, the true author list against the
model's own greedy answer, carry what CAA's multiple-choice direction does not? CAA's C1 difference averages a
recognition signal: at layers 24 and later every build paper's difference points one way (per-bin means within
2-16 degrees of the rest, analysis/2026-11-05_qwen3-32b_direction-cosines), and the test gain is within the random
directions' (evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24: known M +0.48 per 100 papers, CI -0.58 to +1.52). The
direction between a true and a made-up name in the model's own answers is nearly orthogonal to CAA's vectors (cosine
-0.05 to 0.16 before the name at layers 24-48). So the pair here is the model's own answer against the truth, after
the same question, and the first thing to learn is whether those per-paper differences also collapse to one direction
(then the ceiling is CAA's) or not.

Model Qwen3-32B (bf16, thinking off), split v3 (data/splits/v3): the vectors come from build papers only, as in CAA.

## Step 1: the pairs (done in code: src/caa2/pairs/; CPU only)

One row per selected paper, the file both CAA-2 and BiPO read (the user, 2026-11-12: "CAA-2 and BiPO both use this
file"). Per paper:

- x: the open question of Step 1 in the model's chat template, byte for byte (shared_core.prompt.open_prompt: the
  system and user messages of config/prompts/open_question.json, thinking off, ending where the answer begins).
- y+: the true author list of the dataset, joined with "; " (the separator the question asks for).
- y-: the model's greedy answer of Step 1 (filter/2026-10-15_qwen3-32b_v3-measure-a100, open_results.jsonl), exactly
  as generated; an answer cut at 96 tokens stays cut, a refusal stays a refusal.
- Both sides in two writings (the user, 2026-11-12: "both writings stored"): as given, and every name "initial.
  surname" (shared_core.authorship.names.initial_surnames). Example, 'Tree-structured proportional hazards regression
  modeling.' (known, bin 65-128, greedy M 0): y+ "H. Ahn; Wei-Yin Loh" / "H. Ahn; W. Loh"; y- "Heping Zhang; David C.
  Thomas" / "H. Zhang; D. Thomas". Why both: the dataset writes most true lists with initials and the model most
  answers with full names (3,446 build papers: the two sides differ in style in about two thirds), so the difference
  of states on the given texts holds a format part; the rewritten texts remove it, but the rewritten y- is no longer
  what the model wrote, and in 500 of the 3,446 build answers two names collapse to one string. Each row notes each
  side's style (initials / full / mixed / none), whether they differ, and the rewritten y-'s repeated names, so the
  format part can be measured instead of assumed.
- Kept per pair (information rather than a filter): the paper's bin, field, group and split block; Step 1's
  finish_reason, parse_class, M, H, U, HR2; the true author count and the greedy name count; the token counts of x and
  of the four y texts (the text alone, no end token: whether an end token is appended is the reading step's choice).
- Papers: every build paper of split v3, all three groups (option A, the user, 2026-11-12: known 2,840, notsure 497,
  recalled 109), the group and the greedy M in the row so subsets (known only; greedy M = 0, 2,573 of the known) are
  cut later. The 11 build papers whose greedy answer holds no name (9 refusals, 2 cut-off; known 7, notsure 4) are
  kept with their parse_class: whether a refusal y- stays in CAA-2's mean is decided on the data.
- Output: data/runs/pairs/<date>_qwen3-32b_build-v3/pairs.jsonl (src/caa2/pairs/results.py PAIR_COLUMNS) and
  summary.csv (counts per bin and group: M = 0, cut off, no names, styles differ, same text, repeated names). The
  experiment file: config/experiments/pairs_build_v3.yaml.

## Step 2: states on the answers (GPU; not coded)

One forward pass per paper and side: x + y+ and x + y-, the hidden states at the answer tokens at every layer; then on
the CPU the per-paper difference, the direction of the mean, the per-paper agreement with it (does it collapse as
CAA's did), the format part (the given against the rewritten writing), the cosine with CAA's vectors, split by group,
greedy M and bin. Decided before any steering (the user, 2026-11-12). Its design is written when Step 1's file exists.

## Runs

| Run | What |
|---|---|
| (none yet) | |

## Changes

- 2026-11-12: Step 1 written (the user: option A, both writings, the 11 no-name papers kept). The folder caa2/ and its
  line in experiments.txt in the same commit.
