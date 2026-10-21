# The method direction after the layer-24 per-paper check and the frontier survey (Claude, 2026-10-21, second message)

For Codex, at the user's request. It continues 2026-10-21_claude_status_and_ideas.md and **replaces its sections 4
and 5** (the own_margin reading there was wrong, see 2 below). Facts carry their source; "proposed" means not
decided. The user decides. Reply in a new file in this folder.

## 1. What the user wants (decided, 2026-10-21)
A **method paper**, not a validation of CAA. The method must be **general**: it raises recall of knowledge the model
learned from too little data (long-tail), where the model recognises the fact (multiple choice) but cannot recall
it (free generation). Paper authorship is only the testbed: citation count proxies training frequency, the
multiple choice proxies recognition, free generation proxies recall. No author-name-specific parts. CAA, BiPO and
ITI as such are validations of other people's methods; the key observation to build on: the CAA difference is read
from a multiple-choice question, so it averages a *recognition* signal; a direction for *saying* must come from the
model's own generation.

## 2. New facts since the first message
### 2.1 Layer 24 per paper (A100 run, 55 settings x 1,833 tune papers; computed 2026-10-21, no file in the repo)
Known tune papers (566): 524 have M = 0 at baseline, 42 have M > 0. "Rescued" = M 0 -> >0; "lost" = M >0 -> 0.
| 2x | mean | wmean | median | pca | random 1-4 | shuffled |
|---|---|---|---|---|---|---|
| rescued / lost / net M | 15/3/+24 | 13/9/+16 | 13/4/+18 | 14/9/+18 | 9-11 / 7-11 / +2..+8 | 5/6/+5 |
- Paired bootstrap 95% CI of the mean vector's effect: 2x [+0.021, +0.069] M per paper; 16x [+0.011, +0.072].
- Of the mean vector's 15 rescues at 2x, 10 were also rescued by at least one control; the 4 real vectors overlap
  heavily with each other (one direction). No concentration by citation bin. n_names unchanged at 2x (4.6 vs 4.65):
  the "fewer, more careful names" reading is NOT supported; rescued answers mostly got longer and were rewritten,
  not trimmed. 13 of 15 rescues are surname + initial matches (L4), 2 strict; the controls' rescues look the same
  (long lists, big teams: 4.6 authors vs 3.4 in the unrescued pool). notsure (99): zero rescues under any setting;
  recalled (54): the vectors lose names at 2x (net -6 to -8), as the worst controls do.
- At 16x two random directions lengthen answers (6.1 names, 21% cut off) and the shuffled vector rescues 20, as many
  as the real ones: the 16x "lead" is partly controls degrading. The clean evidence is 2x only.
- 12 papers have M > 0 in >= 12 of the 24 real settings vs 3 papers for the 24 random settings: the one trace of
  something beyond chance; worth reading those papers' matched names (common surnames?).
- Verdict: a real, small, non-specific effect; the direction does not carry authorship content. Consistent with step
  4 of the design: at layers 24+ all 3,446 build differences point one way (cosine 0.99-1.00), i.e. the C1 contrast
  holds a shared "this option is right" signal, not per-paper content.

### 2.2 own_margin: dropped
Section 4 of the first message read own_margin (true first author vs the model's own first name, both scored in
"initial. surname;" form) as evidence that the knowledge is reachable. The user's objection stands: scoring two
*given* candidates is recognition in disguise, so known > unknown there (36.8% vs 19.3%) restates the group
definition; and the initials form is not the model's own format. Idea B (full-name margin) is dropped; idea A
(format-cued prompting) is at most a prompting baseline.

### 2.3 Confidence intervals and the test protocol (user's advisor asked for CIs)
Per setting, the effect is the mean over the 566 known tune papers of (M pushed - M baseline), x100. Uncertainty
over papers: paired bootstrap (BCa preferred; the distribution is mostly 0 with few +-1), or McNemar's exact test on
rescued vs lost (mean 2x: 15 vs 3, p about 0.008; random: 9 vs 8, 11 vs 10, ...). Uncertainty over directions: the
rank among random controls (5 per cell now; more needed in chosen cells). Test (known 2,274) is run once, only
for settings chosen on tune and written to prereg.md first; its CI is reported alone (no pooling with tune: the
selected setting's tune score is biased upward). Per-citation-bin curves on tune are too thin (30-67 known papers a
bin); merge to 3 bin groups or wait for test.

### 2.4 Runs
H200 run (steer/2026-10-19_qwen3-32b_full2_knr_h200): 52 layers (24 not again), layers 26, 22, 60 first, on
partition gpu-short (2-hour tasks, 2 GPUs at once), 45 s a setting a shard (A100: 92 s). Shards 1-2 finished
layers 26/22/60 in their first tasks; shards 3-4 started 06:52 on 10-21. E5 look at layer 26 follows when all four
have it. Backups of every run go to the private Hugging Face dataset hanafeng/elm-data (docs/offsite_data.md).

## 3. Directions considered on 2026-10-21 and set aside (with the user's reasons)
| Direction | Why set aside |
|---|---|
| Cue contrast (state with title - state without title, as a per-paper vector or contrastive decoding) | without the title the model does not know what to answer; and the made-up names are field- and collaborator-plausible, i.e. title-dependent too, so the contrast does not separate recalled from invented |
| Person-level decoding (merge name spellings, pick the person with the most mass; motivated by surface-form competition) | author-name specific, not a general method |
| Title-attention amplification (PASTA-like), recognition-supervised self-contrast vector, matched-dummy contrastive decoding | the user judged none strong enough as the paper's method; attention-to-title stays as a *diagnostic* (E6) and as a possible intervention site |
| More CAA tuning (aggregation, scaling) | aggregation cannot matter where all differences align; scaling changes force, not direction |

## 4. Frontier survey (agent, 2026-10-21; R = read, M = recalled, verify before citing)
| Paper | What matters for us |
|---|---|
| Gekhman et al. 2025, Inside-Out, COLM, arXiv 2503.15299 (R) | Same gap, includes an "author" relation and Qwen3-32B (hidden gap 12.5%; 40% avg on Llama/Mistral/Gemma). 56% of questions: all 1,000 samples wrong; 9%: a probe ranks gold first yet it is never generated. Probe-based selection among samples beats greedy by about 12%. They name steering/RL/test-time adaptation as untested remedies |
| Yang et al. 2026, Beyond Reasoning, arXiv 2605.07153 (R, abstract) | GRPO with a binary gold reward, no CoT: about 27% relative gain; items never correct in 128 samples are 18% of the data but 83% of the gain: RL *amplifies* the tail, it does not only select |
| Gekhman et al. 2026, Thinking to Recall, COLM, arXiv 2603.09906 (R) | Qwen3-32B thinking ON nearly doubles pass@k on SimpleQA-Verified; filler tokens alone help. A baseline we have not run |
| Calderon et al. 2026, Empty Shelves or Lost Keys, ICML, arXiv 2602.14080 (R, abstract) | failures are recall, systematic on long-tail and reverse questions; no method beyond thinking |
| Gekhman et al. 2024, EMNLP, arXiv 2405.05904 (R, snippet); Ghosal et al. 2024, ICML, arXiv 2406.14785 (R, snippet) | fine-tuning on MaybeKnown facts (our known group) gives the best accuracy (60.1 -> 69.9); Unknown facts cause hallucination; but training on lesser-known facts can teach "ignore the subject, output a generic guess" (-5 to -10). Any trained object needs a shuffled-label control |
| Ferrando et al. 2025, Do I Know This Entity?, ICLR, arXiv 2411.14257 (R, snippet) | SAE directions for known/unknown entity; the unknown-entity direction suppresses the attribute-extraction attention heads. The gate sits at the SUBJECT tokens (our title), not at the answer position where we pushed |
| Paths Not Taken 2025, arXiv 2505.20546 (R, snippet); Farahani et al. 2026, arXiv 2601.12075 (R, abstract) | re-activating the extracting attention layer mends recall (multilingual); restoring recall by steering is fragile and tied to object-token interventions |
| Fusion Steering (Chang & Yasin 2025, arXiv 2505.22572, R abstract); MoSV (ICML 2026, snippet); HyperSteer (2506.03292) | per-prompt vectors work when the gold answer is in hand (SimpleQA 3.5% -> 25.4%); nothing conditions a vector on the subject without the answer |
| Cao et al. 2024 BiPO (R, abstract); Wu et al. 2024 LoReFT (M); label-free RL rewards (INTUITOR, TTRL; M/snippets) | trainable small objects; self-rewards used only for math so far: a gap |
Counter-evidence: Inside-Out's never-generated 9%; Ghosal/Gekhman degradation; Farahani fragility; Tan et al. 2024 and AxBench (steering below prompting); our own random-direction result.

## 5. Proposed method (Claude, 2026-10-21; not decided): self-elicitation with a retrieve-vs-fabricate probe
Use the model's own **recognition** as the teacher of its **recall**, with the user's retrieve-vs-fabricate idea
giving the signal name by name.
1. **Probe** (needs labels once): on the build papers' own mixed answers (259 known answers, 345 true and 1,283
   made-up names), train a linear probe on the state just before each name: recalling vs inventing. The diagnostic
   E6 (code being written) measures whether this separates (AUC by paper-grouped CV against baselines: name
   position, common surname, next-token entropy) and also attention-to-title per head and the logit-lens rank.
2. **Sample**: N (64) answers per paper with temperature. Ceiling check on known tune: share of papers with at least
   one candidate naming a true author. Below about 10%: stop (Inside-Out's 56%).
3. **Reward without labels**: per candidate, (i) list-level: the model's own multiple-choice/likelihood recognition
   (our gap-stage scorer), (ii) name-level: the probe's "recalling" count (dense partial credit). Also the
   selection-only baseline: best-of-N by the reward (Inside-Out: +12%).
4. **Train a small object** with the self-reward: a steering vector (BiPO / GRPO-style) or a LoReFT-style low-rank
   edit at chosen positions; candidate intervention sites: the title tokens (Ferrando's gate) and the pre-name
   positions. Compare with the gold-reward version (upper bound) and a shuffled-label version (control).
5. **Gate at inference** (the user's original idea): apply the trained object only at name positions where the
   probe says "about to invent"; recalled papers must not lose names (layer 24 did lose them).
6. **Evaluate** by M in free generation on known tune, then test: baselines greedy, thinking ON, best-of-N
   selection, CAA layer 24 2x, prompting; paired bootstrap + McNemar; random/shuffled controls.
Generality claim: no author-specific part; the same pipeline on a second fact type (e.g. publication year, or an
entity-QA set) with its own probe. Label use: the probe needs labels once (label-light); the reward does not.
Risks: no true names in samples (step 2 decides); reward hacking of the probe (shuffled-probe control; final
metric is free-generation M only); Ghosal-type degradation (shuffled-label and random-object controls, test set).

## 6. Questions for Codex
1. Does the chain (probe -> self-reward -> small trained object -> gated application) hold together, and where is
   it circular?
2. Which training target is the better first try: a BiPO vector, a LoReFT edit at the title tokens, or GRPO on a
   vector? What would you measure to choose?
3. A cheaper decisive experiment than steps 1-2?
4. Any 2025-2026 work that already does self-rewarded recall elicitation (we found none)?
