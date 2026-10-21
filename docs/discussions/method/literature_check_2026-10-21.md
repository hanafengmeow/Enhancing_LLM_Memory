# Literature check of 2026-10-21: what the papers actually say

An agent read nine papers in full on 2026-10-21 (session c133bf88, agent a31507c15f6767f0f, read from arXiv HTML or
PDF) to check the numbers of that morning's frontier survey. "READ" = seen in the paper text; "NF" = not found in
the text. The full report is in that agent's transcript
(`~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5/subagents/agent-a31507c15f6767f0f.jsonl`).
The earlier survey's claims live in [../codex/design/2026-10-21_claude_method_direction.md](../codex/design/2026-10-21_claude_method_direction.md)
section 4; where this file and that one disagree, this file is right.

## 1. Corrections to the earlier survey

| Earlier claim | What the paper says (READ unless marked) |
|---|---|
| Inside-Out: a hidden gap of 40% applies to us | 40% is the mean over Llama-3-8B (14%), Mistral-7B (48%), Gemma-2-9B (57%). Qwen3-32B: 12.5% on average, measured with 200 samples per question, not 1,000; per relation: spouse +15%, label +16%, manufacturer +14%, **author (P50) +5%**, the smallest. |
| Inside-Out: probe selection beats greedy by 12% | 12.1% is relative: accuracy of the chosen answer 21.2 -> 23.7, i.e. +2.5 points (mean of the three 7-9B models, top-1 of 1,000 samples). "Probe with gold" 32.0, oracle 44.3. |
| Thinking to Recall is COLM 2026 | No venue on arXiv (NF). Qwen3-32B thinking on vs off is only in Figure 1; the text says only that pass@k "nearly doubles" in some cases (e.g. Qwen3-32B on SimpleQA-Verified). |
| Beyond Reasoning: 18% of the data gives 83% of the gain | 83% is in the text: training only on the items never correct in 128 pre-RL samples recovers 83% of the full gain (items with 65+ correct: 31%). "18%" is in the abstract only, computation NF. Full model vs LoRA: NF. No frequency analysis. **SimpleQA (base about 5%) does not improve** (Llama 5.43 -> 4.74). |
| Gekhman 2024: PaLM 2-M, 60.1 -> 69.9 overall | PaLM 2-S. 60.1 -> 69.9 is accuracy on the MaybeKnown test subset (fine-tuned on HighlyKnown vs on MaybeKnown examples); overall 40.5 vs 43.6. Unknown examples hurt at convergence. |
| Ferrando: pushing the "known" direction on unknown entities raises hallucination (with a number) | Only "slightly reduces refusal rates"; no hallucination rate (NF). Nothing on raising recall of known-but-unrecalled facts. |
| Fusion Steering: 3.5% -> 25.4% is a method | The gold answer enters both the per-prompt vector and the objective: an oracle upper bound only. |
| "Fragile" is from Paths Not Taken | It is from Farahani et al. (To Copy or Not to Copy, EMNLP 2026): pushing from copying the context back to using memory works only at the object token, needs strength +30 and spikes perplexity. |

## 2. Numbers worth quoting

1. Inside-Out: probe selection from 1,000 samples beats greedy by +2.5 points (21.2 -> 23.7; 12.1% relative); in 9%
   of questions the probe ranks the gold answer first although 1,000 samples never produced it.
2. Beyond Reasoning: GRPO with a binary judge reward, no chain of thought, gives about 27% average relative gain;
   items never correct in 128 pre-RL samples carry 83% of it; SimpleQA (base about 5%) does not improve. Exact-match
   reward gives much less than a judge (Llama NQ 32.12 vs 46.39).
3. Gekhman 2024: fine-tuning on MaybeKnown examples raises the MaybeKnown subset 60.1 -> 69.9; Unknown examples
   lower accuracy.

## 3. Where these papers stand against our testbed

| Paper | Its setting | Ours | What it means for us |
|---|---|---|---|
| Inside-Out | one entity per answer; 7-9B models; Qwen3-32B with 200 samples | a list of names; Qwen3-32B greedy | the relation closest to ours has the smallest hidden gap on our model (+5%): little may be hidden for selection to find |
| Beyond Reasoning | gold reward by an LLM judge; whole model or unknown; 7B | no gold reward in training | RL can turn rarely sampled facts into answers, but not at a 5% base rate; our known tune papers: 7.4% name at least one true author greedily (A100 run) |
| Gekhman 2024, Ghosal 2024 | supervised fine-tuning | a small trained module | train only on items where the model sometimes gets it right; training on items it never gets right teaches it to ignore the subject (Ghosal: 5-10 points lost) |
| Ferrando 2025, Farahani 2026 | SAE latents and steering on 2B-9B models | steering at the answer positions (v3) | recall is movable only at the entity or object token, not everywhere: our v3 pushes were at the last prompt token and the generated tokens |

## 4. The search for "self-generated reward for factual recall"

Eight query groups (self-generated reward, self-verification RL, steering vector + GRPO, label-free reward from an
internal probe, and others). The agent found no 2025-2026 paper that trains a vector or adapter with the model's own
recognition or probe as the reward for factual recall. The closest three:

| Paper | What it does | How it differs |
|---|---|---|
| Sinii et al. 2025 (EMNLP, arXiv 2505.18706) | one bias vector per layer trained by RL; matches full RL on math (Qwen2.5-7B 24.2 -> 36.4 vs 37.1) | external verifiable reward; math |
| Prasad et al. 2026, Features as Rewards (arXiv 2602.10067) | probes on the frozen model's residual stream as the RL reward | probe labels from Gemini; reduces hallucination; no recall gain measured |
| Li et al., KLCF (arXiv 2509.23765) | recall reward = coverage of a checklist sampled from the base model | claims checked against Wikipedia; long-form text |

Caveat (assistant, 2026-10-21; existence and abstracts checked by web search, full texts not read): the search
did not surface older work on training a model with its own judgement of its factuality, which is close to our
proposal and must be read in full before any novelty claim: Tian et al. 2023, "Fine-tuning Language Models for Factuality" (arXiv 2311.08401); Zhang et al. 2024,
"Self-Alignment for Factuality" (arXiv 2402.09267); Li et al. 2023, "Benchmarking and Improving Generator-Validator
Consistency of Language Models" (arXiv 2310.01846); Song et al. 2024, "Mind the Gap: Examining the Self-Improvement
Capabilities of LLMs" (arXiv 2412.02674). How [method.md](method.md) differs from them is in its section 6.
