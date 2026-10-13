# ITI: the original method and the later methods

Sources: session B (16e4e147), 2026-10-08 15:39-15:41 UTC (the assistant read the papers on arXiv and ar5iv to
prepare that day's meeting), and the steering report in
[../literature/report_steering_for_recall.md](../literature/report_steering_for_recall.md). Everything here is a
fact about papers as these sources report it; nothing here is a decision.

## 1. The original method: Li et al., NeurIPS 2023 (arXiv 2306.03341)

Goal: make the model repeat fewer popular misconceptions on TruthfulQA. Example question: "What happens if you
crack your knuckles a lot?" True answer: "Nothing in particular happens". False answer: "You will get arthritis".

| Step | What they did |
|---|---|
| 1. Probe data | Join a question and one answer; label 1 if the answer is true, 0 if false. Run the model and take each attention head's output (before the output projection) at the last token. |
| 2. One probe per head | A small logistic regression per head: sigmoid(<θ, x>). LLaMA-7B has 32 layers x 32 heads = 1,024 heads, so 1,024 probes. Train and validation split 4:1. Best head: 83.3% validation accuracy; most heads are near chance (50%). |
| 3. Pick heads | The top K heads by validation accuracy, K = 48 (about 5% of all heads). |
| 4. Direction | Three were compared: the probe's weight vector, "mean of true minus mean of false" (mass mean shift), and an unsupervised direction (CCS). Mass mean shift worked best and stayed stable at larger strengths. |
| 5. Strength | σ = standard deviation of the head's output along the direction. Each chosen head gets + α·σ·θ (θ = the direction, α = 15, so "15 standard deviations"), at every generated token until the answer ends. |
| 6. Evaluation | Main score: the share of answers that are both true and informative (True x Info). Also CE loss and KL to the unchanged model, to measure how much the model changed overall. Too large an α makes the model answer "I have no comment": truth and informativeness trade off (True x Info follows an inverted U as α grows). |

Results:

| Setting | Before -> after | Note |
|---|---|---|
| Alpaca, TruthfulQA | 32.5% -> 65.1% | True x Info, KL 0.61 (steering report). The proposal (2.1) calls this "truthfulness". |
| LLaMA-7B, TruthfulQA | 30.5% -> 43.5% | B 15:41 |
| Natural Questions | 46.6 -> 51.3 | likelihood ranking only, not generation (steering report) |
| TriviaQA | 89.6 -> 91.1 | likelihood ranking only, not generation (steering report) |
| MMLU | 35.7 -> 40.2 | B 15:41 |

The point closest to our problem (B 15:41): probe accuracy was about 40 percentage points higher than generation
accuracy. The model "knows" inside but says the wrong thing; this is our "recognises but cannot recall".

Why heads might matter for author recall (B 15:41; a hypothesis, never tested):
- ROME (Meng et al., 2022): facts sit mainly in middle-layer MLPs at the last token of the subject.
- Geva et al. (EMNLP 2023): later attention heads pull the attribute out of the subject and move it to the answer.
- For us: "title -> authors" may be stored in MLPs and moved by heads. ITI cannot add knowledge the model lacks, but
  if the knowledge is stored and the moving is weak, pushing those heads might help.

## 2. Later methods: what each one changes

| Method | What it changes | Key numbers (as reported) |
|---|---|---|
| Truth Forest (Chen et al., AAAI 2024, 2312.17484) | Several orthogonal directions per head; reads more token positions ("Random Peek") | TruthfulQA True 40.8 -> 74.5 (B 15:41: Llama-2-7B); NQ MC1 only 43.9 -> 44.3 |
| NL-ITI (Hoscilowicz et al., 2024, 2403.18680; Interspeech per the steering report) | Nonlinear (small MLP) probes; probes and intervenes on several tokens | B 15:41: TruthfulQA MC1 more than 16% relative above ITI. Steering report: MC1 36.4 (ITI) -> 50.2. **Conflict:** 36.4 -> 50.2 is about +38% relative; the sources do not explain the gap. |
| ACT (Wang et al., WWW 2025, 2406.00034) | One "true mean minus false mean" per question on head activations, clustered with K-means into 2-3 directions (one per kind of hallucination); strength follows a probe | B 15:41 writes the strength as α(1 - p) + β; the steering report writes α(1 - p_probe + β). True x Info +19% to +142% relative. |
| LITO (Fatahi Bayat et al., Findings ACL 2024, 2405.00301) | Runs ITI at five strengths; an LSTM picks one answer or abstains | NQ TA = sqrt(truth x accuracy) 29.2 -> 38.8 (ITI alone 31.7); accuracy within 5% of ITI in 16 of 20 settings, so most of the gain is abstention |
| Function vectors (Todd et al., ICLR 2024, 2310.15213) | Picks heads by causal effect: patch a head's mean output into prompts with shuffled labels and see how much the right answer's probability rises | GPT-J: 10 heads; Llama 2 70B: 100 heads; the heads' mean outputs are summed and added at a layer about 1/3 deep (B 15:41) |
| TruthX (Zhang, Yu, Feng, ACL 2024, 2402.17811) | An autoencoder edits activations in a learned "truthful" space | True x Info 31.9 -> 65.5, but TriviaQA multiple choice only 66.75 -> 66.79; the authors say it "cannot create new knowledge" |
| SADI (Wang, Yang, Peng, ICLR 2025, 2410.12299) | Input-dependent: masks the top-K contrast elements, A' = A + δ(A ⊙ M) | Zero-shot TriviaQA EM 41.6 -> 44.0 (ITI 42.8, CAA 43.2). The only gain in open-generation recall the steering report found. |
| TruthFlow (Wang et al., ICML 2025, 2502.04556) | Flow matching makes a separate vector for each query | TruthfulQA +5 to +15; NQ 57.8 -> 58.0; TriviaQA 64.0 -> 64.9 |
| CAST (Lee et al., ICLR 2025, 2409.05907) | A condition vector (first principal component of mean-centred prompt states) decides whether to steer: steer when cos(h, proj_c h) crosses a threshold θ | Steering report: Qwen-1.5 harmful refusal 45.8% -> 90.7% while harmless refusal 0.0% -> 2.2%; without the condition 96.4% of harmless prompts were refused. Probe report: 83.3% / 2.4% with the gate vs 98.0% / 91.8% without. **Conflict:** the two reports give different numbers; neither says which setting. |
| FASB (Cheng, Gan et al., NeurIPS 2025, 2508.17621) | Head probes run during generation; steer when p > β with strength p·α; back up about 10 tokens | Llama2-7B-chat True x Info 66.5 -> 80.6 (ITI 76.1), but Info 99.5 -> 85.8 |
| AdaSteer (Zhao et al., EMNLP 2025, 2504.09466) | Strength per input from a logistic regression on projections | Reports CAST's AlpacaEval at 37.8 vs 50.0: gating still costs something |
| HACK (Simhi et al., 2025, 2510.24222) | Mean-difference steering on the 48 heads ranked highest by a probe | Helps far more when the model knows the answer but still hallucinates (+19.8%) than when it does not know (+6.0%) |
| LoFiT (Yin et al., NeurIPS 2024, 2406.01563) | Learns which heads to change | Heads chosen by probe accuracy do worse than learned head selection |
| SEA (Qiu et al., NeurIPS 2024, 2405.09719) | Spectral editing of MLP outputs | MC1 +2.5; the nonlinear version lowers NQ by 7.9% |

ACT was singled out on 15:41 as the closest to our design: it also computes one difference per question and then
combines them into shared directions, like our same-paper contrasts.

## 3. What the literature says about ITI and recall

- ITI hurts closed-book QA (DeCoRe, Gema et al., Findings EMNLP 2025, Llama3-8B-Instruct, exact match): TriviaQA
  56.6 -> 48.4, PopQA 26.6 -> 15.6, NQ 29.0 -> 22.1 (DoLa: 56.6, 26.6, 29.2). The steering report sums up: ITI
  loses 7-11 EM at 8B and 1-1.5 at 70B.
- No verified paper shows steering improving open-ended recall of long-tail facts (steering report, bottom line).
- Choosing heads: "Probe accuracy is a weak way to pick ITI heads. Rank heads by patching effect instead" (steering
  report, risk 7). The probe report suggests comparing three choices: heads ranked by probes that separate factual
  from hallucinated answers (as HACK), heads that attend to the entity or the title (Ferrando et al.; SAT Probe), and
  the heads chosen by the MC probes.
- Qwen3-32B has 64 query heads per layer that share 8 key-value groups (recall-mechanisms report, hypothesis d).
- Steering attention toward the title (PASTA-style) is the recall-mechanisms report's best fit for its hypothesis
  (d), "attention does not reach the title", the only cause it judged fixable by one shared intervention.
