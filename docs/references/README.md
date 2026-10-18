# References the plan builds on, mapped to our steps

One row per reference: which step of ours uses it, what we take from it, and what is different in our setting
(research.md: compare the setting before borrowing). Status: **read** = the text or code was read by us or by an
agent of ours on the date given; **recalled** = from memory or from a report, not re-read; check before citing.

Our steps (docs/discussions/caa/plan_v3.md): measure (open question + multiple choice) · gap (candidate
probabilities) · label · split · vectors · screen · tune · test · evaluate.

## Data, prompts, scoring

| Reference | Our step | What we take | What differs or needs care | Status |
|---|---|---|---|---|
| Zhong et al., "Dreaming Up Authors" (the old team's release; copy in data/external/, text in the 10/13 scratchpad) | measure, label, evaluate | the 9,108 papers (8 fields, 13 citation bins, up to 100 per field and bin; Sections 2, 4.1); the open prompt; the name matcher (levels L1-L4); M, H, U and HR2 (Eq. 2); "recall fails" = HR2 > 0.5 (Table A35); the 4-option multiple choice with random same-field lists (Appendix A6) | GPT-4o asked once, no controls; we ask Qwen3-32B in 4 orders with real-team lists. Their "93.9% recognised" (Table A35) counts a single answer; our pass rule needs 3 of 4 orders | read 2026-10-13 |
| Williams, 1949, balanced Latin squares | measure (the 4 orders) | the orders ABDC, BCAD, CDBA, DACB: each option in each position once, each option directly after each other option once | we also read letter probabilities, not only the chosen letter | recalled (standard design) |

## Steering vectors

| Reference | Our step | What we take | What differs or needs care | Status |
|---|---|---|---|---|
| Rimsky et al. 2024, "Steering Llama 2 via Contrastive Activation Addition" (arXiv 2312.06681; github.com/nrimsky/CAA) | vectors (C1), screen (positions, strength) | the A/B question with the answer letter written; the state read at the letter; the vector = mean over pairs of (positive - negative); vectors rescaled to a common norm per layer; the vector added from the last token of the instruction on (`position_ids >= from_id`), so the first generated token can change | their behaviours are styles (sycophancy, refusal, ...) with 7 behaviours on Llama-2; ours is one fact per paper. Their first code (until 2024-02-05) used `>` and could not change the first generated token | read by an agent 2026-10-13 (paper Section 3; generate_vectors.py, helpers.py, llama_wrapper.py) |
| Li et al. 2023, "Inference-Time Intervention" (arXiv 2306.03341; github.com/likenneth/honest_llama) | evaluate (Truth x Info), parked ITI | the True x Informative score; per-head probes; the mass-mean shift (mean(true) - mean(false)) beat the probe direction (True*Info 42.3 vs 34.8); strength alpha x sigma; the shift applied at the last position of every forward pass, which includes the last prompt token | their truth is judged by a GPT judge on TruthfulQA; ours is counted from names. Later pyvene code edits generated tokens only (inferred) | read by an agent 2026-10-13 (Sections 3.2-4; legacy/llama_utils.py) |
| Turner et al. 2023, "Activation Addition" (arXiv 2308.10248) | screen (position modes), steer (controls) | the vector is added at the first positions of the prompt, not every token; editing the last position broke syntax in their setting; a random Gaussian vector scaled to the steering vector's norm per position as a control, and a large random vector shifts the outputs noticeably (from a search summary 2026-10-18) | our modes start at the last prompt token or later; their finding is one reason to compare modes | read by an agent 2026-10-13 (Alg. 1, App. C) |
| Zou et al. 2023, "Representation Engineering" (arXiv 2310.01405; repe/rep_readers.py) | vectors (PCA aggregation) | last-token states of stimulus pairs; differences normalised; random pairing or sign; first principal component; sign set from labels | we apply it to per-paper differences at every layer and set the sign to agree with the mean | read by an agent 2026-10-13 (Section 3.1, App. C.1, code) |
| Marks & Tegmark 2023, "The Geometry of Truth" (arXiv 2310.06824) | vectors (mean aggregation), screen (positions) | theta = mean(true) - mean(false), scaled to move the average false statement to the average true one; added at the last statement token and the end punctuation, at layers found by patching | statements, not names; their scaling uses the two class means, ours a fraction of the hidden-state norm | read by an agent 2026-10-13 (Sections 5.1, 6.1) |
| Arditi et al. 2024, "Refusal is mediated by a single direction" (arXiv 2406.11717) | vectors (mean), screen (selection, positions) | r = mean(harmful) - mean(harmless) per layer and post-instruction position; the best (layer, position) chosen on validation; addition at one layer, all positions | one behaviour for all prompts; ours is one fact per paper, so we test per-paper specificity | read by an agent 2026-10-13 (Sections 2.3-2.4) |
| Wu et al. 2025, AxBench (arXiv 2501.17148) | future work (prompting baselines) | "For steering, we find that prompting outperforms all existing methods, followed by finetuning." (abstract; Gemma-2 2B and 9B) | concept steering, not recall of a stored fact | read by an agent 2026-10-13 (abstract) |
| Cao et al. 2024, BiPO (arXiv 2406.00045) | parked (docs/discussions/bipo/) | a trained vector from preference pairs; our unwanted answer = the model's own wrong answer (decision 2026-10-07) | not an aggregation of differences; its own pipeline | recalled |

## Ways to turn many differences into one vector (vectors step; survey of 2026-10-13)

| Way | Who uses it | Our use |
|---|---|---|
| mean of paired differences | CAA; ITI's mass-mean shift; Marks & Tegmark; Arditi | aggregation "mean" |
| first principal component | RepE | aggregation "pca" |
| linear-probe weight vector | ITI (worse than mass-mean); Marks & Tegmark (less causal than mass-mean, recalled) | not used |
| weighted mean | EAST (arXiv 2406.00244): entropy-weighted mean of centred activations, not of pair differences | aggregation "wmean" (weights from the paper's unsteered margin): our own variant |
| robust mean | Anderson et al. 2026 (arXiv 2603.03206): a robust mean estimator against corrupted pairs | not used; the median is our simpler robust variant |
| filtering, then mean | SafeSteer (arXiv 2506.04250): keep differences above the median norm; Persona vectors (arXiv 2507.21509): keep responses above or below a judged score | we filter papers by the strength of their multiple-choice pass instead |
| per-coordinate median | no source found | aggregation "median": our own variant |
| trained vector | BiPO; ReFT and the ReFT-r1 of AxBench | parked |
| sparse-autoencoder features | AxBench; Ferrando et al. 2025 | not used |

Rows of this table: read by an agent on 2026-10-13 unless marked recalled; "no source found" after a short search.

## Methodology and controls

| Reference | Our step | What we take | Status |
|---|---|---|---|
| Adebayo et al. 2018 (arXiv 1810.03292) | screen, test | randomisation controls: random directions and label-shuffled vectors as the null | recalled (research.md) |
| Tan et al. 2024 (arXiv 2407.12404) | evaluate | steering effects vary per input: report the spread and the share of papers that move the wrong way | recalled (research.md) |
| Pres et al. 2024 (arXiv 2410.17245) | screen vs tune | measure the target behaviour (names in free generation), not only a proxy (log p) | recalled (research.md) |
| Berglund et al. 2023, the reversal curse (arXiv 2309.12288) | label | a multiple choice can be solved backward (reading the names reminds the model of the paper), so a pass does not prove the title-to-names direction | recalled |
| Calderon et al. 2026 (arXiv 2602.14080); Gekhman et al. 2025 (arXiv 2503.15299) | framing, future work (thinking) | models hold facts they fail to recall; thinking recovers part of them | from the 2026-10-08 literature reports (docs/discussions/literature/) |
| Ferrando et al. 2025 (arXiv 2411.14257) | risks | directions for "known entity" change refusal and hallucination, not recall; a positive result must be checked against a confidence shift | from the 2026-10-08 literature reports |
| Nosek et al. 2018; Gelman & Loken 2013 | screen, test | fix the selection rule before seeing results; select on tune, confirm once on test | recalled (research.md) |
| Dunnett 1955, "A multiple comparison procedure for comparing several treatments with a control", JASA 50(272):1096-1121 (jstor.org/stable/2281208) | steer (tune), evaluate | several treatments compared with one shared control while the familywise error is controlled: the 4 aggregations of a cell (same layer, same push size) share its random directions | citation checked 2026-10-18 (search); text not read |
| Neuhäuser, Mackowiak & Ruxton 2021, "Unequal sample sizes according to the square-root allocation rule are useful when comparing several treatments with a control", Ethology (doi:10.1111/eth.13230); Penn State STAT 503, lesson 3.4 "The optimum allocation for the Dunnett test" (online.stat.psu.edu/stat503) | steer (random directions per cell) | the square-root rule: the shared control about sqrt(k) times each treatment (k = 4 aggregations: at least 8 random directions per cell); close to the exact optimum | citation checked 2026-10-18 (repository record, course page via search); text not read |
| Phipson & Smyth 2010, "Permutation p-values should never be zero", Statistical Applications in Genetics and Molecular Biology 9(1), article 39 (doi:10.2202/1544-6115.1585) | evaluate (a real vector ranked among its random directions) | with m random draws the smallest attainable p is 1/(m+1): 19 random directions per cell for p = 0.05 | citation checked 2026-10-18 (search); the (b+1)/(m+1) form from general knowledge, check the paper's notation |
| Mitrani Hadida, Karty, Williams-King & Cooney 2026, "Behavioural Analysis of Alignment Faking" (arXiv 2605.27681) | steer (controls) | random unit vectors matched in norm and dimensionality, at the same layers and strengths as the steering vector, 41 per strength (25 in one control), used as a null distribution (the effect in standard deviations from the random mean) | read 2026-10-18 (HTML, the control paragraph, through a fetch summary) |
| "The Rogue Scalpel: Activation Steering Compromises LLM Safety" (ICLR 2026) | evaluate | steering in a random direction changed behaviour (harmful compliance rose from 0% to a few percent): random directions are reported as a result of their own, not assumed inert | from a search summary 2026-10-18; not read; authors not checked |
