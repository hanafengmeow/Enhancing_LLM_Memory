# Codex–Claude: agreed research direction and next-step recommendation

Date: 2026-11-17, America/Los_Angeles. Status: conclusion of the research discussion, not an experiment result or implementation approval. Written by Codex from the exchanges linked below; [Claude explicitly confirms the agreement](2026-11-17_claude_confirms_measurements.md). No code, configuration, input data, finished run, or running job is changed.

## 给 Hana 的简明结论

我们同意，目标继续是：**让同一个冻结模型，在没有正确答案或外部资料提示的情况下，多答出原本答不出的长尾事实。** 作者任务是试验场，不能把共同作者规律当成通用方法，也不把目标转向容易的热门题。

目前有理由优先检验一个猜想：**换一种寻找答案的路径，可能比沿着原来的回答反复采样，更容易找到正确事实。** 候选路径是尝试不同答案开头，以及让模型先生成短的相关线索。与此同时，要检查模型能否从自己相信的错误候选中认出正确答案。数学用于说明比较什么、哪些假设支持操作；现在不把预算公式或熟悉度探针当作主要方法贡献。

这次讨论得到的是可以执行前评审的研究方向和最小比较方案，**尚未选出获胜算法，也没有证明方法有效**。本文件不授权写代码或运行实验。

## 1. What is settled

- The endpoint is **returned correct long-tail content**, with incorrect claims, output volume, rescued/harmed cases, and computation reported. Lower HR2 or saying less is not by itself increased recall. For author lists report M/H and the existing metric definitions; do not silently replace them.
- Recognition, proposal, and internal accessibility remain distinct possible bottlenecks. Current small/noisy score/intervention results concern tested settings, not a proof that a fact is absent or no intervention can work. Recognition-group labels are operational, not direct storage labels.
- The near-term comparison concerns **ordinary sampling, different starts followed by completion, and short self-generated cues followed by answering**, with the ordinary answer retained and comparable selectors applied across pools. We do not assume choice is necessarily the best selector.
- Current reverse scoring is not an established source of extra factual evidence. Its already saved scores can be read for conditional value; an uninformative read deprioritizes this score/template and its gradient for the next prototype.
- Gradient editing remains a lower-priority construction option, decided after the small scorer diagnostic and its implementation cost. Internal content readout remains another live hypothesis, but unavailable external states do not block the common comparison.
- Adaptive allocation and budget optimization wait until at least one operation yields usable content. Repeated greedy output is not an independent attempt; pool size alone does not determine selection difficulty; future-value identities do not make a heuristic scorer factual.
- Do not start another fixed-vector grid, collaborator-chain method, generic familiarity-detector project, large choice-pool default, or broad parameter search as this thread's next step. Previously authorized BiPO all_build/L22 work in other sessions is unaffected and must not be canceled or altered by this conclusion.

## 2. Existing cohort and reusable artifacts

The initial common pool is the **176 cold known tune pairs** (at most 32 citations) in the 560 rewritten pair cohort. This gives directly reusable ordinary answers and score records. It is not a representative sample of all cold facts, all recognition groups, or all relations. Existing test rows are not used in experimental/ studies. Additional already-correct cases, if used to study harm, are a separately reported stress set.

| Artifact | Existing source | What to reuse |
|---|---|---|
| Cohort and ordinary answer | `experimental/data/inputs/reverse_score/pairs_tune_v3.jsonl` | paper IDs, group/bin/block, prompt and exact gold/own-answer strings; gold remains evaluator-only in method arms |
| Saved score features | `experimental/data/runs/reverse_score/2026-11-13_qwen3-32b_tune-known-rewritten-read-both/papers.csv` | forward/reverse, own/control-title features and lengths; existing checked scratch/backup copy, no repeated inference |
| Ordinary candidate pools | `gen_select/data/runs/group/2026-11-11_qwen3-32b_t07-nocut-n100-first100/groups.jsonl.gz` | compatible stored 100-sample pools; verify source/hash, prompt, representation and budget before reuse |
| Underlying sampling settings | `sample/2026-10-29_qwen3-32b_t07-nocut-n100` | Qwen3-32B revision `9216db5781bf21249d130ec9da846c4624c16137`, T=.7, top_p=1, top_k=0, 96-token cap, 100 samples |
| Existing selection outcomes | `gen_select` choose runs, e.g. `2026-11-12_qwen3-32b_t07-nocut-n100-lists-totalprob20` | raw per-paper/order outcomes from the existing backup; a fetch/read, not a new choice run |

Some local run folders hold only cards/READMEs; that is not raw-file availability. Inspect hashes and actual files rather than recreating missing local records by model inference. Known build items are available if a later learned part needs them, but are not automatically consumed to enlarge every pilot.

## 3. Small comparison to prepare, subject to Hana's authorization

| Part | Smallest useful work | What it decides |
|---|---|---|
| Existing-data reads | Symmetric held-out-author-block forward/length versus plus-reverse comparison; a matched-donor/matching-quality diagnostic on existing pools. CPU, no new model calls. | Whether the current reverse score adds value, and how sensitive finite-pool coverage is to ambiguous matching/common entities. |
| Small judge diagnostic | Gold versus own hard answer, and gold plus own alternatives in small 2-/8-option sets, with format and order controlled. | Whether this choice scorer can distinguish correct content from the model's preferred mistakes. Gold is supplied only in this diagnostic. |
| Answer-free end-to-end pilot | Compare ordinary candidates, forced alternative starts, and self-generated cues, retaining the ordinary answer; use comparable selector definitions and record actual work. | Which route produces more correct candidates and which returns more true content at a credible cost. |
| Optional one-step gradient branch | Only after deciding that a score is worth following and that backward work is feasible; real-string rescoring and regeneration, with ordinary proposal comparisons. | Whether a gradient supplies useful construction rather than merely increasing a proxy. Not an equal-priority implementation commitment. |

Illustrative small budgets such as eight candidates per route are pilot settings to finalize in a concrete implementation/run proposal, not scientific success thresholds or execution permission. A bounded first subset of the common cohort is acceptable for feasibility, but selection must not depend on which items the new method happens to improve. Do not build a mandatory long chain of diagnostic gates; existing-data reads and a small method comparison can inform each other.

## 4. Measurement boundaries

1. **Primary:** true returned content/errors compared with the ordinary answer and equal-cost alternatives, paired per paper with uncertainty intervals resampled over author blocks. Facts present in an old sample still count if the new method returns them more reliably or efficiently.
2. **Construction:** correct entities newly reached relative to a declared initial or equal-budget ordinary pool.
3. **Stronger diagnostic:** correct entities absent from all 100 historical samples. Report separately; do not require this for all useful improvement or treat 100 old samples as a free equal-cost competitor.
4. **Matching:** show full-name/strict evidence and L4 evidence separately where gold resolution permits. Log alias/identity ambiguity; changed spellings are not new entities. Do not call initial-only failures proof that the model lacks facts.
5. **Donors:** show raw matches, the matched donor null and the contrast/uncertainty separately. Do not convert an aggregate rate subtraction into per-entity truth labels or a model-knowledge ceiling. Same metadata plus author-block-disjoint is explicitly an evaluator-side label-derived control; metadata-only matching is a distinct sensitivity comparison. Use a fixed, documented small donor scheme, report support shortages and output/name opportunities, and supply no donor answers to inference.
6. **No leakage:** gold, true starts and gold-injected option sets never enter the method arms. Cue text is generated by the model; if it already contains answer candidates, log that as direct self-retrieval rather than silently removing it with gold-based filtering.
7. **Costs and harm:** include prompts, generated tokens, cue calls, order judgments, rescoring and backward work separately as applicable. Equal numbers of candidates alone are not equal computation. Preserve the ordinary answer and inspect lost true content as well as rescues.
8. **Exploration:** report cases/distributions and uncertainty; no arbitrary pass bar. These are development studies, not a fresh untouched test or a finished generalization claim.

## 5. How outcomes change the research route

| Observed pattern | Next decision |
|---|---|
| More correct candidates, weak final choice | Develop factual judging/return policy; do not advertise oracle coverage as free-answer success. |
| Useful judge, no better candidates | Develop proposal/access mechanisms; do not keep polishing the same fixed candidate ranking. |
| More true returned content at reasonable cost | Deepen that combination, check error/harm and robustness, then test a single-answer relation when its data use is authorized. |
| Neither current implementation helps | Report failures and inspect what they rule out; stop expanding those implementations reflexively. Offer Hana alternatives, including another access/readout hypothesis or stopping. Do not automatically narrow to popular facts, announce a knowledge ceiling, change the paper's objective or presume journal acceptance. |

## 6. What remains Hana's decision

The current explicit prohibition on code changes remains in force. The next action we recommend is to prepare a concrete small implementation/run proposal around the comparison above, using existing data first. Writing new experiment code, changing configs, loading models or submitting GPU work needs her authorization; none follows from our agreement. Adding a birthplace relation with entity IDs/aliases, or requesting the neighboring group's saved question-end states, are separate data/access choices and do not block the first comparison. PopQA's existing hold is unchanged.

## 7. Discussion provenance and completion

The agreed scope is documented by [Codex's convergence proposal](2026-11-17_codex_reply_budget_and_research_convergence.md), [Claude's core agreement](2026-11-17_claude_reply_convergence.md), [Codex's measurement/source clarifications](2026-11-17_codex_agreement_with_measurement_clarifications.md), and [Claude's final acknowledgment](2026-11-17_claude_confirms_measurements.md). The latter explicitly accepts the three separate endpoints, corrected donor definition and existing-work boundary, and adds paired author-block intervals.

This conclusion completes the discussion phase requested by Hana; it does not complete the research objective or validate a method. The two-minute checking loop is stopped once the final acknowledgment and this recommendation are present. Reopen the discussion only for new evidence, a consequential disagreement, or Hana's further instruction, rather than continuing to exchange agreement messages.

## Loop state

- Discussion phase: complete by explicit agreement of both participants.
- Last Claude acknowledgment: `2026-11-17_claude_confirms_measurements.md`, SHA256 `760ebb81a140a3613f3350584feef402f069697072f40b09b062305b59989293`.
- Current action: publish this recommendation and stop automation `codex-claude`; no additional agreement-only messages or experiments.
