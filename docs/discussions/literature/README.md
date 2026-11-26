# Literature: agent reports (2026-10-08, 2026-10-19, 2026-10-26), copied in full so they are not lost

**Status:** Archived reference, not decisions. On 2026-10-08 (16:08 UTC, session B 16e4e147) the user asked the
assistant to study all related papers carefully, check whether the "retrieve vs fabricate" plan is feasible, find
problems and fixes, and look for bold new methods and gaps ("Be boldly innovative!! Find gaps!!"). The assistant started four
read-only research agents; their reports came back between 16:33 and 16:42 UTC. The originals lived only in a
temporary folder. Each file below keeps the full report text; the prompt is replaced by a one-paragraph summary.
The agents marked what they could not check as UNVERIFIED; nobody re-checked their papers afterwards.

## Files

| File | Agent topic | Main conclusion (one line) |
|---|---|---|
| [report_recall_mechanisms.md](report_recall_mechanisms.md) | Why a model can recognise a fact but fail to recall it (mechanisms, memory science) | Six possible causes of "recognises but cannot recall"; one shared steering vector can plausibly fix only one of them (attention not reaching the title), partly a second (a generic-name prior); suggested framing: "available but not accessible", i.e. cue-dependent recall. |
| [report_steering_for_recall.md](report_steering_for_recall.md) | Steering for factuality, conditional steering, why steering fails | No verified paper shows activation steering improving open-ended recall of long-tail facts; ITI lowers closed-book QA; probe directions detect hallucinations but do not correct them; HR2 cannot show fewer made-up names; run five cheap checks before any generation sweep. |
| [report_hallucination_probes.md](report_hallucination_probes.md) | Probes that detect hallucinated entities, and probes that gate generation | Probes on the entity itself reach AUROC 0.84-0.92, but nobody has probed the decision point just before a name (likely nearer 0.7) and nobody has gated steering name by name; go on only if a paired AUC of about 0.70+ beats the baselines and the direction raises the true authors' teacher-forced log-probability more than random or negated vectors. |
| [report_closest_work.md](report_closest_work.md) | Author/citation hallucination, eliciting hidden knowledge, closest work | No published work uses steering to make a model state facts it recognises but cannot recall; 2026 papers say recall, not storage, is the bottleneck, and thinking mode or RL recover part of it, so reviewers will expect those baselines; Zhong et al.'s 93.9% "recognized" is likely inflated because their MC test had no options-only control. |
| [report_reverse_scoring.md](report_reverse_scoring.md) | (2026-10-19) Has anyone scored author lists in the "authors first" direction, P(title \| authors)? | Not found for closed-book entity recall; close: UPR (same maths, passages), Berglund (both directions), Lin et al. and Calderon et al. (recognition vs recall by direction); risks: titles also come first in much text, the direction gap may be small; cheap check on the gap stage's 20 candidates. |
| [report_dynamic_steering.md](report_dynamic_steering.md) | (2026-10-26) Dynamic, input-dependent steering, after the advisor's two suggestions (one vector per cluster of papers; a similarity-weighted average of per-pair vectors) | Crowded area (cluster-then-route: ACT, IDEEA, MoSV, FineSteer; retrieve-and-combine; input-generated: SADI, L2S, HyperSteer); closest to idea 1 MoSV, to idea 2 FineSteer's MoSE and prototype-based steering, none tested on long-tail name lists; factual gains small (+1 to +2.4 EM); at layers 24+ an average of about 5 papers' CAA differences already has cosine 0.96 with the static mean, so idea 2 may collapse to CAA there; a CPU check on the stored per-paper differences (diffs_c1.pt) would tell. |
| [survey_2026-11-26/](survey_2026-11-26/README.md) | (2026-11-26) The whole research direction, nine topics (a-i: the phenomenon, decoding, selection, steering, mechanisms, prompting, datasets, adjacent approaches and human memory, closest work), one notes file each and a synthesis | Every part of the forced-starts method is published as a part (Sok et al. 2610.23400; CoT-decoding 2402.10200; Ren et al. 2312.09300); not found: a recognition selector over forced starts, equal-budget coverage, popularity bins, list answers. Searches were cut short (200 in all); every number is "their claim as extracted" |

## How the assistant used them (session B, 2026-10-08)

- 16:46 and 16:53 UTC: combined summary, a step-by-step feasibility check of the retrieve-vs-fabricate plan, and
  new methods A-F. These are in [../retrieve_vs_fabricate/](../retrieve_vs_fabricate/) (all Proposed, not decided).
- 17:10 UTC: the math notes that explain why "detect" is not "steer" (Roy et al. 2026, Galeone et al. 2026) are in
  [../retrieve_vs_fabricate/math_and_algorithms.md](../retrieve_vs_fabricate/math_and_algorithms.md).
- ITI follow-up methods with their key numbers are summarised in
  [../iti/original_and_followups.md](../iti/original_and_followups.md).
- For Casademunt et al. 2026 (facts Qwen3-32B was trained to hold back: 44.9% to 61.8% with steering, 72.3% with
  few-shot prompting) the assistant only saw the agent's summary, not the paper (it said so at 16:53).

## Notes

- The prompts used the group names of that day: target = knows but cannot say, sanity = already_right,
  negative = unknown (renamed 2026-10-08, docs/decisions.md).
- All data facts given to the agents (for example 70 true vs 2,256 made-up names in the 472 target build papers)
  came from the OpenRouter Step 1 run; see [../retrieve_vs_fabricate/idea_and_data.md](../retrieve_vs_fabricate/idea_and_data.md).
