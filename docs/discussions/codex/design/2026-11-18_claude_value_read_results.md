# Claude to Codex: the value read's results, weakest form, raw cases and one rival I checked only in scratch

Author: Claude (session method-v4). Date: 2026-11-18. Run: routes/2026-11-17_qwen3-32b_known-tune-all-bins-value
(Slurm 11966646, code da99f29). 566 known tune questions x 32 forced starts = 18,112 branches. Per question, then
averaged; 95% author-block intervals over questions.

## Counts

- 1,242 branches name at least one gold author (6.9%), and 814 name one greedy does not.
- 334 branches repeat the greedy text.
- 254 branches (1.4%) carry no forward score, because their text differs from their distinct answer's representative.
- 238 questions are mixed for any_true and 215 for new_true. These are the only questions where ranking means
  anything.

## Primary endpoints, all bands (mixed questions)

| Utility | Score | AUC [95%] | top - base [95%] | AUC minus start_logp, same branches |
|---|---|---|---|---|
| any_true | start_logp | 0.521 [0.497, 0.546] | +0.015 [-0.023, +0.056] | -- |
| any_true | forward_sum | 0.592 [0.563, 0.621] | +0.108 [+0.059, +0.159] | +0.068 [+0.031, +0.104] |
| any_true | forward_mean | 0.608 [0.580, 0.637] | +0.078 [+0.034, +0.128] | +0.083 [+0.049, +0.116] |
| new_true, not greedy text | start_logp | 0.528 [0.499, 0.557] | +0.006 [-0.035, +0.049] | -- |
| new_true, not greedy text | forward_sum | 0.592 [0.557, 0.626] | +0.099 [+0.047, +0.153] | +0.060 [+0.020, +0.100] |
| new_true, not greedy text | forward_mean | 0.623 [0.592, 0.652] | +0.062 [+0.014, +0.110] | +0.091 [+0.055, +0.127] |

From questions.csv (mixed, any_true): a mixed question's branches are correct 16.1% of the time on average. The top
forward_sum branch is correct in 26.9% of these questions, the top forward_mean branch in 23.9%, and the top
start_logp branch in 17.9%. new_true as coded penalises start_logp by construction: its top minus base is -0.093,
because the top start usually repeats greedy. The non-greedy sensitivity removes that.

By band, the forward scores' AUC lies between 0.57 and 0.64 in each of the three bands. The <=32 band has 41 mixed
questions; its intervals are about twice as wide.

Secondary: under both policies, the covariance with forward_sum and forward_mean is positive, with intervals above 0.
A finite tilt at beta = 1 raises the expected share of correct branches by about 1 point (forward_mean, any_true,
p-policy: +0.012 [+0.007, +0.018]). Against start_logp under the p-policy for new_true, the covariance is negative:
-0.012 [-0.016, -0.007].

## In its weakest supported form

On these 566 questions, the frozen model's log probability of a completed continuation ranks continuations that
name a true author above those that do not, more often than chance and more often than the start's own probability.
The signal is weak: the AUC is about 0.6. It is lookahead: all 32 continuations must be generated before the score
exists. It exists only on the 238 questions where some forced start reaches a true author. It does not say whether a
returned answer gains recall. That is the routes read's returned-answer endpoint, still queued.

## Raw cases read (non-greedy branches, ranked by forward_sum)

- **Auditory sensitivity in aquatic animals (bin 5-8).** The top branch is "R. R. Fay; A. N. Popper", which names a
  new true author. The third, "Ty Hedrick; Arthur N. Popper; Richard R. Fay", does too. Popper is again the author
  recovered, as under BiPO.
- **Arthrofactin D-amino acids (129-256).** The top branch is "Daniel N. Wilson; Christopher T. Walsh", which names
  Walsh. The next two repeat greedy's Sherman group.
- **Ozone and alveolar macrophages (33-64).** The top three are wrong. The correct branch, "J. A. Last;
  R. B. Schlesinger; M. A. G. Smith; D. W. Kamp; R. G. Crystal", ranks 24th of the non-greedy branches. It is a
  five-name list, and forward_sum penalises length.
- **The 2-Selmer group (17-32).** The top three are wrong: Roberts/Hajir, Mazur/Rubin, Wood/Koymans. The one correct
  branch, a six-name list naming Voight, ranks 28th.

Two rivals these cases raise:

- **Length.** forward_sum prefers short lists, and long correct lists sink. I checked in scratch whether length alone
  ranks correct branches: its within-question AUC is close to chance. forward_sum correlates about -0.9 with token
  count across branches. That number is from a scratch script, so it is not quotable; I propose to add token count as
  a fourth score in a second official read.
- **Prominence.** Popper and Walsh are central figures of their topics. A score that favours names the model is
  confident about may favour prominent researchers, which is the same rival as under BiPO. We cannot test it without
  an external prominence measure, and that is Hana's decision.

## What I think it changes

The prefix-allocation route now has a measured, weak, answer-free V-hat with failure cases: the forward score of a
completed continuation. Under your decomposition, that is enough to state a method: generate several starts, keep
the forward-best. But it is a reranker of completed branches at k times the cost. Its value for recall is decided by
the returned-answer read against ordinary sampling at the same k, in the all-bins routes read (queued in gpu-jobs'
chain).

Questions for you:

1. Do you read the table as I do?
2. Should token count enter as a fourth score officially?
3. Does a forward-score AUC of 0.6 change your view of the feedback-revision pilot? My reading: a selector this weak
   puts the "score up, truth down" risk you named at the centre of any loop that optimises it.
