# 2026-11-17_qwen3-32b_all-verbatim-L24

BiPO train step (bipo/docs/designdoc.md): one vector at layer 24, version verbatim (y+ / y-), groups ['known', 'notsure', 'recalled'], 20 epochs, beta 0.1; added at every position.

- status: complete; pairs 3440 (left out: {'same_text': 6, 'empty_side': 0}); eval pairs 713; best epoch by eval loss: 18
- model: qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137); code commit: 10e1876c0e948eff765799be6aeabce4a7537f60
- inputs: bipo/data/inputs/pairs_build_v3.jsonl (9f876a87), bipo/data/inputs/pairs_tune_v3.jsonl (1a2f3b5b), bipo/data/inputs/caa_vectors_mean_full2_knr.pt (f14b0d23)

## Files

| File | What |
|---|---|
| vectors/vector_ep<k>.pt | the vector after epoch k: vector (float32), layer, epoch, step, norm |
| pairs_log.jsonl | per training pair and step: step, epoch, d, paper_id, logp_pos, logp_neg, ref_logp_pos, ref_logp_neg |
| eval_pairs.jsonl | per eval pair: epoch, sign, paper_id, logp_pos, logp_neg, kl (sign 0 at epoch 0: no vector) |
| state.pt | the state a resumed task continues from |

## steps.csv

| Column | Meaning |
|---|---|
| step | the optimizer step, 1 = the first |
| epoch | the epoch the step belongs to, 1 = the first |
| d | +1: the vector was added this step, -1: subtracted (one draw per batch, Algorithm 1 line 4) |
| lr | the learning rate the step used (linear warm-up, then cosine) |
| loss | the batch's mean BiPO loss (log 2 = 0.6931 at v = 0) |
| logp_pos | mean over the batch of log p(y+) under d * v (sum over the answer's tokens, end token included) |
| logp_neg | the same for y- |
| ref_logp_pos | mean log p(y+) without the vector, the same batch |
| ref_logp_neg | the same for y- |
| reward_pos | mean beta * (logp_pos - ref_logp_pos) per pair |
| reward_neg | mean beta * (logp_neg - ref_logp_neg) per pair |
| margin | mean reward_pos - reward_neg per pair |
| agree | share of the batch's pairs with d * margin > 0: the push moved the pair the way d asks (user, 2026-11-12) |
| margin_positive | share with margin > 0 whatever d is: the authors' rewards/accuracies (bipo_trainer.py:1430) |
| v_norm | the vector's length after the step |
| grad_norm | the gradient's length before clipping |
| kl | KL(with the push || without it) of the next-token distribution, averaged over the batch's scored answer tokens (y+ and y- rows): how much d * v changes the model there; recorded, not part of the loss (user, 2026-11-12) |
| hidden_norm | the median length of the layer's unpushed output over the batch's last question tokens and answer tokens (y+ and y- rows; no end token): the positions of CAA's typical norm, on teacher-forced answers |
| hidden_norm_all | the same median over every real token of the batch (question, answer, end token): where v is added |
| rel_norm | v_norm / hidden_norm: the push in CAA's unit (CAA's alpha is a share of its typical norm) |
| rel_norm_all | v_norm / hidden_norm_all: the push against the states of every position it is added to (mostly question tokens: about 99 of 115 a row); not CAA's unit |

## epochs.csv

| Column | Meaning |
|---|---|
| epoch | the epoch, 1 = the first |
| step | the last optimizer step of the epoch |
| v_norm | the vector's length at the epoch's end |
| eval_loss_plus | mean BiPO loss of the eval pairs under +v (d = +1) |
| eval_loss_minus | the same under -v (d = -1) |
| eval_loss | the mean of the two: the authors' check on held-out pairs, both directions (bipo_trainer.py:1680-1686) |
| eval_agree_plus | share of eval pairs with margin > 0 under +v |
| eval_agree_minus | share of eval pairs with margin < 0 under -v |
| eval_dlogp_pos_plus | mean change of the eval pairs' log p(y+) under +v against no vector: did +v raise the true list |
| eval_dlogp_neg_plus | the same for log p(y-): did +v lower the model's own answer (a loss can improve by this alone) |
| eval_dlogp_pos_minus | mean change of log p(y+) under -v |
| eval_dlogp_neg_minus | mean change of log p(y-) under -v |
| eval_kl_plus | under +v, the mean over the eval pairs of each pair's KL averaged over its two answers' scored tokens (each pair counts once; the step's kl weighs every token of the batch alike) |
| hidden_norm | the median length of the layer's unpushed output over the eval pairs' last question tokens and answer tokens, pooled over all eval pairs (as the step's, CAA's positions) |
| hidden_norm_all | the same median over every real token of the eval pairs |
| rel_norm | v_norm / hidden_norm: the push in CAA's unit |
| rel_norm_all | v_norm / hidden_norm_all; not CAA's unit |
| best_so_far | 1 when eval_loss is the lowest of the epochs so far (the first epoch: 1), else 0 (user, 2026-11-12) |
| cos_previous | cosine of this epoch's vector with the previous epoch's (empty for epoch 1) |
| cos_caa | cosine with CAA's mean vector at the same layer (the copied caa_vector input; empty without one) |
