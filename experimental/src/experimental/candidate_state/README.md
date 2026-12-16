# candidate_state: can the model's state after each name pick the best of its own forced-start candidates?

Started 2026-12-09 (the user: write the code into experimental/ in its own folder, then run the full job directly). An
exploratory read: no pass threshold.

## Question and why it matters

starts_choice forces the 32 most likely distinct first answer tokens of the open question and lets the model finish
each one (Qwen3-32B, answer runs `2026-11-30_qwen3-32b_starts-all-v3-s*of40`). The candidates hold a true author far
more often than the greedy answer, but picking among them is the bottleneck: the model's own choice among the
candidates' lists (starts_choice evaluate `2026-12-01_qwen3-32b_starts-all-v3`) raises the true authors named per paper
from 0.131 to 0.185 on all papers, while the candidates hold many more (a scratch read put the best candidate's far
above both; this study's read measures it, as `best`).

name_state found that the hidden state after a name the model has written separates true from made-up names (block 52,
AUC 0.76 pooled; observations/internals.md 2026-11-13 post-name-state-by-citation-band), and picking among 4 sampled
answers by it beat a random pick on well-cited papers. This study asks the same of the forced-start candidates: does a
probe on that state pick a candidate naming more true authors than the model's log p, a random pick and the model's
own choice?

- If the probe's pick beats the log-p pick and the model's choice on tune papers, it is a candidate for starts_choice's
  choosing step, to be tested once on the test papers.
- If not, the state after a name adds nothing to the model's own scores for picking among these candidates.

## Inputs (data/inputs/, in manifest.csv; build and tune papers only)

| File | What |
|---|---|
| candidate_state/candidates.jsonl.gz | the 168,928 forced-start candidates (32 a paper) of the 5,279 build and tune papers, as the answer step wrote them: text, finish_reason, the forced start, new_tokens, forward_sum, forward_mean |
| candidate_state/model_choice.csv | per paper, starts_choice's evaluate columns of the model's own choice (`method_m`: the mean over 4 orders of the option behind the number it wrote) and its greedy answer, with the paper's band |
| name_state/papers.jsonl | name_state's copy: the open question (the same text starts_choice asked, checked for all 5,279 papers), and for the read the true authors, field and author block |

Built by scripts/candidate_state/build_inputs.py.

## The GPU pass (scripts/candidate_state/run.py, with name_state's collect.py)

Each candidate is read once after its open question (teacher forcing, nothing generated). Stored: the log probability
of every candidate token, every segment between semicolons with its first and last token, and the hidden state at the
segment's last token at blocks 24, 40, 48, 52, 56, 62 (states_<k>.pt, the model's dtype): the user (2026-12-09)
asked for the layers around CAA's 24/26, around 40 and around 52, matching Zhiqi's J-Lens reads (his title probe at
L40, J-Lens L48, title knockout L24-L52, logit lens L62); name_state's best block for cold papers was 52. Six layers,
not seven, so the run fits the cluster home folder (26 left out; it can be added later as a run of its own). No label is
used or computed there.

## The read (picking.py, scripts/candidate_state/read.py)

Each segment is labelled by name_state's labels.py (the metric panel's matches). Per stored layer, a logistic probe (name_state's) is fit
under 5-fold cross-validation over author blocks on the segments labelled true or made_up, and scores every segment of
the held-out fold. A candidate's probe score is the mean (or the maximum) over all its segments; no label enters a pick.
Per paper one candidate is picked by each rule: greedy, the highest log p per token, the highest summed log p, random,
each layer's probe (mean, max), each layer's probe fit on labels shuffled within papers (its null), and the best
candidate (the ceiling, uses the true authors). Each pick is scored by the metric panel. summary.csv gives true authors per 100 papers by
every rule per part (all, build, tune), paper group (all, known) and band (<=32, 33-512, >512 citations), and each
layer's probe pick minus greedy, log p, random, its shuffled probe and the model's own choice, paired by paper, with 95% intervals
over author blocks.

Rival readings to keep apart: the probe may favour longer candidates or candidates that write full first names (more
names, more chances to match); the shuffled probe and the log-p pick are the comparisons. Build papers are scored by
probes fit on other author blocks, so build and tune are both held out from their own probe; tune is reported apart.

## Runs

Under data/runs/candidate_state/ (run.json in git; the rows, states and tables on Hugging Face):

| Run | What |
|---|---|
| 2026-12-09_qwen3-32b_build-tune-starts | the state pass (hq task 350, H200): 168,928 candidates, 821,788 name segments, blocks 24, 40, 48, 52, 56, 62, 41 state files (about 50.6 GB) |
| 2026-12-09_qwen3-32b_build-tune-starts-read | the read (hq task 378): picks.csv, summary.csv, names.csv, auc.csv; 792,161 segments labelled true or made_up |

The state pass's 43 files are also in the public dataset `hanafeng/llm-hidden-states-dec2026` (copied and checked on
2026-12-16; deleted from `hanafeng/elm-data` the same day, commit a4c89604; core/scripts/fetch.py no longer gets them): docs/offsite_data.md, "Copies in the public dataset".

What the read showed (summary.csv, part all, group all, true authors per 100 of the 5,279 papers): greedy 14.2, log p
per token 17.7, probe mean at block 48 17.8 (52: 17.4), the model's own choice 20.0, random 8.9, best 51.8. Probe
block 48 minus log p per token +0.1 [-1.5, +1.6]; minus the model's own choice -2.3 [-3.7, -1.0]; minus its shuffled
probe +7.2 [+5.7, +8.5] (95% over author blocks).

## Who writes what

All of it by Claude (a side session of method-v4's starts_choice work, worktree cand-states), 2026-12-09. Tested end to
end on a tiny model with the real inputs (tests/candidate_state/test_candidate_run.py), which also recomputes one stored
state by hand and every pick's M with the panel.
