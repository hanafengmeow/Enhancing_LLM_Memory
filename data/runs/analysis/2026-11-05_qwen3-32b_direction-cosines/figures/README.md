# Figures of `2026-11-05_qwen3-32b_direction-cosines`

`direction_cosines_bins.png`: the mean CAA (contrastive activation addition) difference of each citation bin and each group of the 3,446 build papers against the other papers' mean, cosine by layer (`e7.csv` cosine_leave_out; upper row), and at layers 24, 48 each subset's cosine next to its own random-subset null (lower row). Reading: at those layers every subset's cosine with the rest is 0.958-0.999, and 21 of the 32 (subset, layer) bars lie below their own null's 2.5% quantile, by at most 0.039. `direction_cosines_recall.png`: the mean hidden state at the token before a true name (and at the name's first and last token) minus the same before an invented name, in the model's own answers (the recall-states run, 345 true and 1,239 invented names), against the CAA (contrastive activation addition) mean vector: cosine by layer and read position (`e7_recall.csv`), each subset's shuffled-label null as a band (every name) or dotted lines (position 2+). Reading: with the mean vector the cosine stays between -0.14 and 0.25 over every layer, read position and subset, outside its own shuffled null in 109 of 384 cells.

Drawn from the run's own tables by the stage's `figures.py` (`scripts/figures.py <run>` draws them again); the tables are the record, the figures may be redrawn by a later commit.

- Code commit that drew them: `b9341e355d1c79b7868ac0ef698a434db505da88`
- `figures/direction_cosines_bins.png`
- `figures/direction_cosines_recall.png`
