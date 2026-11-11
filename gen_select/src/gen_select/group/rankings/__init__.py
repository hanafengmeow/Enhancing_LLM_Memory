"""The ranking rules of Step 2, one file each plus one line in RANKINGS (code.md: variants). A rule maps a distinct
list (grouping.py) to a sort key; lower sorts first; every rule ends with the list's first sample index, so a tie goes
to the list that came first and the order is the same every time it is rebuilt. The rules that rank a paper's people
are in ../people_rankings/."""

from . import count_then_names, name_frequency, probability, total_probability

RANKINGS = {
    count_then_names.NAME: count_then_names.order_key,   # A: how many answers, then how often its people recur
    name_frequency.NAME: name_frequency.order_key,       # B: how often its people recur (MBR-like)
    probability.NAME: probability.order_key,             # the model's own probability per token (Soft Self-Consistency)
    total_probability.NAME: total_probability.order_key,  # the model's own probability of the whole answer (the sum)
}
