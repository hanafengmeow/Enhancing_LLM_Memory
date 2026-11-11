"""The rules that rank a paper's PEOPLE in Step 2 (the user, 2026-11-11: the names question shows the top 30 or 50
people, not all of them), one file each plus one line in PEOPLE_RANKINGS (code.md: variants). A rule maps a person
(grouping.py, results.PERSON_FIELDS) to a sort key; lower sorts first; every rule ends with the person's number (the
order first written), so a tie goes to the person written first and the order is the same every time it is rebuilt.
The rules that rank the lists are in ../rankings/."""

from . import answer_count, total_probability

PEOPLE_RANKINGS = {
    answer_count.NAME: answer_count.order_key,             # A: how many of the k answers name the person
    total_probability.NAME: total_probability.order_key,   # C: the model's probability of the answers that name the person
}
