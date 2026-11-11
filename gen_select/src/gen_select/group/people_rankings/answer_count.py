"""People rule A (the user, 2026-11-11): the people the most answers name first, by ``n_answers``, the number of the
paper's k answers that name the person (an answer that names the person twice counts once; grouping.py). At
temperature 1.0 without a cut the share n_answers / k estimates the probability that an answer names the person; at
another temperature it is that of the sampling distribution, not of the model's own. Example, k = 100: a person named
in 41 answers ranks above one named in 7; two people named in 7 each: the one written first."""

NAME = "answer_count"


def order_key(person: dict) -> tuple:
    return (-person["n_answers"], person["person"])
