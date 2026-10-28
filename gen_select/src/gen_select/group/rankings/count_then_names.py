"""Rule A (the user's choice, 2026-10-28): the lists the most answers wrote first; among lists written equally often,
the one whose people the answers name most often (``name_frequency``) first. Example, 30 answers: a list written 4
times ranks above one written 2 times; two lists written once each are ordered by how many of the 30 answers name
their people on average."""

NAME = "count_then_names"


def order_key(lst: dict) -> tuple:
    return (-lst["n_answers"], -lst["name_frequency"], lst["first_sample"])
