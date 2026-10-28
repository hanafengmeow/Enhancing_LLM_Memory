"""Rule B: the lists whose people the answers name most often first, however many answers wrote the list itself (a
minimum-Bayes-risk choice with shared people as the similarity: Bertsch et al. 2023; Jain et al. 2024)."""

NAME = "name_frequency"


def order_key(lst: dict) -> tuple:
    return (-lst["name_frequency"], lst["first_sample"])
