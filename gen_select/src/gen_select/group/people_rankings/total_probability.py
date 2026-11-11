"""People rule C (the user, 2026-11-11): the people the model itself is most likely to name first, by ``total_logp``:
the log of the summed probability of the distinct answers, among the paper's k, that name the person
(../rankings/total_probability.score, written for every person by grouping.py). It is the model's probability of
writing one of the sampled answers that name the person: the same quantity the lists' total_probability rule ranks
by, so it does not depend on where in an answer the name stands, and it needs no alignment of a name with its tokens.
Example: a person named in 3 distinct answers of total log p -12, -15 and -20 gets log(e^-12 + e^-15 + e^-20) =
-11.95; a person named in 40 answers that are all improbable (-30 each) gets -30 + log 40 = -26.3 and ranks below.
What it gives up against rule A (answer_count.py): how often the person was sampled; one probable answer outweighs
many improbable ones. null without log p; the rule then refuses, and the group step refuses it before it starts."""

NAME = "total_probability"


def order_key(person: dict) -> tuple:
    if person["total_logp"] is None:
        raise ValueError("the total_probability rule needs the answers' log p (token_logp), which this sample run lacks")
    return (-person["total_logp"], person["person"])
