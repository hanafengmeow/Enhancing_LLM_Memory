"""The probability rule (Soft Self-Consistency, Wang et al., ACL 2024): the lists the model itself finds most likely
first: ``mean_logp``, the mean over the answers that wrote the list of their mean log p per token (end token
included), from the log p Step 1 records. A list without log p (an upstream run that did not record it) is refused."""

NAME = "probability"


def order_key(lst: dict) -> tuple:
    if lst.get("mean_logp") is None:
        raise ValueError("the probability rule needs the answers' log p (token_logp), which this sample run lacks")
    return (-lst["mean_logp"], lst["first_sample"])
