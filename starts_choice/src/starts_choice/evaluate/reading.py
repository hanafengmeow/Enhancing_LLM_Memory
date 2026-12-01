"""How one stored question of the choose step is read into the option the model chose in that order (no true author
here). A paper's score is the mean over its orders of the score of the answer the model chose in each (the user,
2026-12-01: "不同顺序的 recall 求平均", "模型选出来的答案的 recall h"); nothing combines the orders into one option.

    written    the method's reading: the option behind the number the model wrote, when its answer is one number of the
               question (nothing but digits, 1..n); else the order has no choice and counts as the empty answer
    probable   kept beside it, not the method's: the option behind the number with the highest probability as a whole.
               The model writes a number digit by digit, so the two can differ (5 of 20 in the smoke test).
               ``number_probabilities``: a number above 9 is two tokens, so P(a two-digit number d e) = P(first = d) x
               P(second = e after d), and P(the one-digit number d) = P(first = d) x P(no digit after d), with P(no
               digit after d) = 1 - the sum of the digits' probabilities at the position after d. Where that position
               was not read (choose's second_digits leading: a digit that begins no number of the question) the factor
               is 1: the smoke test read it for every digit and found at most 0.000002 there. What follows a second
               digit is never read.
"""

from __future__ import annotations

import math

READINGS = ("written", "probable")          # the method's reading first


def written_number(question: dict) -> int | None:
    """The number the model wrote, when its answer is one number of the question; else None."""
    text = question["generated_text"].strip()
    if not text.isascii() or not text.isdigit():
        return None
    number = int(text)
    return number if 1 <= number <= question["n_options"] else None


def number_probabilities(question: dict) -> dict[int, float]:
    """``{number: its probability as a whole}`` for every number 1..n of the question (module docstring)."""
    n, first, second = question["n_options"], question["first"]["digits"], question["second"]
    out = {}
    for d in range(1, 10):
        if d > n:
            break
        p_first, after = math.exp(first[d]), second.get(str(d))
        further = sum(math.exp(x) for x in after["digits"]) if after else 0.0
        out[d] = p_first * (1.0 - further)
        for e in range(10):
            if 10 * d + e <= n:
                if after is None:
                    raise ValueError(f"a question of {n} options without the read-out after the digit {d}")
                out[10 * d + e] = p_first * math.exp(after["digits"][e])
    return out


def order_choice(question: dict, reading: str) -> int | None:
    """The option an order chose under ``reading`` (READINGS); None for a written answer that is no number of the
    question. A tie between numbers of the same probability goes to the lower number."""
    if reading == "written":
        number = written_number(question)
    elif reading == "probable":
        probs = number_probabilities(question)
        number = max(probs, key=lambda k: (probs[k], -k))
    else:
        raise ValueError(f"unknown reading {reading!r}")
    return None if number is None else question["shown"][number - 1]
