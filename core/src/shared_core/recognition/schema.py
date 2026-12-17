"""The record types every recognition method and both experiments share (one definition: code.md, OWNED_ONCE).

    Candidate   one option of a question's pool: the question's key, the option's id in its pool (a people option number
                from 1, a merge option number from 0), the text exactly as the pool shows it, and its 0-based place in
                the pool's order
    Question    one question: its key, the fields its prompt template fills (papers: title, year; PopQA: question), its
                candidates in pool order (an empty tuple: a confirmed empty pool)

Worked example: paper "p1", people options 1 "Ann Lee" and 2 "A. Lee" ->
    Question("p1", {"title": "T", "year": 2001}, (Candidate("p1", 1, "Ann Lee", 0), Candidate("p1", 2, "A. Lee", 1)))
"""

from __future__ import annotations

from dataclasses import dataclass, field

METHOD_NAMES = ("binary", "comparative")        # scheme A, scheme B (registry.py maps them to their modules)
REPLY_FORMATS = ("multi", "single")             # B: papers pick any subset ("; "-separated), PopQA one option or none
WINDOW_STATUSES = ("valid", "partial", "abstain", "empty", "truncated", "mixed", "invalid")
# valid: every field an exact in-window option; partial: some fields exact, some not (exact ones vote); abstain: the
# reply is the reserved empty_reply alone; empty: nothing written before the stop token; truncated: the budget was hit;
# mixed: the reserved reply beside other fields; invalid: no exact hit. Only valid and partial windows vote.
VOTING_STATUSES = ("valid", "partial")


@dataclass(frozen=True)
class Candidate:
    question_id: str
    candidate_id: int
    text: str
    place: int


@dataclass(frozen=True)
class Question:
    question_id: str
    fields: dict = field(hash=False, compare=True)
    candidates: tuple[Candidate, ...] = ()

    def __post_init__(self):
        if any(c.question_id != self.question_id for c in self.candidates):
            raise ValueError(f"question {self.question_id}: a candidate of another question")
        if [c.place for c in self.candidates] != list(range(len(self.candidates))):
            raise ValueError(f"question {self.question_id}: candidate places are not 0, 1, ... in order")
        ids = [c.candidate_id for c in self.candidates]
        if len(set(ids)) != len(ids):
            raise ValueError(f"question {self.question_id}: a candidate id held twice")
