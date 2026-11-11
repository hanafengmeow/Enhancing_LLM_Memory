"""The question types of the choose step, one file each plus one line in QUESTIONS (code.md: variants). Each module
holds NAME, PROMPT_FILE, MIN_ASKED (the fewest options that make a question), RANKED (the Step 2 run setting that
must name the question's ``rule``: the lists' rules or the people's), check_options and options_of; the
seeded order, the rotations and the numbered text they share are in ../numbered.py. No module reads an answer: the
step records the raw answers only (user, 2026-10-31)."""

from . import lists, names

QUESTIONS = {
    lists.NAME: lists,      # choose ONE of the paper's distinct author lists
    names.NAME: names,      # choose EVERY name that is an author (or none)
}
