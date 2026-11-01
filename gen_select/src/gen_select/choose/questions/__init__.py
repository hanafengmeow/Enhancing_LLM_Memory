"""The question types of the choose step, one file each plus one line in QUESTIONS (code.md: variants). Each module
holds NAME, PROMPT_FILE, MIN_ASKED (the fewest options that make a question) and check_options, n_candidates,
options_of, parse, pick, unasked; the orders, the numbers and the votes they share are in ../numbered.py."""

from . import lists, names

QUESTIONS = {
    lists.NAME: lists,      # choose ONE of the paper's distinct author lists
    names.NAME: names,      # choose EVERY name that is an author (or none)
}
