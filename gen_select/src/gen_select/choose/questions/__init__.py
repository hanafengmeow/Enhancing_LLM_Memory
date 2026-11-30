"""The question types of the choose step, one file each plus one line in QUESTIONS (code.md: variants). Each module
holds NAME, PROMPTS (the prompt files of PROMPTS_DIR an experiment may name in ``prompt``), MIN_ASKED (the fewest options that make a question), RANKED (the Step 2 run setting that
must name the question's ``rule``: the lists' rules or the people's), check_options and options_of; the
seeded order, the rotations and the numbered text they share are in the core (shared_core.authorship.questions.numbered). No module reads an answer: the
step records the raw answers only (user, 2026-10-31)."""

from pathlib import Path

from . import lists, names

PROMPTS_DIR = Path(__file__).resolve().parents[4] / "config" / "prompts"

QUESTIONS = {
    lists.NAME: lists,      # choose ONE of the paper's distinct author lists
    names.NAME: names,      # choose EVERY name that is an author (or none)
}
