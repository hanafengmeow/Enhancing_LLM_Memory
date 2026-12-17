"""The prompts of the recognize step (design sections 5 and 6.1): the experiment file names a template of
starts_choice/config/prompts/; scheme A's holds {title}, {year} and {candidate}, scheme B's {title}, {year} and
{candidates} (the window's names on one line, joined by "; " in the order shown, as the names question shows them).
The text is one user message in the model's chat template (shared_core.llm.chat.render_chat), ending where the
answer begins. The question carries the paper's title and year only, never a true author.

Example (scheme B, the names "Bo Park", "Ann Lee", "A. Lee"): the template's last lines become
"Candidate names: Bo Park; Ann Lee; A. Lee" and "Answer:".
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from shared_core.authorship.questions.mc4 import mc_messages
from shared_core.common.config import ConfigError
from shared_core.llm.chat import render_chat

from ..people.results import NAME_SEPARATOR

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "config" / "prompts"
PLACEHOLDERS = {"binary": ("{title}", "{year}", "{candidate}"), "comparative": ("{title}", "{year}", "{candidates}")}


def template_file(name: str) -> Path:
    """The prompt file ``name`` of starts_choice/config/prompts/; ConfigError when there is none."""
    file = PROMPTS_DIR / name
    if not file.is_file():
        raise ConfigError(f"no prompt file {name} in {PROMPTS_DIR}")
    return file


def check_template(file: Path, method: str) -> None:
    """ConfigError unless the template holds each placeholder of ``method`` exactly once and fills without error."""
    text = _read(file)
    wanted = PLACEHOLDERS[method]
    if [text.count(p) for p in wanted] != [1] * len(wanted):
        raise ConfigError(f"{file.name}: a {method} prompt holds {', '.join(wanted)} once each")
    try:
        text.format(**{p.strip("{}"): "x" for p in wanted})
    except (KeyError, IndexError, ValueError) as e:
        raise ConfigError(f"{file.name}: the prompt does not fill ({e!r}); a literal brace is written twice") from None


@lru_cache(maxsize=8)
def _read(file: Path) -> str:
    return file.read_text(encoding="utf-8")


def binary_text(template: Path, fields: dict, candidate: str) -> str:
    """Scheme A's question about one candidate: the template with the paper's title and year and the candidate."""
    return _read(template).format(title=fields["title"], year=fields["year"], candidate=candidate)


def comparative_text(template: Path, fields: dict, shown: list[str]) -> str:
    """Scheme B's question about one window: the names in the order shown, joined by NAME_SEPARATOR on one line."""
    return _read(template).format(title=fields["title"], year=fields["year"], candidates=NAME_SEPARATOR.join(shown))


def chat_prompt(tokenizer, text: str) -> str:
    """The question in the model's chat template as one user message, ending where the answer begins."""
    return render_chat(tokenizer, mc_messages(text))
