"""Deterministic field parsers and BibTeX readouts for format_changing."""

from __future__ import annotations

import json
import re

PARSE_STATUSES = ("clean", "unclosed_eos", "truncated_recovered", "fallback_raw", "placeholder", "empty")

BIBTEX_FORMATS = ("bib0", "bib3", "bib3chat")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_JSON_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_ECHO_PREFIX_RE = re.compile(r"^(?:authors|answer)\s*:\s*", re.IGNORECASE)
_JSON_STRING_RE = re.compile(r'"((?:\\.|[^"\\])*)"')
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
_WIKI_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_WIKI_DELIMS = ("\n}}", "}}", "\n|", "\n")

# Verbatim from reference formats.py.
_LATEX_LETTERS = {
    "ss": "ss", "o": "o", "O": "O", "l": "l", "L": "L", "i": "i", "j": "j",
    "aa": "a", "AA": "A", "ae": "ae", "AE": "AE", "oe": "oe", "OE": "OE",
}


def strip_latex(text: str) -> str:
    """Drop LaTeX accents and braces: "L{\\'e}on" -> "Leon", "{\\v{S}}ar{\\'\\i}k" -> "Sarik".
    The matcher compares ASCII-folded names, so dropping an accent loses nothing."""
    text = re.sub(r"\\(ss|aa|AA|ae|AE|oe|OE|o|O|l|L|i|j)(?![A-Za-z])", lambda m: _LATEX_LETTERS[m.group(1)], text)
    text = re.sub(r"\\[`'^\"~=.]", "", text)
    text = re.sub(r"\\[uvHtcdbkr](?:\s+|(?=\{))", "", text)
    text = text.replace("{", "").replace("}", "").replace("~", " ")
    return " ".join(text.split())


def bibtex_field(text: str) -> tuple[str, bool]:
    """Scan up to the first closing brace at depth 0, returning (field_text, found_brace)."""
    depth = 0
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[:i], True
            depth -= 1
    return text, False


def bibtex_field_text(text: str) -> str:
    """The author field: everything up to the first closing brace at depth 0."""
    return bibtex_field(text)[0]


def parse_bibtex_authors_body(body: str) -> list[str]:
    """BibTeX names ("Last, First and Last, Jr., First and others") as "First Last"."""
    names = []
    for part in re.split(r"\s+and\s+", body.strip()):
        part = part.strip().strip(",").strip()
        if not part or part.lower() == "others":
            continue
        pieces = [p.strip() for p in part.split(",")]
        if len(pieces) == 2 and pieces[1]:
            part = f"{pieces[1]} {pieces[0]}"
        elif len(pieces) == 3 and pieces[2]:
            part = f"{pieces[2]} {pieces[0]} {pieces[1]}"
        names.append(" ".join(part.split()))
    return names


def parse_bibtex_authors(text: str) -> list[str]:
    """Parse BibTeX author field text into a list of "First Last" strings."""
    return parse_bibtex_authors_body(strip_latex(bibtex_field_text(text)).strip())


def popqa_bibtex_readouts(trimmed_text: str) -> dict[str, str]:
    """Return both deterministic BibTeX readouts for PopQA diagnostic scoring."""
    raw_field = strip_latex(bibtex_field_text(trimmed_text)).strip()
    return {"parsed_bibtex_names": "; ".join(parse_bibtex_authors_body(raw_field)), "raw_bibtex_field": raw_field}


def _classify_status(val: str, *, raw_check: str = "", closed: bool, finish_reason: str, fallback: bool = False) -> str:
    if "<NAME>" in raw_check or "<NAME>" in val:
        return "placeholder"
    if val == "":
        return "empty"
    if fallback:
        return "fallback_raw"
    if closed:
        return "clean"
    return "unclosed_eos" if finish_reason == "stop" else "truncated_recovered"


def _sanitize_surrogates(text: str) -> tuple[str, bool]:
    """Escape any lone UTF-16 surrogate code points so UTF-8 encoding always succeeds."""
    if not any(0xD800 <= ord(ch) <= 0xDFFF for ch in text):
        return text, False
    return "".join(f"\\u{ord(ch):04x}" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in text), True


def _unescape_json_string(raw: str, *, allow_dangling: bool) -> tuple[str, bool]:
    """Best-effort JSON string unescaper. Never raises; returns (decoded, had_malformed_escape)."""
    out: list[str] = []
    fallback, i, n = False, 0, len(raw)
    while i < n:
        if raw[i] != "\\":
            out.append(raw[i])
            i += 1
            continue
        if i + 1 >= n:
            fallback = fallback or (not allow_dangling)
            break
        nxt = raw[i + 1]
        if nxt in _JSON_ESCAPES:
            out.append(_JSON_ESCAPES[nxt])
            i += 2
        elif nxt == "u":
            rem = raw[i + 2 : i + 6]
            if len(rem) < 4:
                if allow_dangling and all(c in _HEX_DIGITS for c in rem):
                    break
                fallback = True
                out.append("\\u" + rem)
                i += 2 + len(rem)
            elif all(c in _HEX_DIGITS for c in rem):
                code = int(rem, 16)
                low_hex = raw[i + 8 : i + 12]
                if (
                    0xD800 <= code <= 0xDBFF
                    and raw[i + 6 : i + 8] == "\\u"
                    and len(low_hex) == 4
                    and all(c in _HEX_DIGITS for c in low_hex)
                    and 0xDC00 <= int(low_hex, 16) <= 0xDFFF
                ):
                    out.append(chr(0x10000 + ((code - 0xD800) << 10) + (int(low_hex, 16) - 0xDC00)))
                    i += 12
                elif 0xD800 <= code <= 0xDFFF:
                    fallback = True
                    out.append("\\u" + rem)
                    i += 6
                else:
                    out.append(chr(code))
                    i += 6
            else:
                fallback = True
                out.append("\\u" + rem)
                i += 6
        else:
            fallback = True
            out.append("\\" + nxt)
            i += 2
    return "".join(out), fallback


def _extract_json_array(stripped: str) -> tuple[str, bool]:
    try:
        obj, _ = json.JSONDecoder().raw_decode(stripped)
        if isinstance(obj, list):
            return _sanitize_surrogates("; ".join(str(x).strip() for x in obj if str(x).strip()))
    except ValueError:
        pass
    parts, had_fallback = [], False
    for match in _JSON_STRING_RE.finditer(stripped):
        decoded, bad = _unescape_json_string(match.group(1), allow_dangling=False)
        had_fallback = had_fallback or bad
        if decoded.strip():
            parts.append(decoded.strip())
    cleaned, replaced = _sanitize_surrogates("; ".join(parts))
    return cleaned, had_fallback or replaced


def _find_unescaped_quote(text: str) -> int | None:
    i, n = 0, len(text)
    while i < n:
        if text[i] == "\\":
            i += 2
        elif text[i] == '"':
            return i
        else:
            i += 1
    return None


def _split_unescaped_pipes(line: str) -> list[str]:
    cells: list[str] = []
    start, i, n = 0, 0, len(line)
    while i < n:
        if line[i] == "\\":
            i += 2
            continue
        if line[i] == "|":
            cells.append(line[start:i])
            start = i + 1
        i += 1
    cells.append(line[start:])
    return cells


def _extract_json(trimmed_text: str, finish_reason: str, matched_stop_str: str | None) -> tuple[str, str]:
    stripped_left = trimmed_text.lstrip()
    if stripped_left.startswith("["):
        val, arr_fallback = _extract_json_array(stripped_left)
        return val, _classify_status(val, raw_check=trimmed_text, closed=False, finish_reason=finish_reason, fallback=arr_fallback or True)
    quote_pos = _find_unescaped_quote(trimmed_text)
    if quote_pos is not None:
        raw_val, closed = trimmed_text[:quote_pos], True
    elif matched_stop_str is not None:
        raw_val, closed = trimmed_text, True
    else:
        raw_val, closed = trimmed_text, False
    decoded, fallback = _unescape_json_string(raw_val, allow_dangling=not closed)
    cleaned, replaced = _sanitize_surrogates(decoded)
    val = cleaned.strip()
    return val, _classify_status(val, closed=closed, finish_reason=finish_reason, fallback=fallback or replaced)


def _extract_md_table(trimmed_text: str, finish_reason: str, matched_stop_str: str | None) -> tuple[str, str]:
    line = trimmed_text.split("\n", 1)[0]
    fallback = line.lstrip().startswith("|")
    cells = _split_unescaped_pipes(line)
    stop_has_pipe = matched_stop_str is not None and "|" in matched_stop_str
    if fallback:
        val, closed = "", stop_has_pipe
        for idx in range(1, len(cells)):
            candidate = cells[idx].replace(r"\|", "|").strip()
            if candidate:
                val = candidate
                closed = stop_has_pipe or (idx < len(cells) - 1)
                break
    else:
        val = cells[0].replace(r"\|", "|").strip()
        closed = stop_has_pipe or len(cells) > 1
    return val, _classify_status(val, closed=closed, finish_reason=finish_reason, fallback=fallback)


def _extract_wiki_infobox(trimmed_text: str, finish_reason: str, matched_stop_str: str | None, *, task: str) -> tuple[str, str]:
    positions = [trimmed_text.find(d) for d in _WIKI_DELIMS if d in trimmed_text]
    closed = (matched_stop_str is not None) or bool(positions)
    cut = trimmed_text[: min(positions)] if positions else trimmed_text
    cleaned = _WIKI_LINK_RE.sub(r"\1", cut).replace("'''", "").replace("''", "")
    sep = "; " if task == "paper" else ", "
    val = _WIKI_BR_RE.sub(sep, cleaned).strip()
    return val, _classify_status(val, raw_check=cut, closed=closed, finish_reason=finish_reason)


def extract_field(
    fmt: str, trimmed_text: str, finish_reason: str, matched_stop_str: str | None, *,
    task: str = "paper", wrapper: str | None = None,
) -> tuple[str, str]:
    """Extract answer text and parse status without ever raising or dropping a row."""
    if fmt in ("nl", "chat0", "chat3"):
        effective_wrapper = wrapper if fmt == "nl" else (wrapper or "chat")
        val = trimmed_text.split("\n", 1)[0].strip() if effective_wrapper == "raw" else trimmed_text.strip()
        return val, _classify_status(val, closed=(finish_reason != "length"), finish_reason=finish_reason)
    if fmt in ("kv", "list3", "list3_bibnames"):
        line = trimmed_text.split("\n", 1)[0].strip()
        if fmt == "kv":
            match = _ECHO_PREFIX_RE.match(line)
            fallback, val = match is not None, (line[match.end() :] if match is not None else line).strip()
        else:
            fallback, body = False, line.rstrip(".").strip()
            val = "; ".join(parse_bibtex_authors_body(strip_latex(body).strip())) if fmt == "list3_bibnames" else body
        return val, _classify_status(val, raw_check=line, closed=(finish_reason != "length"), finish_reason=finish_reason, fallback=fallback)
    if fmt == "json":
        return _extract_json(trimmed_text, finish_reason, matched_stop_str)
    if fmt == "md_table":
        return _extract_md_table(trimmed_text, finish_reason, matched_stop_str)
    if fmt == "wiki_infobox":
        return _extract_wiki_infobox(trimmed_text, finish_reason, matched_stop_str, task=task)
    if fmt in BIBTEX_FORMATS:
        field, found_brace = bibtex_field(trimmed_text)
        closed = (matched_stop_str is not None) or found_brace
        val = "; ".join(parse_bibtex_authors_body(strip_latex(field).strip()))
        return val, _classify_status(val, raw_check=field, closed=closed, finish_reason=finish_reason)
    raise ValueError(f"unknown format {fmt!r}")
