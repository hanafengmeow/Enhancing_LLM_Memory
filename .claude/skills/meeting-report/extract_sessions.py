"""Digest of Claude Code session transcripts since a date, for a meeting report (read only).

    python .claude/skills/meeting-report/extract_sessions.py --since 2026-10-15 --out <scratch dir>

For every transcript (one JSONL file per session) under the project's folders in ~/.claude/projects/ with a message
on or after --since, writes <out>/<session id>.txt: per day (US Eastern time), the user's own messages in full
(no tool results, system reminders or task notifications), the assistant's last 3 replies of the day in full and
its other replies cut to 300 characters. Streams each file line by line, so a 200 MB transcript is fine. Prints one
line per session: id, days covered, number of user messages.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

PROJECTS = Path.home() / ".claude" / "projects"
PREFIX = "-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory"
EASTERN = dt.timedelta(hours=-4)    # EDT; good enough to put a message on its day


def text_of(content) -> str | None:
    """The plain text of a message, or None for tool calls and tool results."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    parts = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_result":
            return None
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def is_noise(text: str) -> bool:
    s = text.strip()
    return (not s or (s.startswith("<system-reminder>") and s.endswith("</system-reminder>"))
            or "<task-notification>" in s or s.startswith("[Request interrupted")
            or (s.startswith(("<local-command", "<command-")) and "<command-args>" not in s))


def digest(path: Path, since: str) -> dict[str, list[tuple[str, str, str]]]:
    days: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    seen = set()
    with open(path, "rb") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("type") not in ("user", "assistant") or d.get("isSidechain") or d.get("isMeta"):
                continue
            msg = d.get("message", {})
            key = (d.get("timestamp"), d.get("type"), json.dumps(msg.get("content"))[:300])
            if key in seen:
                continue
            seen.add(key)
            try:
                t = dt.datetime.fromisoformat(d["timestamp"].replace("Z", "+00:00")) + EASTERN
            except (KeyError, ValueError):
                continue
            day = t.strftime("%Y-%m-%d")
            if day < since:
                continue
            text = text_of(msg.get("content"))
            if text is None or is_noise(text):
                continue
            days[day].append(("U" if d["type"] == "user" else "A", t.strftime("%H:%M"), text.strip()))
    return days


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True, help="first day to keep, YYYY-MM-DD (Eastern time)")
    ap.add_argument("--out", required=True, help="a scratch folder for the digests (never inside the repository)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for folder in sorted(PROJECTS.glob(PREFIX + "*")):
        for path in sorted(folder.glob("*.jsonl")):
            if dt.date.fromtimestamp(path.stat().st_mtime).isoformat() < args.since:
                continue
            days = digest(path, args.since)
            if not days:
                continue
            with open(out / f"{path.stem}.txt", "w", encoding="utf-8") as o:
                for day in sorted(days):
                    items = days[day]
                    last3 = {i for i, x in enumerate(items) if x[0] == "A"}
                    last3 = set(sorted(last3)[-3:])
                    o.write(f"\n######## {day}\n")
                    for i, (who, hm, text) in enumerate(items):
                        body = text if who == "U" or i in last3 else text[:300]
                        o.write(f"[{who} {hm}] {body}\n")
            n_user = sum(1 for items in days.values() for x in items if x[0] == "U")
            print(f"{path.stem} ({folder.name.removeprefix(PREFIX) or 'main'}): {min(days)}..{max(days)}, {n_user} user messages")


if __name__ == "__main__":
    main()
