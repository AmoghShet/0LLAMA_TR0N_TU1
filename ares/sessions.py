"""Saved sessions: every conversation written as it happens, so it can be listed, resumed or exported.

One JSONL file per session under the data folder (which no tool may read). Records:
  {"kind": "header", "started", "module", "sector"}           first line
  {"kind": "messages", "messages": [...]}                       appended to the conversation
  {"kind": "replace", "messages": [...]}                        the conversation after /compact
  {"kind": "screen", "role", "text", "spans", "title"?}         what was shown, to redraw it
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.text import Text

from . import store

TITLE_CHARS = 60
SCREEN_ROLES = ("user", "reply", "step", "fold", "system")


class SessionError(Exception):
    """A session file that cannot be used. Reported and skipped, never fatal."""


def sessions_dir(data_dir: Path) -> Path:
    return data_dir / "sessions"


def _spans(text: Text) -> List[List[Any]]:
    return [[span.start, span.end, str(span.style)] for span in text.spans]


def restore_text(plain: str, spans: List[List[Any]]) -> Text:
    """Rebuilt from plain text and style spans; nothing in the text is ever read as markup."""
    text = Text(plain)
    for start, end, style in spans:
        text.stylize(style, start, end)
    return text


class SessionLog:
    """Appends one session's records. The file is created with the first record."""

    def __init__(self, path: Path, header: Dict[str, Any], saved: int = 0, generation: int = 0) -> None:
        self.path = path
        self._header: Optional[Dict[str, Any]] = header
        self._saved = saved
        self._generation = generation

    @classmethod
    def new(cls, data_dir: Path, module: str, sector: str) -> "SessionLog":
        stamp = time.strftime("%Y-%m-%d-%H%M%S")
        path = sessions_dir(data_dir) / f"{stamp}-{uuid.uuid4().hex[:6]}.jsonl"
        return cls(path, {"kind": "header", "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                          "module": module, "sector": sector})

    @classmethod
    def reopen(cls, path: Path, messages: int, generation: int) -> "SessionLog":
        """Continue a resumed session in its own file."""
        return cls(path, {}, messages, generation)

    def _write(self, record: Dict[str, Any]) -> None:
        store.private_dir(self.path.parent)
        with store.open_private(self.path, "a") as handle:
            if self._header:
                handle.write(json.dumps(self._header, ensure_ascii=False) + "\n")
                self._header = None
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def screen(self, role: str, text: Text, title: str = "") -> None:
        record: Dict[str, Any] = {"kind": "screen", "role": role, "text": text.plain, "spans": _spans(text)}
        if title:
            record["title"] = title
        self._write(record)

    def sync(self, messages: List[Dict[str, Any]], generation: int) -> None:
        """Write what the conversation gained since the last sync; all of it after a /compact."""
        if generation != self._generation:
            self._write({"kind": "replace", "messages": messages})
        elif len(messages) > self._saved:
            self._write({"kind": "messages", "messages": messages[self._saved:]})
        self._saved = len(messages)
        self._generation = generation


@dataclass
class Saved:
    path: Path
    started: str
    module: str
    sector: str
    messages: List[Dict[str, Any]] = field(default_factory=list)
    screen: List[Dict[str, Any]] = field(default_factory=list)
    generation: int = 0

    @property
    def user_texts(self) -> List[str]:
        return [entry["text"] for entry in self.screen if entry["role"] == "user"]

    @property
    def title(self) -> str:
        first = self.user_texts[0] if self.user_texts else "(no message)"
        first = " ".join(first.split()).removeprefix("▷ USER").strip()
        return first if len(first) <= TITLE_CHARS else first[:TITLE_CHARS - 1] + "…"

    @property
    def turns(self) -> int:
        return len(self.user_texts)


def load(path: Path) -> Saved:
    try:
        lines = path.read_text().splitlines()
        header = json.loads(lines[0])
        if header.get("kind") != "header":
            raise ValueError("the first line is not a header")
        saved = Saved(path, str(header["started"]), str(header["module"]), str(header["sector"]))
        for line in lines[1:]:
            record = json.loads(line)
            kind = record["kind"]
            if kind == "messages":
                saved.messages.extend(record["messages"])
            elif kind == "replace":
                saved.messages = list(record["messages"])
                saved.generation += 1
            elif kind == "screen":
                if record["role"] not in SCREEN_ROLES:
                    raise ValueError(f"unknown screen role {record['role']!r}")
                saved.screen.append(record)
            else:
                raise ValueError(f"unknown record {kind!r}")
        return saved
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise SessionError(f"{path.name} is damaged ({type(exc).__name__}: {exc})") from None


def list_saved(data_dir: Path, query: str = "") -> Tuple[List[Saved], List[str]]:
    """Newest first, filtered by words in the title or the User's messages; damaged files reported."""
    found, problems = [], []
    folder = sessions_dir(data_dir)
    if not folder.exists():
        return [], []
    words = query.casefold().split()
    for path in sorted(folder.glob("*.jsonl"), reverse=True):
        try:
            saved = load(path)
        except SessionError as error:
            problems.append(str(error))
            continue
        haystack = " ".join(saved.user_texts).casefold()
        if all(word in haystack for word in words):
            found.append(saved)
    return found, problems


def as_markdown(saved: Saved) -> str:
    lines = [f"# ARES session {saved.started}", "", f"Module: {saved.module} · Sector: {saved.sector}", ""]
    for entry in saved.screen:
        role, text = entry["role"], entry["text"]
        if role == "user":
            lines += [f"**User:** {text.removeprefix('▷ USER').strip()}", ""]
        elif role == "reply":
            lines += ["**ARES:**", "", text, ""]
        elif role == "fold":
            lines += [f"> {entry.get('title', '')}", ""]
        elif role == "step":
            lines += ["> " + line for line in text.splitlines()] + [""]
    return "\n".join(lines).rstrip() + "\n"
