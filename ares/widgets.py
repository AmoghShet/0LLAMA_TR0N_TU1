"""Widgets used by the transcript and the prompt."""
from __future__ import annotations

import asyncio
import re
from typing import List, Optional

from markdown_it import MarkdownIt
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.content import Content
from textual.widgets import Input, Label, ListItem, Markdown, Static
from textual.widgets._markdown import MarkdownFence

from . import theme

PASTE_MARKER = re.compile(r"\[paste (\d+): \d+ lines\]")


class ModelItem(ListItem):
    def __init__(self, model_name: str) -> None:
        super().__init__(Label(Text(model_name)))
        self.model_name = model_name


class PlainFence(MarkdownFence):
    """A code block without syntax colours, which CSS cannot reach."""

    @classmethod
    def highlight(cls, code: str, language: str) -> Content:
        return Content(code)


class ReplyMarkdown(Markdown):
    BLOCKS = {**Markdown.BLOCKS, "fence": PlainFence, "code_block": PlainFence}


def _parser() -> MarkdownIt:
    # Raw HTML off: otherwise "List<int>" in prose loses "<int>". Auto-linking off:
    # otherwise a file name such as "notes.md" is drawn as a web link.
    return MarkdownIt("gfm-like").disable(["html_block", "html_inline", "linkify"])


class ReplyEntry(Vertical):
    """One ARES reply: label, streamed Markdown body, and a write-head while it streams."""

    def __init__(self) -> None:
        super().__init__(classes="reply")
        self.text = ""
        self._fragments: asyncio.Queue = asyncio.Queue()
        self._body = ReplyMarkdown(open_links=False, parser_factory=_parser)
        self._head = Static(Text(theme.WRITE_HEAD, style=theme.HOT), classes="write-head")

    def compose(self) -> ComposeResult:
        yield Static(Text("◢ ARES", style=f"bold {theme.RED}"), classes="reply-label")
        with Vertical(classes="reply-body"):
            yield self._body
            yield self._head

    def on_mount(self) -> None:
        # A worker Textual owns: it is cancelled with the widget, so nothing here can
        # outlive the app or hold its shutdown open (loose tasks did both).
        self.run_worker(self._pump_fragments(), exclusive=True)

    def write(self, fragment: str) -> None:
        self.text += fragment
        self._fragments.put_nowait(theme.visible(fragment))

    def close(self) -> None:
        self._fragments.put_nowait(None)

    async def _pump_fragments(self) -> None:
        stream = None
        while True:
            fragment = await self._fragments.get()
            if fragment is None:
                break
            # Created only once there is content: Textual raises if a stream is
            # stopped before anything was awaited on it.
            if stream is None:
                stream = Markdown.get_stream(self._body)
            await stream.write(fragment)
        if stream is not None:
            await stream.stop()
        self._head.display = False


class PromptInput(Input):
    """The prompt box: multi-line pastes become markers, Up and Down recall earlier prompts."""

    BINDINGS = [
        Binding("up", "history(-1)", show=False),
        Binding("down", "history(1)", show=False),
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.pastes: List[str] = []
        self.history: List[str] = []
        self._cursor: Optional[int] = None

    def _take_paste(self, text: str) -> bool:
        lines = text.splitlines()
        if len(lines) <= 1:
            return False
        self.pastes.append(text)
        start, end = self.selection
        self.replace(f"[paste {len(self.pastes)}: {len(lines)} lines]", start, end)
        return True

    def _on_paste(self, event: events.Paste) -> None:
        # Textual runs the stock handler itself for single-line pastes; calling it here
        # would insert them twice.
        if self._take_paste(event.text):
            event.prevent_default()
            event.stop()

    def action_paste(self) -> None:
        if not self._take_paste(self.app.clipboard):
            super().action_paste()

    def expand(self, text: str) -> str:
        """Replace intact paste markers with what was pasted."""
        def original(match: re.Match) -> str:
            index = int(match.group(1)) - 1
            return self.pastes[index] if 0 <= index < len(self.pastes) else match.group(0)
        return PASTE_MARKER.sub(original, text)

    def receiving(self, meter: str) -> None:
        """While voice input runs, the box itself shows it: hot border, live meter, keys."""
        self.add_class("-receiving")
        self.border_title = Text.assemble(("● RECEIVING ", f"bold {theme.HOT}"), (meter, theme.HOT))
        self.border_subtitle = Text("ctrl+r finish · esc cancel", style=theme.MUTED)

    def received(self, outcome: str) -> None:
        """`outcome` stays on the border until the next key; empty clears it."""
        self.remove_class("-receiving")
        self.border_title = None
        self.border_subtitle = Text(outcome, style=theme.HOT) if outcome else None

    def on_key(self, event: events.Key) -> None:
        if not self.has_class("-receiving") and self.border_subtitle:
            self.border_subtitle = None

    def remember(self, text: str) -> None:
        if text and (not self.history or self.history[-1] != text):
            self.history.append(text)
        self._cursor = None

    def action_history(self, step: int) -> None:
        if not self.history:
            return
        position = len(self.history) if self._cursor is None else self._cursor
        position = max(0, min(len(self.history), position + step))
        self._cursor = None if position == len(self.history) else position
        self.value = "" if self._cursor is None else self.history[position]
        self.cursor_position = len(self.value)
