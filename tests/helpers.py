from __future__ import annotations

import asyncio
import time
from pathlib import Path

from textual.widgets import Collapsible

from ares import store
from ares.app import AresApp
from ares.widgets import ReplyEntry
from tests.fake_ollama import ANSWER

FULL = "".join(ANSWER)


def make_app(url: str, home: Path, workspace: Path, **kwargs) -> AresApp:
    return AresApp(paths=store.Paths(home), base_url=url, workspace=workspace, **kwargs)


def entry_text(widget) -> str:
    if isinstance(widget, ReplyEntry):
        return "◢ ARES  " + widget.text.strip()
    if isinstance(widget, Collapsible):
        body = widget.query("Contents Static").first()
        return f"[{widget.title}]\n{body.content.plain}"
    return getattr(widget.content, "plain", str(widget.content))


def transcript(app: AresApp) -> str:
    return "\n".join(entry_text(w) for w in app.entries.children)


def roles(app: AresApp) -> list:
    return [m["role"] for m in app.conv.messages]


async def submit(app: AresApp, pilot, text: str) -> None:
    app.prompt.focus()
    app.prompt.value = text
    await pilot.press("enter")
    await pilot.pause(0.05)


async def idle(app: AresApp, pilot, timeout: float = 15) -> None:
    started = time.time()
    await pilot.pause(0.1)
    while app.busy and time.time() - started < timeout:
        await pilot.pause(0.05)
    await pilot.pause(0.1)


def run(coro):
    return asyncio.run(coro)


class RecordingIO:
    """A TurnIO that just remembers what it was told."""

    def __init__(self, approvals=None):
        self.events = []
        self.reply_text = ""
        self.reasoning_text = ""
        self.approvals = list(approvals or [])
        self.requests = []

    def step_started(self, index):
        self.events.append(("step", index))

    def reasoning(self, text):
        self.reasoning_text += text

    def reply(self, text):
        self.reply_text += text

    def reply_rejected(self, reason):
        self.events.append(("rejected", reason))

    def tool_started(self, call):
        self.events.append(("tool_started", call.name))

    def tool_finished(self, call, outcome, text):
        self.events.append(("tool", call.name, outcome, text))

    def note(self, text):
        self.events.append(("note", text))

    def usage(self, usage):
        self.events.append(("usage", usage.prompt_tokens))

    async def approve(self, request):
        self.requests.append(request)
        return self.approvals.pop(0)


async def until(condition, pilot, timeout: float = 8.0) -> None:
    """Wait for something that depends on another process, which may be slow under load."""
    started = time.time()
    while not condition() and time.time() - started < timeout:
        await pilot.pause(0.05)
