"""V2.1 W3: while ARES is receiving, the prompt box carries the state and the level meter."""
from __future__ import annotations

from ares import theme
from tests.helpers import transcript, until
from tests.test_voice import SPEAK, helper, scenario

SILENT = '''#!/usr/bin/env python3
import json, sys
print(json.dumps({"type": "level", "db": -60.0}), flush=True)
for line in sys.stdin:
    if line.strip() == "stop":
        break
print(json.dumps({"type": "done"}), flush=True)
'''


def title(app):
    return app.prompt._border_title.plain if app.prompt._border_title else ""


def subtitle(app):
    return app.prompt._border_subtitle.plain if app.prompt._border_subtitle else ""


def test_receiving_state_lives_on_the_prompt_box(fake, ares_home, workspace, monkeypatch, tmp_path):
    helper(monkeypatch, tmp_path, SPEAK)

    async def steps(app, pilot):
        before = len(app.entries.children)
        await pilot.press("ctrl+r")
        await until(lambda: app.prompt.value.endswith("and mo"), pilot)
        assert title(app).startswith("● RECEIVING ") and any(c in title(app) for c in "▁▂▃▄▅▆▇█")
        assert subtitle(app) == "ctrl+r finish · esc cancel"
        assert app.prompt.has_class("-receiving")
        assert "RECEIVING" not in app.activity.content.plain
        await pilot.press("ctrl+r")
        await until(lambda: not app.listening, pilot)
        await pilot.pause(0.1)
        assert title(app) == "" and subtitle(app) == "HEARD — Enter to send"
        assert not app.prompt.has_class("-receiving")
        assert len(app.entries.children) == before and "HEARD" not in transcript(app)
        await pilot.press("x")
        assert subtitle(app) == ""
    scenario(fake, ares_home, workspace, steps)


def test_nothing_heard_is_said_on_the_box(fake, ares_home, workspace, monkeypatch, tmp_path):
    helper(monkeypatch, tmp_path, SILENT)

    async def steps(app, pilot):
        await pilot.press("ctrl+r")
        await until(lambda: "RECEIVING" in title(app), pilot)
        await pilot.press("ctrl+r")
        await until(lambda: not app.listening, pilot)
        await pilot.pause(0.1)
        assert subtitle(app) == "NOTHING HEARD" and "HEARD" not in transcript(app)
    scenario(fake, ares_home, workspace, steps)


def test_cancel_clears_the_box(fake, ares_home, workspace, monkeypatch, tmp_path):
    helper(monkeypatch, tmp_path, SPEAK)

    async def steps(app, pilot):
        await pilot.press("ctrl+r")
        await until(lambda: "RECEIVING" in title(app), pilot)
        await pilot.press("escape")
        await until(lambda: not app.listening, pilot)
        await pilot.pause(0.1)
        assert title(app) == "" and subtitle(app) == "" and not app.prompt.has_class("-receiving")
    scenario(fake, ares_home, workspace, steps)


def test_receiving_border_uses_the_hot_colour():
    assert f"#prompt-input.-receiving {{ border: solid {theme.HOT}; }}" in theme.CSS
