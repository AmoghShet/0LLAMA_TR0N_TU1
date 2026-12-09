"""V2.1 W6: turns, USER, ARES and the turn's machinery are told apart at a glance."""
from __future__ import annotations

from textual.widgets import Collapsible, Static

from ares import theme
from ares.widgets import ReplyEntry
from tests.fake_ollama import text_reply, tool_reply
from tests.helpers import idle, make_app, run, submit


def styles_of(text):
    return {text.plain[s.start:s.end]: str(s.style) for s in text.spans}


def test_hierarchy(fake, ares_home, workspace):
    (workspace / "long.txt").write_text("".join(f"line {i}\n" for i in range(10)))
    fake.script += [tool_reply({"name": "read_file", "args": {"path": "missing.md"}}),
                    tool_reply({"name": "read_file", "args": {"path": "long.txt"}}),
                    text_reply("Done.")]

    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=(140, 50)) as pilot:
            await pilot.pause(0.4)
            await submit(app, pilot, "read them")
            await idle(app, pilot)
            user = app.query_one(".user-entry", Static)
            assert user.styles.margin.top == 1
            assert user.styles.background.hex.lower() == theme.SURFACE
            assert user.styles.border_left[1].hex.lower() == theme.USER

            reply = app.query_one(ReplyEntry)
            label = reply.query_one(".reply-label", Static)
            assert label.content.plain == "◢ ARES"
            bar = reply.query_one(".reply-body")
            assert bar.styles.border_left[1].hex.lower() == theme.RED
            assert label.region.y < bar.region.y

            steps = list(app.query(".step"))
            # Machinery sits deeper than the reply (margin 2) behind a thin dim gutter; stats have none.
            assert steps and all(s.styles.margin.left == 4 for s in steps)
            gutters = [s for s in steps if not s.has_class("stats")]
            assert all(s.styles.border_left[1].hex.lower() == theme.FRAME for s in gutters)
            assert all(s.styles.border_left[0] == "solid" for s in gutters)
            assert all(s.styles.border_left[0] in ("", "none") for s in steps if s.has_class("stats"))
            assert reply.styles.margin.left == 0 and bar.styles.margin.left == 2
            assert bar.styles.background.hex.lower() == theme.SURFACE_ARES
            scan = next(s for s in steps if isinstance(s, Static) and "SCAN" in s.content.plain)
            assert styles_of(scan.content)["SCAN"] == theme.STEP_RED
            failed = next(s for s in steps if isinstance(s, Static) and "FAILED" in s.content.plain)
            assert theme.AMBER in styles_of(failed.content)["✕ FAILED"]
            assert any(isinstance(s, Collapsible) for s in steps)
            assert any(isinstance(s, Static) and "tok/s" in s.content.plain for s in steps)
    run(body())


def test_surface_is_in_the_palette():
    assert theme.SURFACE in theme.PALETTE
