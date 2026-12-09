"""V2.1 W7: V1's word art, header wording and sidebar title are back."""
from __future__ import annotations

from textual.widgets import Static

from ares import theme
from tests.helpers import make_app, run, transcript


def in_app(fake, home, workspace, steps, size):
    async def body():
        app = make_app(fake.url, home, workspace)
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.5)
            await steps(app, pilot)
    run(body())


def art_entries(app):
    return [w for w in app.entries.children
            if isinstance(w, Static) and theme.WORD_ART[1][0] in getattr(w.content, "plain", "")]


def test_word_art_header_and_sidebar_title(fake, ares_home, workspace):
    async def steps(app, pilot):
        first = app.entries.children[0].content.plain
        assert first.splitlines()[0] == theme.WORD_ART[0][0]
        assert "ARES CORE" in first and "online" in first and "local grid" in first
        assert transcript(app).index("ARES CORE") < transcript(app).index("SCAN")
        assert app.identity.content.plain.startswith("ARES MODULE: qwen3.5:4b")
        assert "tools online" in app.identity.content.plain
        titles = [str(w.content) for w in app.query(".section-title")]
        assert titles == ["THINKING MODULES"]
        await app.handle_command("/clear")
        await pilot.pause(0.8)
        assert len(art_entries(app)) == 1 and "SESSION DEREZZED" in transcript(app)
    in_app(fake, ares_home, workspace, steps, (200, 50))


def test_narrow_terminal_drops_the_labels(fake, ares_home, workspace):
    async def steps(app, pilot):
        art = art_entries(app)
        assert len(art) == 1 and "ARES CORE" not in art[0].content.plain
        assert "SCAN" in transcript(app) and "POPULATE" in transcript(app)
    in_app(fake, ares_home, workspace, steps, (45, 30))


def test_very_narrow_terminal_still_boots(fake, ares_home, workspace):
    async def steps(app, pilot):
        assert not art_entries(app) and "POPULATE" in transcript(app)
    in_app(fake, ares_home, workspace, steps, (40, 30))
