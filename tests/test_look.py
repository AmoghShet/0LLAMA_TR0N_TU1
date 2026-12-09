"""V2.2 L2: look B is the only look - gauge, panels, violet uplink, dim scrollbars."""
from __future__ import annotations

import httpx
from textual.widgets import Collapsible

from ares import theme, web
from tests.fake_ollama import text_reply, tool_reply
from tests.helpers import idle, make_app, run, submit, transcript


def contrast(a, b):
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    high, low = sorted((lum(a), lum(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_text_colours_are_readable_and_uplink_is_not_the_users_colour():
    for colour in (theme.STEP_RED, theme.VIOLET, theme.RED, theme.HOT, theme.MUTED):
        assert contrast(colour, theme.BG) >= 4.5, colour
    assert contrast(theme.RED, theme.SURFACE_ARES) >= 4.5
    import colorsys
    hue = lambda h: colorsys.rgb_to_hsv(*[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])[0] * 360
    assert abs(hue(theme.VIOLET) - hue(theme.USER)) > 45  # untrusted web text must not pass for the User


def test_context_meter_carries_the_level():
    calm = theme.context_meter(2000, 8192, masking=False)
    hot = theme.context_meter(5000, 8192, masking=False)
    full = theme.context_meter(7000, 8192, masking=True)
    assert calm.plain.startswith("CONTEXT ") and "24%" in calm.plain and "2.0k/8.2k" in calm.plain
    assert calm.plain.count("█") + calm.plain.count("░") == 12
    styles = lambda t: {str(s.style) for s in t.spans}
    assert f"bold {theme.BODY}" in styles(calm) and f"bold {theme.HOT}" in styles(hot)
    assert f"bold {theme.AMBER}" in styles(full) and "/compact" in full.plain and "/compact" not in hot.plain


def test_scrollbars_are_thin_and_dim():
    assert "scrollbar-size-vertical: 1;" in theme.CSS and f"scrollbar-color: {theme.FRAME} 70%;" in theme.CSS


def test_sources_fold_and_web_steps_are_tagged(fake, ares_home, workspace, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    monkeypatch.setattr(web, "TRANSPORT", httpx.MockTransport(lambda r: httpx.Response(200, json={"results": [
        {"title": "T", "url": "https://docs.example/a", "content": "c"}]})))
    fake.script += [tool_reply({"name": "web_search", "args": {"query": "grid"}}), text_reply("Done.")]

    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.4)
            await submit(app, pilot, "search the web for the grid")
            await idle(app, pilot)
            fold = next(w for w in app.entries.children if isinstance(w, Collapsible))
            assert str(fold.title) == "UPLINK ▸ 1 sources via Tavily" and fold.collapsed
            assert fold.has_class("uplink") and fold.has_class("step")
            step = next(w for w in app.entries.children
                        if not isinstance(w, Collapsible) and "UPLINK ▸" in getattr(w.content, "plain", ""))
            assert step.has_class("uplink") and step.styles.border_left[1].hex.lower() == theme.VIOLET
            assert any(w.has_class("stats") for w in app.entries.children)
            assert "https://docs.example/a" in transcript(app)
    run(body())
