from __future__ import annotations

import pathlib
import re

from textual import events
from textual.widgets import Collapsible

from ares import theme
from ares.widgets import ReplyEntry
from tests.fake_ollama import text_reply, tool_reply
from tests.helpers import idle, make_app, run, submit, transcript

SIZE = (120, 40)
MARKDOWN = (
    "Use List<int> here, in notes.md.\n\n- first item\n- second item\n\n```python\ndef f(x):\n"
    "    return 'str' + str(1)  # note\n```\n\n> a quote\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
    "Inline `code` and [a link](https://example.com)."
)


def scenario(fake, ares_home, workspace, steps, script=()):
    fake.script += list(script)

    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await steps(app, pilot)
    run(body())


def screen_colours(app):
    found = set()
    for strip in app.screen._compositor.render_strips():
        for segment in strip:
            if segment.style and segment.text.strip():
                for colour in (segment.style.color, segment.style.bgcolor):
                    if colour is not None:
                        found.add(colour.get_truecolor().hex.lower())
    return found


def on_palette(colour: str) -> bool:
    """In the palette, or a palette colour dimmed towards a surface it is drawn on."""
    def rgb(value):
        return [int(value[i:i + 2], 16) for i in (1, 3, 5)]
    target = rgb(colour)
    for surface in (theme.BG, theme.SURFACE, theme.SURFACE_ARES):
        base = rgb(surface)
        for entry in theme.PALETTE:
            full = rgb(entry)
            for step in range(0, 101):
                mixed = [base[i] + (full[i] - base[i]) * step / 100 for i in range(3)]
                if all(abs(mixed[i] - target[i]) <= 3 for i in range(3)):
                    return True
    return False


def test_boot_lines_are_real_checks(fake, ares_home, workspace):
    async def steps(app, pilot):
        text = transcript(app)
        assert f"SCAN     ollama at {fake.url} … ok" in text
        assert "TRACK    modules found … 4" in text and "CONNECT  permanence records … 0" in text
        assert "POPULATE module qwen3.5:4b" in text and "tools: read_file, write_file, edit_file, run_shell, web_search, web_fetch" in text
        assert app.title == "ARES"
    scenario(fake, ares_home, workspace, steps)


def test_markdown_reply_keeps_every_character(fake, ares_home, workspace):
    async def steps(app, pilot):
        await submit(app, pilot, "explain")
        await idle(app, pilot)
        entry = app.query_one(ReplyEntry)
        assert entry.text == MARKDOWN and not entry._head.display
        rendered = "\n".join(str(w.content) for w in entry.query("MarkdownParagraph, MarkdownFence Label"))
        assert "List<int>" in rendered and "return 'str' + str(1)  # note" in rendered
        first = entry.query("MarkdownParagraph").first().content
        assert "notes.md" in first.plain and not any("link" in str(span.style) for span in first.spans)
        assert len(entry.query("MarkdownFence")) == 1 and len(entry.query("MarkdownBullet")) == 2
        assert entry._body._open_links is False
    scenario(fake, ares_home, workspace, steps, [text_reply(MARKDOWN)])


def test_every_colour_on_screen_is_on_the_palette(fake, ares_home, workspace):
    (workspace / "long.txt").write_text("".join(f"row {i}\n" for i in range(12)))

    async def steps(app, pilot):
        await submit(app, pilot, "explain")
        await idle(app, pilot)
        await pilot.pause(0.3)
        strays = sorted(c for c in screen_colours(app) if not on_palette(c))
        assert strays == []
    scenario(fake, ares_home, workspace, steps,
             [tool_reply({"name": "read_file", "args": {"path": "long.txt"}}), text_reply(MARKDOWN)])


def test_no_colour_value_outside_the_theme_module():
    source = pathlib.Path(__file__).resolve().parent.parent / "ares"
    for path in source.glob("*.py"):
        if path.name == "theme.py":
            continue
        text = path.read_text()
        assert not re.search(r"#[0-9a-fA-F]{6}\b", text), path.name
        assert not re.search(r"""style=f?["'](bold )?(red|white|yellow|green|blue|orange)\b""", text), path.name


def test_control_characters_and_markup_never_reach_the_terminal(fake, ares_home, workspace):
    (workspace / "[").mkdir()  # so the path reads as a closing markup tag: [/code].txt
    (workspace / "[/code].txt").write_text("fine\n")
    nasty = "wipe\x1b[2K then ‮flip and [/bold] tags"

    async def steps(app, pilot):
        await submit(app, pilot, nasty)
        await idle(app, pilot)
        text = transcript(app)
        assert "\\u001b[2K" in text and "\\u202e" in text and "[/bold] tags" in text
        assert f"SCAN ▸ {workspace / '[/code].txt'}" in text
        shown = "".join(seg.text for strip in app.screen._compositor.render_strips() for seg in strip)
        assert "\x1b" not in shown and "‮" not in shown
    scenario(fake, ares_home, workspace, steps,
             [tool_reply({"name": "read_file", "args": {"path": "[/code].txt"}}), text_reply("Read.")])


def test_long_tool_output_is_folded(fake, ares_home, workspace):
    (workspace / "long.txt").write_text("".join(f"row {i}\n" for i in range(12)))

    async def steps(app, pilot):
        await submit(app, pilot, "read it")
        await idle(app, pilot)
        folded = app.query_one(Collapsible)
        assert str(folded.title) == "output · 13 lines" and folded.collapsed
        assert "row 0\nrow 1" in transcript(app)
    scenario(fake, ares_home, workspace, steps,
             [tool_reply({"name": "read_file", "args": {"path": "long.txt"}}), text_reply("Twelve rows.")])


def test_trace_tools_rescan_and_copy_commands(fake, ares_home, workspace, clipboard):
    async def steps(app, pilot):
        await app.handle_command("/copy")
        assert "Nothing to copy yet." in transcript(app)
        await submit(app, pilot, "hello")
        await idle(app, pilot)
        await app.handle_command("/copy")
        assert clipboard == [app.conv.messages[-1]["content"]]
        assert app.trace_log.display is True  # always there at 100 columns or more
        await app.handle_command("/trace")
        assert app.trace_log.display is False and "TRACE HIDDEN" in transcript(app)
        await app.handle_command("/trace")
        assert app.trace_log.display is True and "TRACE VISIBLE" in transcript(app)
        await app.handle_command("/tools")
        text = transcript(app)
        assert f"Workspace: {workspace}" in text and "run_shell: online" in text
        assert "Module qwen3.5:4b (profiled): holds character best" in text
        fake.models.append("new-module:1b")
        await app.handle_command("/rescan")
        await pilot.pause(0.4)
        assert "new-module:1b" in app.model_names
    scenario(fake, ares_home, workspace, steps)


def test_clear_derezzes_and_keeps_memories(fake, ares_home, workspace):
    async def steps(app, pilot):
        await app.handle_command("/remember stays")
        await submit(app, pilot, "hello")
        await idle(app, pilot)
        await app.handle_command("/clear")
        await pilot.pause(0.7)
        art = theme.word_art(labels=True).plain
        assert transcript(app) == art + "\n· SYSTEM  SESSION DEREZZED — permanence kept"
        assert app.conv.messages == [] and app.state.memories == ["stays"] and not app.busy
        assert not app.query(ReplyEntry)
    scenario(fake, ares_home, workspace, steps)


def test_multi_line_paste_becomes_a_marker_and_is_sent_whole(fake, ares_home, workspace):
    pasted = "def f():\n    return 1\n\nprint(f())"

    async def steps(app, pilot):
        app.prompt.focus()
        await pilot.press(*"fix ")
        app.prompt.post_message(events.Paste(pasted))
        await pilot.pause(0.1)
        assert app.prompt.value == "fix [paste 1: 4 lines]"
        app.prompt.post_message(events.Paste(" now"))
        await pilot.pause(0.1)
        assert app.prompt.value == "fix [paste 1: 4 lines] now"
        await pilot.press("enter")
        await idle(app, pilot)
        assert fake.requests[-1]["messages"][1]["content"] == f"fix {pasted} now"
        app.prompt.value = "an edited [paste 1: 4 line] marker"
        await pilot.press("enter")
        await idle(app, pilot)
        assert fake.requests[-1]["messages"][-1]["content"] == "an edited [paste 1: 4 line] marker"
    scenario(fake, ares_home, workspace, steps)


def test_up_and_down_recall_earlier_prompts(fake, ares_home, workspace):
    async def steps(app, pilot):
        for text in ("one", "two"):
            await submit(app, pilot, text)
            await idle(app, pilot)
        app.prompt.focus()
        await pilot.press("up")
        assert app.prompt.value == "two"
        await pilot.press("up")
        assert app.prompt.value == "one"
        await pilot.press("up")
        assert app.prompt.value == "one"
        await pilot.press("down")
        assert app.prompt.value == "two"
        await pilot.press("down")
        assert app.prompt.value == ""
    scenario(fake, ares_home, workspace, steps)
