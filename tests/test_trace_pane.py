"""V2.1 W5: the TRACE pane is always there when the window is wide enough, and says why when idle."""
from __future__ import annotations

from tests.fake_ollama import text_reply, tool_reply
from tests.helpers import idle, make_app, run, submit, transcript

WIDE = (140, 40)


def in_app(fake, home, workspace, steps, size=WIDE, script=(), **kwargs):
    fake.script += list(script)

    async def body():
        app = make_app(fake.url, home, workspace, **kwargs)
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.4)
            await steps(app, pilot)
    run(body())


def trace(app):
    return app.trace_text.content.plain


def test_visible_for_a_module_with_reasoning_off(fake, ares_home, workspace):
    async def steps(app, pilot):
        assert app.trace_log.display
        assert "reasoning offline" in trace(app) and "/think on" in trace(app)
        assert "slower" in trace(app)
    in_app(fake, ares_home, workspace, steps)


def test_visible_for_a_module_without_a_reasoning_mode(fake, ares_home, workspace):
    async def steps(app, pilot):
        assert app.trace_log.display and "no reasoning mode" in trace(app)
    in_app(fake, ares_home, workspace, steps, model="ibm/granite4:3b-h")


def test_reasoning_module_streams_its_reasoning(fake, ares_home, workspace):
    async def steps(app, pilot):
        await app.handle_command("/think on")
        assert "model reasoning — unverified" in trace(app)
        await submit(app, pilot, "THINK hello")
        await idle(app, pilot)
        assert "Weighing the [options] now." in trace(app)
    in_app(fake, ares_home, workspace, steps)


def test_tool_steps_are_listed_as_they_happen(fake, ares_home, workspace):
    (workspace / "notes.txt").write_text("alpha\n")
    script = [tool_reply({"name": "read_file", "args": {"path": "notes.txt"}}),
              tool_reply({"name": "read_file", "args": {"path": "missing.txt"}}),
              text_reply("Done.")]

    async def steps(app, pilot):
        await submit(app, pilot, "read it")
        await idle(app, pilot)
        lines = trace(app).splitlines()
        assert any("SCAN" in line and "notes.txt" in line and "ok" in line for line in lines)
        assert any("SCAN" in line and "missing.txt" in line and "failed" in line for line in lines)
    in_app(fake, ares_home, workspace, steps, script=script, model="ibm/granite4:3b-h")


def test_hidden_when_narrow_and_toggled_by_command(fake, ares_home, workspace):
    async def steps(app, pilot):
        await app.handle_command("/trace")
        assert not app.trace_log.display and "TRACE HIDDEN" in transcript(app)
        await app.handle_command("/trace")
        assert app.trace_log.display and "TRACE VISIBLE" in transcript(app)
    in_app(fake, ares_home, workspace, steps)

    async def narrow(app, pilot):
        assert not app.trace_log.display
    in_app(fake, ares_home, workspace, narrow, size=(99, 40))
