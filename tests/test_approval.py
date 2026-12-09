"""The approval screen, driven through the real app with a scripted model."""
from __future__ import annotations

from ares.approval import ApprovalScreen
from tests.fake_ollama import text_reply, tool_reply
from tests.helpers import idle, make_app, roles, run, submit, transcript

SIZE = (120, 40)
WRITE = {"name": "write_file", "args": {"path": "hello.txt", "content": "ARES online\n"}}


async def open_screen(app, pilot, prompt="make the file"):
    await submit(app, pilot, prompt)
    for _ in range(60):
        await pilot.pause(0.05)
        if isinstance(app.screen, ApprovalScreen):
            return app.screen
    raise AssertionError("the approval screen did not open")


async def answer(pilot, text):
    await pilot.pause(0.8)  # past the input lock
    await pilot.press(*text, "enter")
    await pilot.pause(0.2)


def scenario(fake, ares_home, workspace, steps, script):
    fake.script += script

    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await steps(app, pilot)
    run(body())


def test_yes_writes_the_file(fake, ares_home, workspace):
    async def steps(app, pilot):
        screen = await open_screen(app, pilot)
        shown = "\n".join(str(w.content) for w in screen.query("Static"))
        assert "PERMISSION NEEDED: create a file" in shown and str(workspace / "hello.txt") in shown
        assert "+ARES online" in shown and "/always" not in shown
        await answer(pilot, "/yes")
        await idle(app, pilot)
        assert (workspace / "hello.txt").read_text() == "ARES online\n"
        text = transcript(app)
        assert f"PRINT ▸ {workspace / 'hello.txt'}" in text and "PRINTED  Wrote 1 lines to hello.txt" in text
        assert roles(app) == ["user", "assistant", "tool", "assistant"]
    scenario(fake, ares_home, workspace, steps, [tool_reply(WRITE), text_reply("File written.")])


def test_no_with_a_reason_continues_the_turn(fake, ares_home, workspace):
    async def steps(app, pilot):
        await open_screen(app, pilot)
        await answer(pilot, "/no not there")
        await idle(app, pilot)
        assert not (workspace / "hello.txt").exists()
        assert app.conv.messages[2]["content"].startswith("User denied this action. Reason: not there")
        assert app.conv.messages[-1]["content"] == "Understood."
    scenario(fake, ares_home, workspace, steps, [tool_reply(WRITE), text_reply("Understood.")])


def test_escape_denies_and_stops_the_turn(fake, ares_home, workspace):
    async def steps(app, pilot):
        await open_screen(app, pilot)
        await pilot.press("escape")
        await idle(app, pilot)
        assert not isinstance(app.screen, ApprovalScreen) and not app.busy
        assert not (workspace / "hello.txt").exists()
        assert app.conv.messages[2]["content"] == "Interrupted by user."
        assert "HALTED BY USER" in transcript(app) and len(fake.requests) == 1
    scenario(fake, ares_home, workspace, steps, [tool_reply(WRITE), text_reply("never sent")])


def test_anything_else_neither_approves_nor_denies(fake, ares_home, workspace):
    async def steps(app, pilot):
        screen = await open_screen(app, pilot)
        for stray in ("yes", "y", "", "/always", "ok go ahead"):
            await pilot.pause(0.8)
            await pilot.press(*stray, "enter")
            await pilot.pause(0.1)
            assert app.screen is screen and not (workspace / "hello.txt").exists()
        assert "Type /yes or /no." in str(screen.query_one("#approval-feedback").content)
        await answer(pilot, "/yes")
        await idle(app, pilot)
        assert (workspace / "hello.txt").exists()
    scenario(fake, ares_home, workspace, steps, [tool_reply(WRITE), text_reply("Done.")])


def test_keys_typed_before_the_lock_lifts_are_ignored(fake, ares_home, workspace):
    async def steps(app, pilot):
        screen = await open_screen(app, pilot)
        await pilot.press(*"/yes", "enter")  # typed at once, as if already in flight
        await pilot.pause(0.2)
        assert app.screen is screen and not (workspace / "hello.txt").exists()
        await answer(pilot, "/no")
        await idle(app, pilot)
    scenario(fake, ares_home, workspace, steps, [tool_reply(WRITE), text_reply("Fine.")])


def test_always_is_offered_for_reads_and_remembered(fake, ares_home, workspace, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("far away\n")
    read = {"name": "read_file", "args": {"path": str(outside)}}

    async def steps(app, pilot):
        screen = await open_screen(app, pilot, "read it")
        shown = "\n".join(str(w.content) for w in screen.query("Static"))
        assert "read a file outside the workspace" in shown and "/always" in shown
        await answer(pilot, "/always")
        await idle(app, pilot)
        assert app.conv.messages[2]["content"].startswith("far away")
        await submit(app, pilot, "again")
        await idle(app, pilot)
        assert not isinstance(app.screen, ApprovalScreen)
        assert app.conv.messages[-2]["content"].startswith("far away")
    scenario(fake, ares_home, workspace, steps,
             [tool_reply(read), text_reply("Read."), tool_reply(read), text_reply("Read again.")])


def test_credentials_file_asks_with_a_warning(fake, ares_home, workspace):
    (workspace / ".env").write_text("TOKEN=abc\n")

    async def steps(app, pilot):
        screen = await open_screen(app, pilot, "show env")
        shown = "\n".join(str(w.content) for w in screen.query("Static"))
        assert "This looks like a credentials file." in shown
        await answer(pilot, "/no")
        await idle(app, pilot)
    scenario(fake, ares_home, workspace, steps,
             [tool_reply({"name": "read_file", "args": {"path": ".env"}}), text_reply("Denied.")])


def test_the_screen_closes_when_the_app_quits_mid_question(fake, ares_home, workspace):
    async def steps(app, pilot):
        await open_screen(app, pilot)
        await pilot.press("ctrl+c")
        await pilot.pause(0.3)
        assert not app.is_running
    scenario(fake, ares_home, workspace, steps, [tool_reply(WRITE)])


def test_control_characters_in_a_target_are_shown_as_escapes(fake, ares_home, workspace):
    sneaky = {"name": "write_file", "args": {"path": "a‮b\x1b[2K.txt", "content": "x"}}

    async def steps(app, pilot):
        screen = await open_screen(app, pilot)
        target = str(screen.query_one("#approval-target").content)
        assert "\\u202e" in target and "\\u001b" in target and "\x1b" not in target
        await pilot.press("escape")
        await idle(app, pilot)
    scenario(fake, ares_home, workspace, steps, [tool_reply(sneaky)])
