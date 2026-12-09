"""V2.1 W1: a read-only sector is stated to the module and the User, and /sector rebinds it."""
from __future__ import annotations

from pathlib import Path

from ares import theme
from ares.prompt import build_system_prompt
from tests.helpers import make_app, run, submit, transcript

SIZE = (200, 40)
HOME = Path.home().resolve()


def prompt(tools=True, write_tools=True):
    return build_system_prompt(memories=[], workspace="/w", today="2026-12-09", tools=tools,
                               write_tools=write_tools)


def test_prompt_states_read_only_as_one_plain_fact():
    """Review R5: one fact beside the date, no capitals and no quoted reply to repeat."""
    text = prompt(write_tools=False)
    fact = ("This sector is read-only: files cannot be created or changed here, and only read-only "
            "commands run. /sector <folder> binds a writable one.")
    assert fact in text and text.index("Current date") < text.index(fact)
    assert "WRITE ACCESS" not in text and "Reply" not in text.split("Current date")[1]
    assert "This sector is read-only" not in prompt(write_tools=True)


def test_prompt_forbids_invented_addresses_in_every_tool_session():
    for write_tools in (True, False):
        assert "Never invent an address" in prompt(write_tools=write_tools)


def test_prompt_for_a_module_without_tools_says_it_has_none():
    text = prompt(tools=False)
    assert "This module has no tools" in text and "This sector is read-only" not in text


def in_app(fake, home, workspace, steps, **kwargs):
    async def body():
        app = make_app(fake.url, home, workspace, **kwargs)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await steps(app, pilot)
    run(body())


def header(app):
    return app.identity.content


def amber_spans(text):
    return [text.plain[s.start:s.end] for s in text.spans if theme.AMBER in str(s.style)]


def test_read_only_boot_is_impossible_to_miss(fake, ares_home):
    async def steps(app, pilot):
        line = header(app)
        assert "READ-ONLY" in amber_spans(line)[0] and "tools online" not in line.plain
        assert "read tools only" in line.plain
        notice = next(w.content for w in app.entries.children
                      if "IS READ-ONLY" in getattr(w.content, "plain", ""))
        assert "/sector <folder>" in notice.plain and amber_spans(notice)
        assert "This sector is read-only" in app.conv.system[True]
    in_app(fake, ares_home, HOME, steps)


def test_writable_sector_header_says_tools_online(fake, ares_home, workspace):
    async def steps(app, pilot):
        line = header(app)
        assert "tools online" in line.plain and "READ-ONLY" not in line.plain
        assert not amber_spans(line)
    in_app(fake, ares_home, workspace, steps)


def test_module_without_tools_is_never_shown_with_tools(fake, ares_home, workspace):
    async def steps(app, pilot):
        assert "chat only" in header(app).plain and "tools online" not in header(app).plain
        assert "tools: none (chat only)" in transcript(app)
        assert "/switch model ibm/granite4:3b-h (most reliable at short tasks)" in transcript(app)
        assert "/switch model qwen3.5:4b (best in character and at multi-step work)" in transcript(app)
        assert "read_file, write_file" not in transcript(app)
    in_app(fake, ares_home, workspace, steps, model="ghost:1b")


def test_sector_binds_a_project_folder_and_starts_fresh(fake, ares_home, workspace):
    async def steps(app, pilot):
        await submit(app, pilot, "hello")
        await pilot.pause(0.5)
        assert app.conv.messages
        await submit(app, pilot, f"/sector {workspace}")
        assert app.workspace == workspace and app.policy.write_tools
        assert "write_file" in app.toolbox.names() and "run_shell" in app.toolbox.names()
        assert app.conv.messages == []
        assert "This sector is read-only" not in app.conv.system[True]
        assert "context was cleared" in transcript(app)
        assert "tools online" in header(app).plain and "READ-ONLY" not in header(app).plain
    in_app(fake, ares_home, HOME, steps)


def test_sector_relative_to_the_current_one(fake, ares_home, workspace):
    (workspace / "inner").mkdir()

    async def steps(app, pilot):
        await submit(app, pilot, "/sector inner")
        assert app.workspace == workspace / "inner"
    in_app(fake, ares_home, workspace, steps)


def test_sector_home_stays_read_only(fake, ares_home, workspace):
    async def steps(app, pilot):
        await submit(app, pilot, "/sector ~")
        assert app.workspace == HOME and not app.policy.write_tools
        assert app.toolbox.working_names() == ["read_file", "run_shell", "web_search", "web_fetch"]
        assert "READ-ONLY" in amber_spans(header(app))[0]
        assert "IS READ-ONLY" in transcript(app)
    in_app(fake, ares_home, workspace, steps)


def test_sector_root_stays_read_only(fake, ares_home, workspace):
    async def steps(app, pilot):
        await submit(app, pilot, "/sector /")
        assert not app.policy.write_tools
    in_app(fake, ares_home, workspace, steps)


def test_sector_missing_folder_is_an_error(fake, ares_home, workspace, tmp_path):
    async def steps(app, pilot):
        await submit(app, pilot, f"/sector {tmp_path / 'nowhere'}")
        assert "SECTOR NOT FOUND" in transcript(app) and app.workspace == workspace
        (tmp_path / "file.txt").write_text("x")
        await submit(app, pilot, f"/sector {tmp_path / 'file.txt'}")
        assert app.workspace == workspace
    in_app(fake, ares_home, workspace, steps)


def test_sector_alone_prints_the_current_one(fake, ares_home, workspace):
    async def steps(app, pilot):
        await submit(app, pilot, "/sector")
        assert f"SECTOR {workspace} — write tools online" in transcript(app)
    in_app(fake, ares_home, workspace, steps)


def test_sector_is_refused_while_a_turn_runs(fake, ares_home, workspace, tmp_path):
    async def steps(app, pilot):
        app.busy = True
        await app.handle_command(f"/sector {tmp_path}")
        app.busy = False
        assert app.workspace == workspace and "mid-cycle" in transcript(app)
    in_app(fake, ares_home, workspace, steps)
