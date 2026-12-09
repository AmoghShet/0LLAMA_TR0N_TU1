"""V2.2 S: saved sessions - storage, listing, resume data, damage handling, export."""
from __future__ import annotations

from rich.text import Text

from ares import sessions


def make(tmp_path, user="hello grid", reply="Operational."):
    data = tmp_path / ".ares"
    log = sessions.SessionLog.new(data, "qwen3.5:4b", "/w")
    log.screen("user", Text.assemble(("▷ USER", "bold #7dd3fc"), "  ", (user, "#7dd3fc")))
    log.sync([{"role": "user", "content": user}], 0)
    log.screen("reply", Text(reply))
    log.sync([{"role": "user", "content": user}, {"role": "assistant", "content": reply}], 0)
    return data, log


def test_nothing_is_written_until_something_happens(tmp_path):
    log = sessions.SessionLog.new(tmp_path / ".ares", "m", "/w")
    assert not log.path.exists()


def test_round_trip_keeps_messages_screen_and_styles(tmp_path):
    data, log = make(tmp_path)
    saved = sessions.load(log.path)
    assert saved.module == "qwen3.5:4b" and saved.sector == "/w" and saved.turns == 1
    assert saved.messages == [{"role": "user", "content": "hello grid"},
                              {"role": "assistant", "content": "Operational."}]
    assert saved.title == "hello grid"
    user = saved.screen[0]
    restored = sessions.restore_text(user["text"], user["spans"])
    assert restored.plain == "▷ USER  hello grid" and str(restored.spans[0].style) == "bold #7dd3fc"


def test_markup_in_saved_text_is_never_interpreted(tmp_path):
    data, log = make(tmp_path, user="[bold red]not markup[/]")
    entry = sessions.load(log.path).screen[0]
    assert sessions.restore_text(entry["text"], entry["spans"]).plain.endswith("[bold red]not markup[/]")


def test_compaction_replaces_the_conversation(tmp_path):
    data, log = make(tmp_path)
    log.sync([{"role": "user", "content": "[ARES SYSTEM] Summary"}], 1)
    saved = sessions.load(log.path)
    assert saved.messages == [{"role": "user", "content": "[ARES SYSTEM] Summary"}] and saved.generation == 1


def test_listing_is_newest_first_filtered_and_skips_damage(tmp_path):
    data, first = make(tmp_path, user="calibrate the sensors")
    second = sessions.SessionLog(first.path.with_name("2099-01-01-000000-zzzzzz.jsonl"),
                                 {"kind": "header", "started": "2099-01-01T00:00:00", "module": "m", "sector": "/s"})
    second.screen("user", Text("▷ USER  map the grid"))
    (sessions.sessions_dir(data) / "0000-broken.jsonl").write_text("{not json\n")
    found, problems = sessions.list_saved(data)
    assert [s.title for s in found] == ["map the grid", "calibrate the sensors"]
    assert len(problems) == 1 and "0000-broken.jsonl is damaged" in problems[0]
    assert [s.title for s in sessions.list_saved(data, "SENSORS")[0]] == ["calibrate the sensors"]
    assert sessions.list_saved(tmp_path / "nothing")[0] == []


def test_long_titles_are_trimmed(tmp_path):
    data, log = make(tmp_path, user="word " * 40)
    title = sessions.load(log.path).title
    assert len(title) == sessions.TITLE_CHARS and title.endswith("…")


def test_reopened_log_appends_only_what_is_new(tmp_path):
    data, log = make(tmp_path)
    saved = sessions.load(log.path)
    again = sessions.SessionLog.reopen(log.path, len(saved.messages), saved.generation)
    again.sync(saved.messages + [{"role": "user", "content": "more"}], saved.generation)
    assert sessions.load(log.path).messages[-1] == {"role": "user", "content": "more"}
    assert len(sessions.load(log.path).messages) == 3


def test_export_is_readable_markdown(tmp_path):
    data, log = make(tmp_path)
    log.screen("step", Text("SCAN ▸ notes.md"))
    text = sessions.as_markdown(sessions.load(log.path))
    assert "**User:** hello grid" in text and "**ARES:**\n\nOperational." in text and "> SCAN ▸ notes.md" in text


# --- in the app -------------------------------------------------------------------

from tests.fake_ollama import text_reply, tool_reply  # noqa: E402
from tests.helpers import idle, make_app, run, submit, transcript  # noqa: E402


def in_app(fake, home, workspace, steps, size=(140, 50), **kwargs):
    async def body():
        app = make_app(fake.url, home, workspace, **kwargs)
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.4)
            await steps(app, pilot)
    run(body())


def saved_files(home):
    folder = sessions.sessions_dir(home / ".ares")
    return sorted(folder.glob("*.jsonl")) if folder.exists() else []


def test_a_session_is_written_as_it_happens_and_survives_clear(fake, ares_home, workspace):
    fake.script += [text_reply("Operational."), text_reply("Second session.")]

    async def steps(app, pilot):
        assert saved_files(ares_home) == []  # boot alone writes nothing
        await submit(app, pilot, "status report")
        await idle(app, pilot)
        first = sessions.load(saved_files(ares_home)[0])
        assert first.title == "status report" and first.sector == str(workspace)
        assert [m["role"] for m in first.messages] == ["user", "assistant"]
        assert [e["role"] for e in first.screen][:2] == ["user", "reply"]
        await app.handle_command("/clear")
        await pilot.pause(0.8)
        await submit(app, pilot, "next")
        await idle(app, pilot)
        assert len(saved_files(ares_home)) == 2
    in_app(fake, ares_home, workspace, steps)


def test_sessions_lists_filters_resumes_and_redraws(fake, ares_home, workspace):
    fake.script += [text_reply("The grid has **seven** sectors."), text_reply("Noted.")]

    async def first(app, pilot):
        await submit(app, pilot, "how many sectors does the grid have")
        await idle(app, pilot)
    in_app(fake, ares_home, workspace, first)

    async def second(app, pilot):
        assert 'last session: "how many sectors does the grid have"' in transcript(app)
        await submit(app, pilot, "/sessions sectors")
        assert "1. " in transcript(app) and "how many sectors" in transcript(app)
        await submit(app, pilot, "/sessions nothing-like-this")
        assert 'No saved sessions match "nothing-like-this"' in transcript(app)
        await submit(app, pilot, "/sessions")
        await submit(app, pilot, "/resume 1")
        await pilot.pause(0.5)
        text = transcript(app)
        assert "SESSION RESTORED" in text and "▷ USER  how many sectors does the grid have" in text
        assert "The grid has **seven** sectors." in text
        assert [m["role"] for m in app.conv.messages] == ["user", "assistant"]
        before = len(fake.requests)
        await submit(app, pilot, "and the next one?")
        await idle(app, pilot)
        sent = fake.requests[before]["messages"]
        assert sent[1]["content"] == "how many sectors does the grid have" and sent[-1]["content"] == "and the next one?"
        resumed = sessions.load(saved_files(ares_home)[0])
        assert [m["role"] for m in resumed.messages] == ["user", "assistant", "user", "assistant"]
        assert len(saved_files(ares_home)) == 1  # resumed in its own file, not a copy
    in_app(fake, ares_home, workspace, second)


def test_resume_is_refused_while_busy_and_keeps_the_sector_when_it_is_gone(fake, ares_home, workspace, tmp_path):
    gone = tmp_path / "gone-sector"
    data = ares_home / ".ares"
    log = sessions.SessionLog(sessions.sessions_dir(data) / "2026-01-01-000000-aaaaaa.jsonl",
                              {"kind": "header", "started": "2026-01-01T00:00:00", "module": "m", "sector": str(gone)})
    log.screen("user", Text("▷ USER  old work"))
    log.sync([{"role": "user", "content": "old work"}], 0)

    async def steps(app, pilot):
        app.busy = True
        await app.handle_command("/resume 1")
        app.busy = False
        assert "mid-cycle" in transcript(app)
        await submit(app, pilot, "/resume 1")
        await pilot.pause(0.3)
        assert "no longer exists; staying in" in transcript(app) and app.workspace == workspace
    in_app(fake, ares_home, workspace, steps)


def test_resume_over_budget_names_compact(fake, ares_home, workspace):
    data = ares_home / ".ares"
    log = sessions.SessionLog(sessions.sessions_dir(data) / "2026-01-01-000000-bbbbbb.jsonl",
                              {"kind": "header", "started": "2026-01-01T00:00:00", "module": "m", "sector": str(workspace)})
    log.screen("user", Text("▷ USER  huge"))
    log.sync([{"role": "user", "content": "x" * 40000}], 0)

    async def steps(app, pilot):
        await submit(app, pilot, "/resume 1")
        await pilot.pause(0.3)
        assert "over the context budget" in transcript(app) and "/compact" in transcript(app)
    in_app(fake, ares_home, workspace, steps)


def test_delete_needs_yes_and_damaged_files_are_named(fake, ares_home, workspace):
    data = ares_home / ".ares"
    for stamp in ("2026-01-01-000000-cccccc", "2026-01-02-000000-dddddd"):
        log = sessions.SessionLog(sessions.sessions_dir(data) / f"{stamp}.jsonl",
                                  {"kind": "header", "started": stamp, "module": "m", "sector": str(workspace)})
        log.screen("user", Text(f"▷ USER  {stamp}"))
    (sessions.sessions_dir(data) / "2026-01-03-000000-broken.jsonl").write_text("garbage\n")

    async def steps(app, pilot):
        assert "Skipped a saved session: 2026-01-03-000000-broken.jsonl is damaged" in transcript(app)
        await submit(app, pilot, "/sessions")
        await submit(app, pilot, "/sessions delete 1")
        assert "cannot be undone" in transcript(app) and len(saved_files(ares_home)) == 3
        await submit(app, pilot, "/no")
        assert len(saved_files(ares_home)) == 3
        await submit(app, pilot, "/sessions delete all")
        await submit(app, pilot, "/yes")
        assert [p.name for p in saved_files(ares_home)] == ["2026-01-03-000000-broken.jsonl"]
    in_app(fake, ares_home, workspace, steps)


def test_export_goes_through_write_approval(fake, ares_home, workspace):
    from ares.approval import ApprovalScreen
    fake.script += [text_reply("Operational.")]

    async def steps(app, pilot):
        await submit(app, pilot, "/export")
        assert "Nothing to export yet." in transcript(app)
        await submit(app, pilot, "status")
        await idle(app, pilot)
        await submit(app, pilot, "/export")
        for _ in range(60):
            await pilot.pause(0.05)
            if isinstance(app.screen, ApprovalScreen):
                break
        assert isinstance(app.screen, ApprovalScreen)
        await pilot.pause(0.8)
        await pilot.press(*"/yes", "enter")
        await idle(app, pilot)
        exported = list(workspace.glob("ares-session-*.md"))
        assert len(exported) == 1 and "**User:** status" in exported[0].read_text()
    in_app(fake, ares_home, workspace, steps)


def test_tools_cannot_read_saved_sessions(fake, ares_home, workspace):
    from ares.permissions import Policy
    from ares import store
    from pathlib import Path
    data, log = make(ares_home)
    policy = Policy(ares_home.resolve(), store.Paths(ares_home), ares_home / "src", ares_home / "nohome")
    assert policy.private(log.path.resolve()) and policy.auto_shell(f"cat {log.path}") is None
