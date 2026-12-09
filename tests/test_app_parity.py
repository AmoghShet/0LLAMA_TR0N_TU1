"""V1's behaviour checks, ported, with the deliberate V2 changes noted in PLAN-V2.md M0."""
from __future__ import annotations

import json
import time

import pytest

from ares import config, store
from tests.helpers import FULL, idle, make_app, roles, run, submit, transcript

SIZE = (120, 40)


def test_normal_turn_survives_brackets(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            assert app.model_names == fake.models
            await submit(app, pilot, "fix arr[i] and close [/code] [bold]")
            await idle(app, pilot)
            text = transcript(app)
            assert app.is_running
            assert "▷ USER  fix arr[i] and close [/code] [bold]" in text
            assert f"◢ ARES  {FULL}" in text and not any(h.display for h in app.query(".write-head"))
            assert roles(app) == ["user", "assistant"]
            assert app.conv.messages[-1]["content"] == FULL
            assert app.prompt.value == ""
            assert "tok/s" in text
    run(body())


def test_trace_pane_shows_reasoning(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await app.handle_command("/think on")
            await submit(app, pilot, "hello")
            await idle(app, pilot)
            assert fake.requests[-1]["think"] is True
            assert "Weighing the [options] now." in app.trace_text.content.plain
            # Reasoning is never replayed in history.
            assert all("thinking" not in m for m in app.conv.messages)
    run(body())


def test_memory_mid_session_is_a_note_and_prompt_stays_frozen(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await submit(app, pilot, "first")
            await idle(app, pilot)
            system_before = fake.requests[-1]["messages"][0]["content"]
            await app.handle_command("/remember likes [tron]")
            await app.handle_command("/memories")
            await pilot.pause(0.1)
            await submit(app, pilot, "second")
            await idle(app, pilot)
            sent = fake.requests[-1]["messages"]
            assert sent[0]["content"] == system_before
            assert any(m["content"] == '[ARES SYSTEM] Record saved. The User said: "likes [tron]"' for m in sent)
            assert "1. likes [tron]" in transcript(app)
            await app.handle_command("/clear")
            await pilot.pause(0.6)
            await submit(app, pilot, "third")
            await idle(app, pilot)
            assert '- The User said: "likes [tron]"' in fake.requests[-1]["messages"][0]["content"]
    run(body())


def test_busy_rules(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await submit(app, pilot, "SLOW first")
            await pilot.pause(0.5)
            assert app.busy
            await submit(app, pilot, "second")
            assert app.prompt.value == "second"
            app.action_clear_chat()
            await app.handle_command("/switch model granite")
            await app.handle_command("/remember nope")
            await app.handle_command("/memories")
            await pilot.pause(0.1)
            assert app.active_model == "qwen3.5:4b" and app.state.memories == []
            assert "PERMANENCE: no records" in transcript(app)
            await idle(app, pilot)
            assert roles(app) == ["user", "assistant"]
            assert app.conv.messages[-1]["content"] == FULL
    run(body())


def test_interrupt_keeps_partial_or_returns_prompt(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await submit(app, pilot, "SLOW one")
            await pilot.pause(0.9)
            await pilot.press("escape")
            await idle(app, pilot)
            last = app.conv.messages[-1]
            assert last["role"] == "assistant" and 0 < len(last["content"]) < len(FULL)
            assert not app.busy and not any(h.display for h in app.query(".write-head"))
            assert "HALTED BY USER" in transcript(app)
            await submit(app, pilot, "STALL two")
            await pilot.pause(0.3)
            await pilot.press("escape")
            await idle(app, pilot)
            assert roles(app) == ["user", "assistant"] and app.prompt.value == "STALL two"
            app.prompt.value = ""
            await submit(app, pilot, "three")
            await idle(app, pilot)
            assert roles(app)[-2:] == ["user", "assistant"]
            assert app.conv.messages[-1]["content"] == FULL
    run(body())


def test_errors_are_shown_and_empty_turns_roll_back(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await app.handle_command("/switch model ghost")
            await pilot.pause(0.3)
            await submit(app, pilot, "hello")
            await idle(app, pilot)
            assert "model 'ghost:1b' not found" in transcript(app)
            assert roles(app) == [] and app.prompt.value == "hello"
            app.prompt.value = ""
            await app.handle_command("/switch model qwen")
            await pilot.pause(0.3)
            await submit(app, pilot, "MIDERR please")
            await idle(app, pilot)
            assert "requires more system memory" in transcript(app)
            assert roles(app) == ["user", "assistant"]
            assert app.conv.messages[-1]["content"].strip() == "Use arr[i] then"
            await submit(app, pilot, "EMPTY")
            await idle(app, pilot)
            assert "could not produce a usable reply" in transcript(app)
            assert roles(app) == ["user", "assistant"] and app.prompt.value == "EMPTY"
            empties = [r for r in fake.requests if r["messages"][1]["content"] == "EMPTY"
                       or any(m["content"] == "EMPTY" for m in r["messages"])]
            assert len(empties) == 3  # two retries with a note, then the turn gives up
            assert empties[-1]["messages"][-1]["content"].startswith("[ARES SYSTEM] Your reply was empty")
    run(body())


def test_keys_and_clean_quit(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await pilot.press("ctrl+t")
            await pilot.pause(0.1)
            assert app.focused.id == "model-list"
            await pilot.press("ctrl+p")
            await pilot.pause(0.1)
            assert app.focused.id == "prompt-input" and type(app.screen).__name__ == "Screen"
            await submit(app, pilot, "hi")
            await idle(app, pilot)
            await pilot.press("ctrl+l")
            await pilot.pause(0.6)
            assert roles(app) == [] and "SESSION DEREZZED" in transcript(app)
            assert "USER" not in transcript(app)
            await pilot.press("ctrl+c")
            await pilot.pause(0.3)
            assert not app.is_running
        assert fake.unloads[-1] == "qwen3.5:4b"
    run(body())


@pytest.mark.parametrize("wait", [0.9, 0.1])
def test_clean_exit_mid_stream(fake, ares_home, workspace, wait):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await submit(app, pilot, "SLOW bye")
            await pilot.pause(wait)
    run(body())


def test_streaming_stays_fast_behind_a_long_transcript(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            for _ in range(200):
                app.system("lorem ipsum dolor sit amet " * 20)
                app.system("lorem ipsum dolor sit amet " * 20)
            await pilot.pause(1.0)
            started = time.perf_counter()
            await submit(app, pilot, "FAST")
            await idle(app, pilot, 120)
            assert len(app.conv.messages[-1]["content"].split()) == 200
            assert time.perf_counter() - started < 10
    run(body())


def test_state_file_rules(fake, ares_home, workspace):
    state_file = ares_home / ".tron_ares_state.json"
    for damaged in ("{ not json", '{"ares_memory": ["kept"]}', "[]"):
        state_file.write_text(damaged)
        with pytest.raises(store.StateError, match="will not overwrite it"):
            make_app(fake.url, ares_home, workspace)
        assert state_file.read_text() == damaged
    state_file.unlink()

    async def body():
        app = make_app("http://127.0.0.1:9", ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            started = time.time()
            while "not reachable" not in transcript(app) and time.time() - started < 8:
                await pilot.pause(0.1)
            assert "Ollama not reachable" in transcript(app) and app.is_running
            await submit(app, pilot, "hello")
            await pilot.pause(0.2)
            assert app.prompt.value == "hello" and "No module is active" in transcript(app)
            await app.handle_command("/remember x [y]")
            await pilot.pause(0.05)
    run(body())
    assert json.loads(state_file.read_text()) == {"active_model": None, "ares_memory": ["x [y]"],
                                                 "voice_fx": "program"}
    assert not list(ares_home.glob("*.tmp"))


def test_requests_pin_context_and_follow_profiles(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            for target, think in (("qwen3.5", False), ("granite", "absent"), ("mystery", False)):
                await app.handle_command(f"/switch model {target}")
                await pilot.pause(0.3)
                await submit(app, pilot, "hi")
                await idle(app, pilot)
                request = fake.requests[-1]
                assert request["options"] == {"num_ctx": 8192, "num_predict": 1024}
                assert request["keep_alive"] == "30m"
                assert request.get("think", "absent") == think
            assert app.profiles["mystery:2b"].profiled is False
            assert app.profiles["mystery:2b"].tools is True
    run(body())


def test_think_command(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await app.handle_command("/think on")
            assert app.think() is True
            await app.handle_command("/think off")
            assert app.think() is False
            await app.handle_command("/switch model granite")
            await pilot.pause(0.3)
            await app.handle_command("/think on")
            assert app.think() is None and "no reasoning mode" in transcript(app)
            app.think_overrides.clear()
            app.profiles["qwen3.5:4b"] = config.PROFILES["qwen3:4b"]
            await app.handle_command("/switch model qwen3.5")
            await pilot.pause(0.3)
            await app.handle_command("/think off")
            assert app.think() is True and "cannot be changed" in transcript(app)
    run(body())


def test_unload_on_switch_and_stale_context_guard(fake, ares_home, workspace):
    fake.loaded = {"qwen3.5:4b": 65536}

    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            assert fake.unloads == ["qwen3.5:4b"]  # loaded elsewhere at the wrong context
            fake.loaded = {"ibm/granite4:3b-h": 8192}
            await app.handle_command("/switch model granite")
            await pilot.pause(0.3)
            assert fake.unloads == ["qwen3.5:4b", "qwen3.5:4b"]  # previous module unloaded
            assert app.active_model == "ibm/granite4:3b-h"
    run(body())


def test_trace_file_and_nothing_outside_home(fake, ares_home, workspace):
    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await submit(app, pilot, "hi")
            await idle(app, pilot)
    run(body())
    traces = list((ares_home / ".ares" / "traces").rglob("*.jsonl"))
    assert len(traces) == 1
    events = [json.loads(line) for line in traces[0].read_text().splitlines()]
    assert [e["type"] for e in events] == ["step", "exit"]
    assert events[0]["num_ctx"] == 8192 and events[0]["eval_tokens"] == 8
    assert events[1]["status"] == "done"
    assert list(workspace.iterdir()) == []
    assert store.Paths(ares_home).state_file.exists()


def test_tool_step_appears_in_transcript_and_trace(fake, ares_home, workspace):
    from tests.fake_ollama import text_reply, tool_reply

    (workspace / "notes.txt").write_text("alpha\nbeta\n")
    fake.script += [tool_reply({"name": "read_file", "args": {"path": "notes.txt"}}),
                    text_reply("It has two lines.")]

    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await submit(app, pilot, "what is in notes.txt")
            await idle(app, pilot)
            text = transcript(app)
            assert f"SCAN ▸ {workspace / 'notes.txt'}" in text
            assert "alpha\nbeta\n[lines 1-2; end of file]" in text and "◢ ARES  It has two lines." in text
            assert roles(app) == ["user", "assistant", "tool", "assistant"]
            assert app.conv.messages[2]["content"] == "alpha\nbeta\n[lines 1-2; end of file]"
            sent = fake.requests[0]
            assert [t["function"]["name"] for t in sent["tools"]][0] == "read_file"
            assert "Tools:" in sent["messages"][0]["content"]
            await app.handle_command("/tools")
            await pilot.pause(0.1)
            assert "read_file: online" in transcript(app)
    run(body())
