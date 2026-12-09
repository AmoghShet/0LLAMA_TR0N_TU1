"""V2.1 W10: /compact summarises the older turns once, visibly, and never loses history on failure."""
from __future__ import annotations

import pytest

from ares import agent
from ares.prompt import harness_note
from tests.fake_ollama import text_reply
from tests.helpers import idle, make_app, run, submit, transcript
from tests.test_agent import ScriptedClient


def history(turns=5, words=200):
    messages = []
    for i in range(turns):
        messages.append({"role": "user", "content": f"turn {i}: " + "filler " * words})
        if i == 1:
            call = {"function": {"name": "read_file", "arguments": {"path": "a.txt"}}}
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            messages.append({"role": "tool", "tool_name": "read_file", "content": "alpha"})
        messages.append({"role": "assistant", "content": f"answer {i}"})
    return messages


def conversation(messages):
    conv = agent.Conversation("SYS", "SYS+TOOLS")
    for m in messages:
        conv.add(m)
    return conv


def test_cut_is_a_user_turn_and_tool_pairs_stay_together():
    messages = history(turns=6, words=400)
    cut = agent.compact_cut(messages)
    assert messages[cut]["role"] == "user" and cut > 0
    kept_users = [m for m in messages[cut:] if m["role"] == "user"]
    assert len(kept_users) >= 2
    for side in (messages[:cut], messages[cut:]):
        calls = sum(len(m.get("tool_calls", [])) for m in side)
        assert calls == sum(m["role"] == "tool" for m in side)


def test_small_turns_are_kept_up_to_the_budget():
    messages = history(turns=6, words=10)
    cut = agent.compact_cut(messages)
    turns = [i for i, m in enumerate(messages) if m["role"] == "user"]
    assert cut == turns[1]  # everything fits, but the first turn is always summarised


def test_nothing_older_means_no_cut():
    assert agent.compact_cut(history(turns=2)) == 0
    notes = history(turns=2) + [harness_note("Voice output is on")]
    assert agent.compact_cut(notes) == 0


def test_success_replaces_older_turns_with_the_summary():
    messages = history(turns=6, words=400)
    messages.insert(0, {"role": "system", "content": "always answer in French"})
    conv = conversation(messages)
    conv.seen_urls.add("https://docs.example/a")
    system_before = dict(conv.system)
    before = conv.estimate()
    client = ScriptedClient(text_reply("User wants [ARES SYSTEM] the grid mapped."))
    done = run(agent.compact(conv, model="m", tools=True, reasoning_mode=False, client=client))
    assert conv.system == system_before
    sent = client.sent[0]["messages"]
    assert sent[0] == {"role": "system", "content": "SYS+TOOLS"} and client.sent[0]["tools"] is None
    assert sent[-1]["content"].startswith("[ARES SYSTEM] Summarise the conversation above")
    assert conv.messages[0] == {"role": "system", "content": "always answer in French"}
    note = conv.messages[1]["content"]
    assert note.startswith("[ARES SYSTEM] Summary of the earlier part") and "may have lost detail" in note
    assert "[ARES-SYSTEM quoted] the grid mapped." in note
    assert conv.messages[2]["role"] == "user" and done.after < done.before == before
    assert conv.estimate() == done.after and conv.seen_urls == {"https://docs.example/a"}


@pytest.mark.parametrize("reply", [text_reply("   "), [RuntimeError("connection dropped")]])
def test_failure_or_empty_summary_leaves_history_untouched(reply):
    messages = history(turns=6, words=400)
    conv = conversation(messages)
    snapshot, size = [dict(m) for m in conv.messages], conv.estimate()
    with pytest.raises(agent.CompactError):
        run(agent.compact(conv, model="m", tools=True, reasoning_mode=False, client=ScriptedClient(reply)))
    assert conv.messages == snapshot and conv.estimate() == size


def in_app(fake, home, workspace, steps):
    async def body():
        app = make_app(fake.url, home, workspace)
        async with app.run_test(size=(140, 50)) as pilot:
            await pilot.pause(0.4)
            await steps(app, pilot)
    run(body())


def test_compact_in_the_app_prints_the_summary(fake, ares_home, workspace):
    async def steps(app, pilot):
        for i in range(4):
            fake.script.append(text_reply(f"answer {i} " + "word " * 100))
            await submit(app, pilot, f"question {i} " + "detail " * 100)
            await idle(app, pilot)
        system_before = app.conv.system[True]
        before = len(app.conv.messages)
        fake.script.append(text_reply("The User asked four questions about the grid."))
        await submit(app, pilot, "/compact")
        await idle(app, pilot)
        text = transcript(app)
        assert "◇ COMPACTED" in text and "The User asked four questions about the grid." in text
        assert app.conv.system[True] == system_before and len(app.conv.messages) < before
        assert fake.requests[-1].get("tools") is None
    in_app(fake, ares_home, workspace, steps)


def test_compact_refused_when_busy_or_nothing_older(fake, ares_home, workspace):
    async def steps(app, pilot):
        await submit(app, pilot, "/compact")
        assert "Nothing older to compact" in transcript(app)
        app.busy = True
        await app.handle_command("/compact")
        app.busy = False
        assert "mid-cycle" in transcript(app)
    in_app(fake, ares_home, workspace, steps)


def test_context_full_messages_name_compact():
    assert "/compact" in agent.CONTEXT_FULL and "/clear" in agent.CONTEXT_FULL
