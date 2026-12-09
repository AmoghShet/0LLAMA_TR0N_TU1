"""V2.1 W11: /think <question> reasons for one message; a reasoning-only reply is a fault."""
from __future__ import annotations

from ares import agent, config
from ares.widgets import ReplyEntry
from tests.fake_ollama import done_chunk
from tests.helpers import idle, make_app, run, submit, transcript
from tests.test_agent import ScriptedClient, conversation, go

REASONING_ONLY = [{"message": {"role": "assistant", "content": "", "thinking": "Let me weigh this..."}},
                  done_chunk(eval_tokens=300)]


def in_app(fake, home, workspace, steps, **kwargs):
    async def body():
        app = make_app(fake.url, home, workspace, **kwargs)
        async with app.run_test(size=(140, 50)) as pilot:
            await pilot.pause(0.4)
            await steps(app, pilot)
    run(body())


def test_think_question_reasons_for_that_turn_only(fake, ares_home, workspace):
    async def steps(app, pilot):
        assert app.think() is False
        await submit(app, pilot, "/think why is the grid red?")
        await idle(app, pilot)
        sent = fake.requests[-1]
        assert sent["think"] is True and sent["options"]["num_predict"] == config.num_predict(True)
        assert sent["messages"][-1]["content"] == "why is the grid red?"
        assert "Weighing the [options] now." in app.trace_text.content.plain
        assert "reasoning ~" in transcript(app)
        assert app.think() is False and not app.reason_once
        await submit(app, pilot, "and now?")
        await idle(app, pilot)
        assert fake.requests[-1]["think"] is False
    in_app(fake, ares_home, workspace, steps)


def test_think_alone_reports_and_on_off_still_work(fake, ares_home, workspace):
    async def steps(app, pilot):
        await submit(app, pilot, "/think")
        assert "Reasoning for qwen3.5:4b: off" in transcript(app)
        await submit(app, pilot, "/think on")
        assert app.think() is True
        await submit(app, pilot, "/think off")
        assert app.think() is False and fake.requests == []
    in_app(fake, ares_home, workspace, steps)


def test_think_question_refused_without_a_reasoning_mode_or_while_busy(fake, ares_home, workspace):
    async def steps(app, pilot):
        await submit(app, pilot, "/think why?")
        assert "This module has no reasoning mode." in transcript(app) and fake.requests == []
        app.busy = True
        await app.handle_command("/think why?")
        app.busy = False
        assert "mid-cycle" in transcript(app)
    in_app(fake, ares_home, workspace, steps, model="ibm/granite4:3b-h")


def test_locked_module_refuses_one_turn_reasoning(fake, ares_home, workspace):
    fake.models.append("qwen3:4b")
    fake.capabilities["qwen3:4b"] = ["completion", "tools", "thinking"]

    async def steps(app, pilot):
        await submit(app, pilot, "/think why?")
        assert "Reasoning cannot be changed for this module." in transcript(app)
    in_app(fake, ares_home, workspace, steps, model="qwen3:4b")


def test_reasoning_only_reply_is_a_fault_not_an_empty_entry(fake, ares_home, workspace):
    async def steps(app, pilot):
        fake.script.append(REASONING_ONLY)
        await submit(app, pilot, "/think why?")
        await idle(app, pilot)
        text = transcript(app)
        assert "FAULT" in text and "ARES reasoned but gave no answer" in text
        assert not app.query(ReplyEntry) and app.conv.messages == []
        assert len(fake.requests) == 1  # not retried
    in_app(fake, ares_home, workspace, steps)


def test_reasoning_only_exit_in_the_loop():
    conv = conversation()
    result = go(conv, ScriptedClient(REASONING_ONLY))
    assert result.status == "reasoning_only" and "20 characters" in result.detail
    assert not result.produced and conv.messages == []
