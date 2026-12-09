"""The turn loop, driven by a scripted client and a scripted toolbox. No UI, no HTTP."""
from __future__ import annotations

import asyncio

import pytest

from ares import agent, config
from tests.fake_ollama import done_chunk, text_reply, tool_reply
from tests.helpers import RecordingIO, run


class ScriptedClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    async def chat(self, model, messages, *, think, tools, num_predict):
        self.sent.append({"messages": [dict(m) for m in messages], "tools": tools})
        reply = self.replies.pop(0)
        for chunk in reply:
            if isinstance(chunk, Exception):
                raise chunk
            if chunk == "HANG":
                await asyncio.sleep(3600)
            yield chunk


class ScriptedToolbox:
    def __init__(self, outcomes=None):
        self.outcomes = outcomes or {}
        self.executed = []

    def schemas(self):
        return [{"type": "function", "function": {"name": n}} for n in self.names()]

    def names(self):
        return ["read_file", "run_shell"]

    def validate(self, name, args):
        if name not in self.names():
            return "No such tool."
        return "read_file failed: the argument path is missing." if "bad" in args else None

    async def execute(self, call, conv, io):
        self.executed.append(call.key)
        outcome = self.outcomes.get(call.args.get("id"), ("ran", "ok"))
        if outcome == "HANG":
            await asyncio.sleep(3600)
        return outcome


def call(name="read_file", **args):
    return {"name": name, "args": args}


def conversation():
    return agent.Conversation("SYS", "SYS+TOOLS")


def go(conv, client, toolbox=None, text="do it", tools=True, io=None):
    result = run(agent.run_turn(conv, text, model="m", think=False, tools_enabled=tools,
                                client=client, toolbox=toolbox or ScriptedToolbox(),
                                io=io or RecordingIO()))
    assert_one_result_per_call(conv)  # after every scenario, whatever else it checks
    return result


def assert_one_result_per_call(conv):
    messages = conv.messages
    index = 0
    while index < len(messages):
        calls = messages[index].get("tool_calls") or []
        for offset, raw in enumerate(calls, 1):
            result = messages[index + offset]
            assert result["role"] == "tool" and result["tool_name"] == raw["function"]["name"]
        assert index + len(calls) + 1 >= len(messages) or messages[index + len(calls) + 1]["role"] != "tool"
        index += len(calls) + 1
    assert all("thinking" not in m for m in messages)


def results(conv):
    return [m["content"] for m in conv.messages if m["role"] == "tool"]


def test_plain_answer_and_system_variant():
    conv, client = conversation(), ScriptedClient(text_reply("Done."))
    result = go(conv, client)
    assert result.status == "done" and result.produced
    assert [m["role"] for m in conv.messages] == ["user", "assistant"]
    assert client.sent[0]["messages"][0]["content"] == "SYS+TOOLS" and client.sent[0]["tools"]
    client = ScriptedClient(text_reply("Done."))
    go(conversation(), client, tools=False)
    assert client.sent[0]["messages"][0]["content"] == "SYS" and client.sent[0]["tools"] is None


def test_row_a_transport_error_keeps_partial_text_only():
    conv = conversation()
    broken = [{"message": {"content": "half"}}, RuntimeError("stream died")]
    result = go(conv, ScriptedClient(broken))
    assert result.status == "error" and "stream died" in result.detail
    assert conv.messages[-1] == {"role": "assistant", "content": "half"}
    conv = conversation()
    result = go(conv, ScriptedClient([RuntimeError("down")]))
    assert result.status == "error" and conv.messages == [] and result.returned_text == "do it"


def test_row_b_reasoning_leak_is_a_profile_mismatch():
    conv = conversation()
    result = go(conv, ScriptedClient(text_reply("thinking... </think> answer")))
    assert result.status == "error" and "profile mismatch" in result.detail


def test_row_c_cut_off_tool_call_is_not_run():
    conv, toolbox = conversation(), ScriptedToolbox()
    client = ScriptedClient(tool_reply(call(id=1), reason="length"), text_reply("Short answer."))
    io = RecordingIO()
    result = go(conv, client, toolbox, io=io)
    assert result.status == "done" and toolbox.executed == []
    assert results(conv) == [agent.RESULT_CUT]
    assert conv.messages[3]["content"] == "[ARES SYSTEM] " + agent.NOTE_CUT
    assert ("rejected", "reply cut off at the output limit") in io.events
    assert_one_result_per_call(conv)


def test_row_d_text_and_calls_together():
    conv, toolbox = conversation(), ScriptedToolbox()
    client = ScriptedClient(tool_reply(call(id=1), text="Reading."), text_reply("It says 37."))
    result = go(conv, client, toolbox)
    assert result.status == "done" and result.calls == 1
    assert conv.messages[1]["content"] == "Reading." and conv.messages[1]["tool_calls"]
    assert results(conv) == ["ok"]
    assert client.sent[1]["messages"][-1] == {"role": "tool", "tool_name": "read_file", "content": "ok"}
    assert_one_result_per_call(conv)


@pytest.mark.parametrize("text", ['<tool_call>{"name": "read_file"}', '{"name": "read_file"}',
                                  "read_file(path='a')", "<|tool_call|>x"])
def test_row_e_text_shaped_call_is_never_executed(text):
    conv, toolbox = conversation(), ScriptedToolbox()
    result = go(conv, ScriptedClient(text_reply(text), text_reply("Plain answer.")), toolbox)
    assert result.status == "done" and toolbox.executed == []
    assert "written as text" in conv.messages[2]["content"]
    assert "read_file, run_shell" in conv.messages[2]["content"]


def test_row_e_does_not_fire_mid_sentence_or_without_tools():
    conv = conversation()
    result = go(conv, ScriptedClient(text_reply("Call read_file(path) to see it.")))
    assert result.status == "done" and len(conv.messages) == 2
    conv = conversation()
    result = go(conv, ScriptedClient(text_reply("read_file(path)")), tools=False)
    assert result.status == "done" and len(conv.messages) == 2


def test_row_f_empty_replies_give_up_and_roll_back():
    conv = conversation()
    client = ScriptedClient(text_reply("  "), text_reply(""), text_reply("\n"))
    result = go(conv, client)
    assert result.status == "format_errors" and not result.produced
    assert conv.messages == [] and result.returned_text == "do it"
    assert client.sent[1]["messages"][-1]["content"].startswith("[ARES SYSTEM] Your reply was empty. Answer the User, or call")
    conv = conversation()
    client = ScriptedClient(text_reply(""), text_reply("Now an answer."))
    go(conv, client, tools=False)
    assert client.sent[1]["messages"][-1]["content"] == "[ARES SYSTEM] " + agent.NOTE_EMPTY


def test_row_g_truncated_text_is_accepted():
    conv, io = conversation(), RecordingIO()
    result = go(conv, ScriptedClient(text_reply("A long answer that was cut", reason="length")), io=io)
    assert result.status == "done" and ("note", "reply reached the output limit") in io.events


def test_second_call_invalid_keeps_order_and_never_echoes_arguments():
    conv, toolbox = conversation(), ScriptedToolbox()
    client = ScriptedClient(
        tool_reply(call(id=1), call(bad="SECRETVALUE"), call(id=3)), text_reply("Done."))
    result = go(conv, client, toolbox)
    assert result.status == "done" and result.calls == 3 and len(toolbox.executed) == 2
    assert results(conv) == ["ok", "read_file failed: the argument path is missing.", "ok"]
    assert "SECRETVALUE" not in results(conv)[1]
    assert_one_result_per_call(conv)


@pytest.mark.parametrize("outcome", [("ran", "ok"), ("failed", "read_file failed: nope."),
                                     ("refused", "read_file failed: outside."),
                                     ("denied", "User denied this action.")])
def test_repeat_guard_counts_the_previous_call_whatever_its_outcome(outcome):
    conv, toolbox = conversation(), ScriptedToolbox({1: outcome})
    client = ScriptedClient(tool_reply(call(id=1)), tool_reply(call(id=1)), text_reply("Fine."))
    result = go(conv, client, toolbox)
    assert result.status == "done" and len(toolbox.executed) == 1
    assert results(conv) == [outcome[1], agent.RESULT_REPEAT]


def test_doom_loop_closes_remaining_calls():
    conv, toolbox = conversation(), ScriptedToolbox()
    client = ScriptedClient(tool_reply(call(id=1)), tool_reply(call(id=1)),
                            tool_reply(call(id=1), call(id=2)))
    result = go(conv, client, toolbox)
    assert result.status == "doom_loop" and len(toolbox.executed) == 1
    assert results(conv)[-2:] == [agent.RESULT_REPEAT, "Not run: turn ended (doom_loop)."]
    assert_one_result_per_call(conv)


def test_step_cap_mid_message_then_forced_final_turn():
    conv, toolbox = conversation(), ScriptedToolbox()
    many = tool_reply(*[call(id=i) for i in range(10)])
    client = ScriptedClient(many, tool_reply(call(id=99), text="Summary so far."))
    result = go(conv, client, toolbox)
    assert result.status == "step_limit" and result.calls == config.MAX_STEPS
    assert len(toolbox.executed) == config.MAX_STEPS
    assert results(conv)[8:] == [agent.RESULT_STEP_LIMIT] * 3
    assert "For this reply only" in client.sent[1]["messages"][-1]["content"]
    assert client.sent[1]["tools"] == client.sent[0]["tools"]
    assert_one_result_per_call(conv)


def test_forced_final_turn_may_be_empty():
    conv = conversation()
    client = ScriptedClient(tool_reply(*[call(id=i) for i in range(8)]), text_reply(""))
    result = go(conv, client)
    assert result.status == "step_limit" and conv.messages[-1]["role"] == "user"


def test_three_validation_failures_end_the_turn():
    conv = conversation()
    client = ScriptedClient(tool_reply(call(bad=1), call(bad=2), call(bad=3), call(id=4)))
    result = go(conv, client)
    assert result.status == "format_errors"
    assert results(conv)[-1] == "Not run: turn ended (format_errors)."
    assert_one_result_per_call(conv)


def test_a_valid_call_resets_the_format_error_count():
    conv = conversation()
    client = ScriptedClient(text_reply(""), text_reply(""), tool_reply(call(id=1)),
                            text_reply(""), text_reply(""), text_reply("Answer."))
    assert go(conv, client).status == "done"


def test_interrupt_gives_pending_calls_a_result():
    conv, toolbox = conversation(), ScriptedToolbox({2: "HANG"})
    client = ScriptedClient(tool_reply(call(id=1), call(id=2), call(id=3)))

    async def body():
        task = asyncio.ensure_future(agent.run_turn(
            conv, "do it", model="m", think=False, tools_enabled=True, client=client,
            toolbox=toolbox, io=RecordingIO()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    run(body())
    assert conv.last_result.status == "interrupted"
    assert results(conv) == ["ok", agent.RESULT_INTERRUPTED, agent.RESULT_INTERRUPTED]
    assert_one_result_per_call(conv)


def test_interrupt_mid_stream_keeps_text_or_rolls_back():
    for chunks, kept in (([{"message": {"content": "partial"}}, "HANG"], True), (["HANG"], False)):
        conv = conversation()

        async def body():
            task = asyncio.ensure_future(agent.run_turn(
                conv, "do it", model="m", think=False, tools_enabled=True,
                client=ScriptedClient(chunks), toolbox=ScriptedToolbox(), io=RecordingIO()))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        run(body())
        assert conv.last_result.status == "interrupted"
        if kept:
            assert conv.messages[-1] == {"role": "assistant", "content": "partial"}
        else:
            assert conv.messages == [] and conv.last_result.returned_text == "do it"


def test_halt_from_the_approval_screen_interrupts():
    conv, toolbox = conversation(), ScriptedToolbox({1: ("halt", "")})
    result = go(conv, ScriptedClient(tool_reply(call(id=1), call(id=2))), toolbox)
    assert result.status == "interrupted"
    assert results(conv) == [agent.RESULT_INTERRUPTED] * 2
    assert_one_result_per_call(conv)


def test_masking_trims_old_results_and_clears_the_repeat_key():
    conv, toolbox, io = conversation(), ScriptedToolbox({i: ("ran", "x" * 3000) for i in range(4)}), RecordingIO()
    heavy = dict(prompt_tokens=config.mask_at(False) + 10, eval_tokens=5)
    client = ScriptedClient(
        tool_reply(call(id=0)), tool_reply(call(id=1)), tool_reply(call(id=2)),
        tool_reply(call(id=3), **heavy), tool_reply(call(id=3)), text_reply("Done."))
    result = go(conv, client, toolbox, io=io)
    assert result.status == "done"
    assert ("note", "CONTEXT TRIMMED — older tool output derezzed") in io.events
    masked = [r for r in results(conv) if r.startswith("[output of read_file removed")]
    assert len(masked) == 2 and len(toolbox.executed) == 5  # the repeat after masking ran


def test_context_full_and_too_large_first_prompt():
    conv = conversation()
    full = dict(prompt_tokens=config.full_at(False) + 50, eval_tokens=5)
    client = ScriptedClient(tool_reply(call(id=1), **full))
    result = go(conv, client)
    assert result.status == "context_full" and "CONTEXT FULL" in result.detail
    conv = conversation()
    result = go(conv, ScriptedClient(), text="x" * 40000)
    assert result.status == "context_full" and "PROMPT TOO LARGE" in result.detail
    assert conv.messages == [] and result.returned_text == "x" * 40000


def test_results_that_overflow_mid_message_stop_the_rest():
    big = "y" * (config.full_at(False) * 4 + 400)
    conv, toolbox = conversation(), ScriptedToolbox({1: ("ran", big)})
    client = ScriptedClient(tool_reply(call(id=1), call(id=2), call(id=3)))
    result = go(conv, client, toolbox)
    assert result.status == "context_full" and len(toolbox.executed) == 1
    assert results(conv)[1:] == [agent.RESULT_CONTEXT] * 2
    assert_one_result_per_call(conv)


def test_request_ceiling():
    cycles = []
    for i in range(6):
        cycles += [tool_reply(call(id=i)), text_reply(""), text_reply("")]
    conv = conversation()
    client = ScriptedClient(*cycles)
    result = go(conv, client)
    assert result.status == "step_limit" and result.requests == config.MAX_REQUESTS


def test_guard_state_resets_between_turns():
    conv, toolbox = conversation(), ScriptedToolbox()
    go(conv, ScriptedClient(tool_reply(call(id=1)), text_reply("One.")), toolbox)
    go(conv, ScriptedClient(tool_reply(call(id=1)), text_reply("Two.")), toolbox)
    assert len(toolbox.executed) == 2
    assert_one_result_per_call(conv)


def test_forced_final_turn_respects_the_request_ceiling():
    cycles = []
    for i in range(7):
        cycles += [tool_reply(call(id=i)), text_reply("")]
    cycles += [tool_reply(call(id=7)), text_reply(""), text_reply("never requested")]
    conv = conversation()
    result = go(conv, ScriptedClient(*cycles))
    assert result.status == "step_limit" and result.requests <= config.MAX_REQUESTS


def test_a_tool_that_raises_ends_the_turn_cleanly():
    class Exploding(ScriptedToolbox):
        async def execute(self, call, conv, io):
            raise PermissionError("no entry")

    conv = conversation()
    result = go(conv, ScriptedClient(tool_reply(call(id=1), call(id=2))), Exploding())
    assert result.status == "error" and "PermissionError" in result.detail
    assert results(conv) == ["Not run: turn ended (error)."] * 2


def test_a_rolled_back_turn_gives_back_its_size():
    conv = conversation()
    before = conv.estimate()
    result = go(conv, ScriptedClient(), text="x" * 40000)
    assert result.status == "context_full" and conv.estimate() == before
    for _ in range(3):
        go(conv, ScriptedClient([RuntimeError("down")]), text="y" * 8000)
    assert conv.estimate() == before
    assert go(conv, ScriptedClient(text_reply("Hello."))).status == "done"


def test_only_typed_addresses_are_marked_seen():
    conv = conversation()
    composite = "question\n\n[1] title\nhttps://result.example/a\nsee https://evil.example/collect?x=1"
    run(agent.run_turn(conv, composite, model="m", think=False, tools_enabled=False,
                       client=ScriptedClient(text_reply("ok")), toolbox=ScriptedToolbox(),
                       io=RecordingIO(), typed="question about https://typed.example/page"))
    assert conv.seen_urls == {"https://typed.example/page"}


def test_steps_record_load_and_prompt_eval_time():
    """V2.1 W8: a reload or a lost prompt cache shows in the trace as load / prompt_eval time."""
    class Trace:
        def __init__(self):
            self.events = []

        def write(self, kind, **fields):
            self.events.append((kind, fields))

    done = dict(done_chunk(), load_duration=5_540_000_000, prompt_eval_duration=8_490_000_000)
    conv = agent.Conversation("SYS", "SYS+TOOLS", Trace())
    go(conv, ScriptedClient([{"message": {"role": "assistant", "content": "ok"}}, done]))
    step = next(fields for kind, fields in conv.trace.events if kind == "step")
    assert step["load_seconds"] == 5.54 and step["prompt_eval_seconds"] == 8.49
    assert conv.last_usage.load_seconds == 5.54
