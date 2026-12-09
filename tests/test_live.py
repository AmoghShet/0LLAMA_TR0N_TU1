"""Checks against a real model. Evidence, not gates: run with `pytest -m live`."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ares import agent, config
from ares.ollama import OllamaClient
from ares.prompt import build_system_prompt
from ares.tools import Toolbox
from tests.helpers import RecordingIO, run

MODEL = config.RECOMMENDED_MODEL
pytestmark = pytest.mark.live


def new_conversation(workspace, tools=False):
    def system(with_tools):
        return build_system_prompt(memories=[], workspace=str(workspace), today="2026-12-09",
                                   tools=with_tools, write_tools=True,
                                   web_search=False)
    return agent.Conversation(system(False), system(True))


async def turn(conv, client, text, toolbox=None, tools=False, io=None):
    return await asyncio.wait_for(
        agent.run_turn(conv, text, model=MODEL, think=config.PROFILES[MODEL].think,
                       tools_enabled=tools, client=client, toolbox=toolbox or Toolbox(),
                       io=io or RecordingIO()),
        config.LIVE_TURN_TIMEOUT)


def test_reply_context_and_prefix_cache(workspace):
    async def body():
        client = OllamaClient()
        conv = new_conversation(workspace)
        try:
            first = await turn(conv, client, "State your designation in one sentence.")
            first_prompt = conv.last_usage.prompt_tokens
            loaded = await client.loaded()
            second = await turn(conv, client, "Repeat that in five words.")
            usage = conv.last_usage
            print("\nLIVE", first.status, repr(conv.messages[1]["content"][:120]), loaded,
                  "first prompt", first_prompt, "second cached", usage.cached_tokens,
                  "of", usage.prompt_tokens, f"{first.eval_tokens / first.eval_seconds:.1f} tok/s")
            assert first.status == "done" and second.status == "done"
            assert loaded.get(MODEL) == config.NUM_CTX
            assert usage.cached_tokens >= 0.9 * first_prompt
        finally:
            await client.unload(MODEL)
            await client.aclose()
    run(body())


def test_three_read_tasks(workspace, ares_home, tmp_path):
    from ares import store
    from ares.permissions import Approval, Policy
    from ares.tools import build_toolbox

    (workspace / "notes.txt").write_text("".join(f"entry {i}\n" for i in range(1, 38)))
    (workspace / "config.ini").write_text("[server]\nhost = grid.local\nport = 8443\n")
    (workspace / "todo.md").write_text("- calibrate\n")
    tasks = [
        ("How many lines does notes.txt have?", "37"),
        ("What port is set in config.ini?", "8443"),
        ("List the files in this folder.", "config.ini"),
    ]

    async def body():
        client = OllamaClient()
        policy = Policy(workspace, store.Paths(ares_home), tmp_path / "appsrc", Path.home())
        try:
            for prompt, expected in tasks:
                conv = new_conversation(workspace, tools=True)
                io = RecordingIO(approvals=[Approval("no")] * 8)
                result = await turn(conv, client, prompt, toolbox=build_toolbox(policy, store.Paths(ares_home)),
                                    tools=True, io=io)
                answer = conv.messages[-1]["content"] if conv.messages else ""
                tools_used = [e[1] for e in io.events if e[0] == "tool_started"]
                print(f"\nLIVE-READ {'PASS' if expected in answer else 'FAIL'} status={result.status} "
                      f"calls={result.calls} tools={tools_used} {result.seconds:.1f}s :: "
                      f"{prompt!r} -> {answer[:140]!r}")
        finally:
            await client.unload(MODEL)
            await client.aclose()
    run(body())


def test_speech_endpoint_beside_the_chat_model(workspace):
    """Audio is checked numerically. Nothing is played."""
    import numpy as np

    from ares import voice

    async def body():
        client = OllamaClient()
        try:
            await turn(new_conversation(workspace), client, "Say: online.")
            pcm = await client.speech("Program ARES online. Awaiting directive.")
            loaded = await client.loaded()
            samples = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
            shaped = voice.EFFECTS[config.VOICE_FX](samples)
            seconds = len(samples) / config.SPEECH_SAMPLE_RATE
            rms = float(np.sqrt(np.mean(shaped ** 2)))
            print(f"\nLIVE-SPEECH {seconds:.1f} s of audio, rms {rms:.3f}, peak "
                  f"{float(np.max(np.abs(shaped))):.3f}, loaded {sorted(loaded)}")
            assert 1.0 < seconds < 15 and rms > 0.01 and float(np.max(np.abs(shaped))) <= 1.0
            assert MODEL in loaded and config.SPEECH_MODEL in loaded
        finally:
            await client.unload(MODEL)
            await client.unload(config.SPEECH_MODEL)
            await client.aclose()
    run(body())
