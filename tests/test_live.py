"""Checks against a real model. Evidence, not gates: run with `pytest -m live`."""
from __future__ import annotations

import asyncio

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
                                   tools=with_tools, web_search=False)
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
