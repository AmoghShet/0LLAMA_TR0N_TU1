"""V2.2 A1: a web search asks first, once per turn, unless the User asked for the web."""
from __future__ import annotations

import httpx
import pytest

from ares import agent, web
from ares.approval import ApprovalScreen
from tests.fake_ollama import text_reply, tool_reply
from tests.helpers import idle, make_app, run, transcript

SEARCH = {"name": "web_search", "args": {"query": "grid news"}}
SEARCH2 = {"name": "web_search", "args": {"query": "grid history"}}


@pytest.fixture
def tavily(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"results": [{"title": "T", "url": "https://docs.example/a", "content": "c"}]})
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    monkeypatch.setattr(web, "TRANSPORT", httpx.MockTransport(handler))
    return calls


@pytest.mark.parametrize("text, wanted", [
    ("check the web for grid news", True), ("look it up ONLINE", True), ("search the Internet", True),
    ("google the release date", True), ("search this folder for TODO", False), ("webhooks in flask", False),
    ("what is new", False),
])
def test_the_four_words(text, wanted):
    assert agent.web_requested(text) is wanted


async def press_when_asked(app, pilot, *keys):
    for _ in range(80):
        await pilot.pause(0.05)
        if isinstance(app.screen, ApprovalScreen):
            break
    assert isinstance(app.screen, ApprovalScreen)
    await pilot.pause(0.8)  # the input lock
    await pilot.press(*keys)


def scenario(fake, home, workspace, steps, script):
    fake.script += script

    async def body():
        app = make_app(fake.url, home, workspace)
        async with app.run_test(size=(140, 50)) as pilot:
            await pilot.pause(0.4)
            await steps(app, pilot)
    run(body())


def test_first_search_asks_and_yes_covers_the_turn(fake, ares_home, workspace, tavily):
    async def steps(app, pilot):
        app.prompt.value = "what happened to the grid lately?"
        await pilot.press("enter")
        await press_when_asked(app, pilot, *"/yes", "enter")
        await idle(app, pilot)
        assert len(tavily) == 2 and not isinstance(app.screen, ApprovalScreen)  # second search ran unasked
        rows = [line for line in app.conv.trace.path.read_text().splitlines() if '"search"' in line]
        assert '"asked": true' in rows[0] and '"answer": "yes"' in rows[0] and '"asked": false' in rows[1]
    scenario(fake, ares_home, workspace, steps,
             [tool_reply(SEARCH), tool_reply(SEARCH2), text_reply("Done.")])


def test_no_refuses_every_search_in_the_turn_and_the_next_turn_asks_again(fake, ares_home, workspace, tavily):
    async def steps(app, pilot):
        app.prompt.value = "what happened to the grid lately?"
        await pilot.press("enter")
        await press_when_asked(app, pilot, *"/no", "enter")
        await idle(app, pilot)
        assert tavily == []
        results = [m["content"] for m in app.conv.messages if m["role"] == "tool"]
        assert len(results) == 2 and all("declined web search for this request" in r for r in results)
        app.prompt.value = "and now?"
        await pilot.press("enter")
        await press_when_asked(app, pilot, *"/yes", "enter")
        await idle(app, pilot)
        assert len(tavily) == 1
    scenario(fake, ares_home, workspace, steps,
             [tool_reply(SEARCH), tool_reply(SEARCH2), text_reply("Answered without it."),
              tool_reply(SEARCH), text_reply("Done.")])


def test_asking_for_the_web_skips_the_question(fake, ares_home, workspace, tavily):
    async def steps(app, pilot):
        app.prompt.value = "search online for grid news"
        await pilot.press("enter")
        await idle(app, pilot)
        assert len(tavily) == 1 and "Done." in transcript(app)
    scenario(fake, ares_home, workspace, steps, [tool_reply(SEARCH), text_reply("Done.")])


def test_a_web_command_turn_searches_freely(fake, ares_home, workspace, tavily):
    async def steps(app, pilot):
        await app.handle_command("/web grid news")
        await idle(app, pilot)
        assert len(tavily) == 2 and not isinstance(app.screen, ApprovalScreen)
    scenario(fake, ares_home, workspace, steps, [tool_reply(SEARCH2), text_reply("Done.")])


def test_escape_halts_the_turn(fake, ares_home, workspace, tavily):
    async def steps(app, pilot):
        app.prompt.value = "what happened to the grid lately?"
        await pilot.press("enter")
        await press_when_asked(app, pilot, "escape")
        await idle(app, pilot)
        assert tavily == [] and "HALTED BY USER" in transcript(app)
    scenario(fake, ares_home, workspace, steps, [tool_reply(SEARCH), text_reply("never")])
