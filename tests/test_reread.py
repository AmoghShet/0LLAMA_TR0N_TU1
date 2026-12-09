"""V2.2 R6: a turn that had to re-read the whole context says so, once, under the turn."""
from __future__ import annotations

from tests.fake_ollama import done_chunk
from tests.helpers import idle, make_app, run, submit, transcript


def reply(text, cached, prompt_seconds):
    done = dict(done_chunk(prompt_tokens=1800), prompt_eval_cached_count=cached,
                prompt_eval_duration=int(prompt_seconds * 1e9), load_duration=50_000_000)
    return [{"message": {"role": "assistant", "content": text}}, done]


def test_lost_cache_on_a_later_step_is_reported(fake, ares_home, workspace):
    fake.script += [reply("first", 0, 9.5), reply("second", 1700, 0.4), reply("third", 0, 13.5)]

    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.4)
            for text in ("one", "two", "three"):
                await submit(app, pilot, text)
                await idle(app, pilot)
            notes = [line for line in transcript(app).splitlines() if line.startswith("context re-read")]
            assert len(notes) == 1 and notes[0].startswith("context re-read: 14 s")
            assert "memory was short" in notes[0] and "ibm/granite4:3b-h" in notes[0]
            assert transcript(app).index("third") < transcript(app).index("context re-read")
    run(body())


def test_short_re_read_is_not_reported(fake, ares_home, workspace):
    fake.script += [reply("first", 0, 1.0), reply("second", 0, 4.0)]

    async def body():
        app = make_app(fake.url, ares_home, workspace, model="ibm/granite4:3b-h")
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.4)
            for text in ("one", "two"):
                await submit(app, pilot, text)
                await idle(app, pilot)
            assert "context re-read" not in transcript(app)
    run(body())
