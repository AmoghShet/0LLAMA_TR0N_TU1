from __future__ import annotations

import stat
import subprocess
from pathlib import Path

import pytest

import ares.voice as voice
from ares.approval import ApprovalScreen
from tests.fake_ollama import text_reply, tool_reply
from tests.helpers import idle, make_app, run, submit, transcript, until

SIZE = (120, 40)
REAL_HELPER = Path(voice.__file__).parent / "rx" / "ares_rx"

SPEAK = '''#!/usr/bin/env python3
import json, sys, time
def emit(**event):
    print(json.dumps(event), flush=True)
emit(type="level", db=-20.0)
emit(type="volatile", text="hel")
emit(type="volatile", text="hello")
emit(type="final", text="hello")
emit(type="volatile", text=" wor")
emit(type="final", text=" world")
emit(type="volatile", text=" and mo")
for line in sys.stdin:
    if line.strip() == "stop":
        break
emit(type="final", text=" and more")
emit(type="done")
'''
FAIL = '''#!/usr/bin/env python3
import json, sys
print(json.dumps({"type": "error", "code": "%s", "text": "%s"}), flush=True)
sys.exit(1)
'''


def helper(monkeypatch, tmp_path, source):
    path = tmp_path / "fake_rx"
    path.write_text(source)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(voice, "HELPER", path)


def scenario(fake, ares_home, workspace, steps, script=()):
    fake.script += list(script)

    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.4)
            await steps(app, pilot)
    run(body())


def test_heard_text_assembly():
    heard = voice.Heard()
    for event in ({"type": "volatile", "text": "ter"}, {"type": "final", "text": "Terminal"},
                  {"type": "volatile", "text": " is"}, {"type": "final", "text": " is ready."}):
        heard.apply(event)
    assert heard.text == "Terminal is ready." and heard.volatile == ""
    assert voice.level_bar(-90) == "▁" and voice.level_bar(0) == "█"


def test_missing_helper_says_how_to_build_it(fake, ares_home, workspace):
    async def steps(app, pilot):
        await pilot.press("ctrl+r")
        await pilot.pause(0.2)
        assert not app.listening
        assert "RECEIVING OFFLINE — build it: swiftc -O ares/rx/ares_rx.swift" in transcript(app)
    scenario(fake, ares_home, workspace, steps)


def test_live_text_fills_the_prompt_and_waits_for_enter(fake, ares_home, workspace, monkeypatch, tmp_path):
    helper(monkeypatch, tmp_path, SPEAK)

    async def steps(app, pilot):
        app.prompt.value = "note: "
        await pilot.press("ctrl+r")
        await until(lambda: app.prompt.value.endswith("and mo"), pilot)
        assert app.listening and app.prompt.value == "note: hello world and mo"
        assert "RECEIVING" in app.prompt._border_title.plain
        await pilot.press("ctrl+r")
        await until(lambda: not app.listening, pilot)
        await pilot.pause(0.1)
        assert not app.listening and app.prompt.value == "note: hello world and more"
        assert app.prompt._border_subtitle.plain == "HEARD — Enter to send"
        assert fake.requests == []  # nothing is sent until the user presses Enter
        await pilot.press("enter")
        await idle(app, pilot)
        assert fake.requests[-1]["messages"][1]["content"] == "note: hello world and more"
    scenario(fake, ares_home, workspace, steps)


def test_escape_cancels_listening_and_restores_the_prompt(fake, ares_home, workspace, monkeypatch, tmp_path):
    helper(monkeypatch, tmp_path, SPEAK)

    async def steps(app, pilot):
        app.prompt.value = "keep me"
        await pilot.press("ctrl+r")
        await until(lambda: app.prompt.value.startswith("keep mehello"), pilot)
        assert app.prompt.value.startswith("keep mehello")
        await pilot.press("escape")
        await until(lambda: not app.listening, pilot)
        await pilot.pause(0.2)
        assert not app.listening and app.prompt.value == "keep me"
        assert subprocess.run(["pgrep", "-f", "fake_rx"], capture_output=True).stdout == b""
    scenario(fake, ares_home, workspace, steps)


def test_escape_stops_listening_before_it_interrupts_a_turn(fake, ares_home, workspace, monkeypatch, tmp_path):
    helper(monkeypatch, tmp_path, SPEAK)

    async def steps(app, pilot):
        await submit(app, pilot, "STALL SLOW answer")
        await pilot.pause(0.3)
        await pilot.press("ctrl+r")
        await pilot.pause(0.2)
        assert app.busy and app.listening
        await pilot.press("escape")
        await until(lambda: not app.listening, pilot)
        assert app.busy and not app.listening
        await pilot.press("escape")
        await idle(app, pilot)
        assert "HALTED BY USER" in transcript(app)
    scenario(fake, ares_home, workspace, steps)


@pytest.mark.parametrize("code, fix_shown", [("mic", True), ("error", False)])
def test_helper_errors(fake, ares_home, workspace, monkeypatch, tmp_path, code, fix_shown):
    helper(monkeypatch, tmp_path, FAIL % (code, "microphone delivered only silence"))

    async def steps(app, pilot):
        app.prompt.value = "draft"
        await pilot.press("ctrl+r")
        await until(lambda: "RECEIVING failed" in transcript(app), pilot)
        await pilot.pause(0.1)
        text = transcript(app)
        assert "RECEIVING failed: microphone delivered only silence" in text
        assert ("Allow the microphone for your terminal app" in text) == fix_shown
        assert not app.listening and app.prompt.value == "draft"
    scenario(fake, ares_home, workspace, steps)


def test_voice_input_cannot_start_under_the_approval_screen(fake, ares_home, workspace, monkeypatch, tmp_path):
    helper(monkeypatch, tmp_path, SPEAK)
    write = {"name": "write_file", "args": {"path": "a.txt", "content": "x"}}

    async def steps(app, pilot):
        await submit(app, pilot, "write it")
        for _ in range(60):
            await pilot.pause(0.05)
            if isinstance(app.screen, ApprovalScreen):
                break
        await pilot.pause(0.8)
        await pilot.press("ctrl+r")
        await pilot.pause(0.3)
        assert not app.listening and isinstance(app.screen, ApprovalScreen)
        await pilot.press("escape")
        await idle(app, pilot)
    scenario(fake, ares_home, workspace, steps, [tool_reply(write), text_reply("never")])


@pytest.mark.skipif(not REAL_HELPER.exists(), reason="speech helper not built")
def test_real_helper_transcribes_a_file(monkeypatch, tmp_path):
    """File mode only: speech is rendered to a file by `say -o`; no sound, no microphone."""
    aiff, wav = tmp_path / "clip.aiff", tmp_path / "clip.wav"
    subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), "The grid has seven sectors."], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)], check=True)
    monkeypatch.setattr(voice, "HELPER", REAL_HELPER)

    async def body():
        heard, kinds = voice.Heard(), []
        async for event in voice.Receiver("en-IN", file=wav).events():
            kinds.append(event["type"])
            heard.apply(event)
        return heard.text, kinds
    text, kinds = run(body())
    assert "grid" in text.lower() and ("seven" in text.lower() or "7" in text)
    assert kinds[-1] == "done" and "volatile" in kinds and "final" in kinds


# --- TRANSMIT ----------------------------------------------------------------

import pathlib  # noqa: E402

import numpy as np  # noqa: E402

SPOKEN_REPLY = ("Two findings. See https://docs.example/x for more.\n\n```python\nprint('never spoken')\n```\n"
                "The **port** is 8443.")


def with_speech_model(fake):
    fake.models.append("phonon:31m-en")
    fake.capabilities["phonon:31m-en"] = ["speech"]


def test_sentences_skip_code_urls_and_markup():
    splitter = voice.Sentences()
    said = []
    for fragment in ("Three find", "ings. First, see https://x.example/a now. ", "Code:\n```py",
                     "thon\nprint(1)\n``", "`\nDone *here*. Tail"):
        said += splitter.feed(fragment)
    assert said == ["Three findings.", "First, see now.", "Code:", "Done here."]
    assert splitter.flush() == ["Tail"]
    whole = voice.Sentences()  # the same reply arriving as one piece
    assert whole.feed("One. ```\ncode\n```\nTwo *bold*. Three") == ["One.", "Two bold."]
    assert whole.flush() == ["Three"]
    silenced = voice.Sentences()
    assert silenced.feed("Before. ```\nnever closed\nstill code. More.") == ["Before."]
    assert silenced.flush() == []


def test_effects_neither_clip_nor_silence():
    tone = (np.sin(np.arange(24000) * 2 * np.pi * 220 / 24000) * 0.9).astype(np.float32)
    for name, effect in voice.EFFECTS.items():
        shaped = effect(tone)
        assert shaped.dtype == np.float32 and len(shaped) == len(tone), name
        assert float(np.max(np.abs(shaped))) <= 1.0 and float(np.sqrt(np.mean(shaped ** 2))) > 0.05, name


def test_nothing_imports_scipy():
    source = pathlib.Path(voice.__file__).parent
    for path in source.glob("*.py"):
        text = path.read_text()
        assert "import scipy" not in text and "from scipy" not in text, path.name


def test_speech_model_is_not_offered_as_a_chat_module(fake, ares_home, workspace):
    with_speech_model(fake)

    async def steps(app, pilot):
        assert "phonon:31m-en" not in app.model_names and "phonon:31m-en" in app.installed
        assert "TRACK    modules found … 4" in transcript(app)
    scenario(fake, ares_home, workspace, steps)


def test_voice_needs_the_speech_model(fake, ares_home, workspace, sink):
    async def steps(app, pilot):
        await app.handle_command("/voice on")
        assert not app.voice_on and "VOICE MODULE MISSING — run: ollama pull phonon:31m-en" in transcript(app)
        assert sink.written == []
    scenario(fake, ares_home, workspace, steps)


def test_replies_are_spoken_sentence_by_sentence(fake, ares_home, workspace, sink):
    with_speech_model(fake)

    async def steps(app, pilot):
        await app.handle_command("/think on")
        await app.handle_command("/voice on")
        assert app.voice_on and app.think() is False
        assert "Reasoning switched off for spoken replies." in transcript(app)
        await submit(app, pilot, "report")
        await idle(app, pilot)
        await until(lambda: len(sink.written) == 3, pilot)
        assert fake.spoken == ["Two findings.", "See for more.", "The port is 8443."]
        assert len(sink.written) == 3 and all(len(w) == 2400 for w in sink.written)
        sent = fake.requests[-1]["messages"]
        assert sent[1]["content"].startswith("[ARES SYSTEM] Voice output is on")
        await app.handle_command("/clear")
        await pilot.pause(0.7)
        assert app.conv.messages[0]["content"].startswith("[ARES SYSTEM] Voice output is on")
        await app.handle_command("/voice off")
        assert not app.voice_on and sink.closed
        assert app.conv.messages[-1]["content"].startswith("[ARES SYSTEM] Voice output is off")
    scenario(fake, ares_home, workspace, steps, [text_reply(SPOKEN_REPLY)])


def test_escape_cuts_speech_and_failed_turns_are_not_spoken(fake, ares_home, workspace, sink):
    with_speech_model(fake)

    async def steps(app, pilot):
        await app.handle_command("/voice on")
        await submit(app, pilot, "report")
        await idle(app, pilot)
        await until(lambda: len(sink.written) == 2, pilot)
        assert app.transmitter.speaking  # the fake sink never drains
        await pilot.press("escape")
        await pilot.pause(0.2)
        assert not app.transmitter.speaking and "TRANSMISSION HALTED" in transcript(app)
        spoken_before = len(fake.spoken)
        await submit(app, pilot, "EMPTY")
        await idle(app, pilot)
        await pilot.pause(0.3)
        assert len(fake.spoken) == spoken_before and not app.transmitter.speaking
    scenario(fake, ares_home, workspace, steps, [text_reply("One sentence. Another sentence.")])


def test_cut_drops_the_sentence_still_being_synthesised(sink):
    import asyncio

    class SlowClient:
        async def speech(self, text):
            await asyncio.sleep(0.2)
            return (b"\x10\x20" * 2400)

    async def body():
        transmitter = voice.Transmitter(SlowClient(), sink, "machine")
        worker = asyncio.ensure_future(transmitter.run())
        transmitter.feed("First sentence. Second sentence. ")
        await asyncio.sleep(0.05)   # the first request is in flight
        transmitter.cut()
        await asyncio.sleep(0.4)
        assert sink.written == [] and not transmitter.speaking
        transmitter.feed("After the cut. ")
        await asyncio.sleep(0.4)
        assert len(sink.written) == 1
        worker.cancel()
    run(body())


def test_a_reply_that_fails_midway_is_cut_off(fake, ares_home, workspace, sink):
    with_speech_model(fake)

    async def steps(app, pilot):
        await app.handle_command("/voice on")
        await submit(app, pilot, "MIDERR report")
        await idle(app, pilot)
        await pilot.pause(0.3)
        assert "requires more system memory" in transcript(app)
        assert sink.cleared >= 1 and not app.transmitter.speaking
    scenario(fake, ares_home, workspace, steps)
