"""V2.1 W4: stronger voice presets, /voice fx, and the saved choice."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

import ares.voice as voice
from ares import config, store
from tests.helpers import make_app, run, transcript

RATE = config.SPEECH_SAMPLE_RATE


def speechlike(seconds=3.0):
    """A pitched, syllable-modulated test signal (no real speech is needed for these checks)."""
    t = np.arange(int(seconds * RATE)) / RATE
    voiced = sum(np.sin(2 * np.pi * k * 140 * t) / k for k in range(1, 20))
    return (0.3 * voiced * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) / 3).astype(np.float32)


@pytest.mark.parametrize("name", ["program", "grid", "core"])
def test_new_presets_are_pure_bounded_and_fast(name):
    x = speechlike()
    started = time.perf_counter()
    y = voice.EFFECTS[name](x)
    took = time.perf_counter() - started
    assert y.dtype == np.float32 and len(y) == len(x) and np.all(np.isfinite(y))
    assert np.max(np.abs(y)) <= voice.CEILING + 1e-6
    assert np.array_equal(y, voice.EFFECTS[name](x))  # one sentence in, the same sound out
    assert took < 0.2 * len(x) / RATE
    assert not np.allclose(y, x / max(np.max(np.abs(x)), 1e-9), atol=0.05)


def test_default_is_program():
    assert config.VOICE_FX == "program" and store.State().voice_fx == "program"


def test_state_without_voice_fx_still_loads(ares_home):
    paths = store.Paths(ares_home)
    paths.state_file.write_text(json.dumps({"active_model": None, "ares_memory": ["x"]}))
    assert store.load_state(paths).voice_fx == "program"


def test_voice_fx_lists_switches_and_saves(fake, ares_home, workspace):
    fake.models.append(config.SPEECH_MODEL)

    async def body():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.4)
            await app.handle_command("/voice fx")
            assert "VOICE EFFECTS: dry · light · machine · program · grid · core   (active: program)" \
                in transcript(app)
            await app.handle_command("/voice on")
            assert app.transmitter.effect == "program"
            await app.handle_command("/voice fx grid")
            assert app.transmitter.effect == "grid" and "VOICE EFFECT — grid" in transcript(app)
            saved = json.loads(store.Paths(ares_home).state_file.read_text())
            assert saved["voice_fx"] == "grid"
            await app.handle_command("/voice fx loud")
            assert "No voice effect named loud" in transcript(app) and app.transmitter.effect == "grid"
            await app.handle_command("/voice off")
    run(body())

    async def again():
        app = make_app(fake.url, ares_home, workspace)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.4)
            await app.handle_command("/voice on")
            assert app.transmitter.effect == "grid"  # the saved choice, not the constant
            await app.handle_command("/voice off")
    run(again())
