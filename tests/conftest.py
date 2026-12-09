from __future__ import annotations

import pathlib

import pytest

REAL_STATE = pathlib.Path.home() / ".tron_ares_state.json"


def _stamp():
    return REAL_STATE.stat().st_mtime_ns if REAL_STATE.exists() else None


@pytest.fixture(scope="session", autouse=True)
def real_state_untouched():
    before = _stamp()
    yield
    assert _stamp() == before, "the owner's real state file was modified during the test run"


@pytest.fixture(autouse=True)
def ares_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("ARES_HOME", str(home))
    return home


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "workspace"
    folder.mkdir()
    return folder.resolve()


@pytest.fixture
def fake():
    from tests.fake_ollama import FakeOllama

    server = FakeOllama()
    yield server
    server.close()


@pytest.fixture(autouse=True)
def clipboard(monkeypatch):
    """Nothing in a test run may touch the real clipboard."""
    copied = []
    import ares.app

    monkeypatch.setattr(ares.app, "copy_to_clipboard", copied.append)
    return copied


@pytest.fixture(autouse=True)
def no_real_voice(monkeypatch, tmp_path):
    """No test may start the real speech helper (it would open the microphone)."""
    import ares.voice

    monkeypatch.setattr(ares.voice, "HELPER", tmp_path / "no-such-helper")


class FakeSink:
    """Stands in for the loudspeaker: remembers what it was given and plays nothing."""

    def __init__(self):
        self.written = []
        self.pending = 0
        self.cleared = 0
        self.closed = False

    def write(self, samples):
        self.written.append(samples)
        self.pending += len(samples)

    def clear(self):
        self.pending = 0
        self.cleared += 1

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def sink(monkeypatch):
    """No test may open a real audio output stream."""
    import ares.voice

    made = FakeSink()
    monkeypatch.setattr(ares.voice, "make_sink", lambda: made)
    return made


@pytest.fixture(autouse=True)
def no_real_search(monkeypatch):
    """No test reads the real search key or reaches a real search engine."""
    import ares.web

    def offline(query):
        raise RuntimeError("no network in tests")

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(ares.web, "ddgs_text", offline)
