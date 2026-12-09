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
