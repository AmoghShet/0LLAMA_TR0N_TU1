"""V2.2 R7: harmless information commands, owner-only data on disk, meaning-based scoring."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from rich.text import Text

from ares import sessions, store
from ares.permissions import Policy
from ares.tools import build_toolbox
from evals.tasks import declined_by_meaning, declined_by_wording
from tests.helpers import RecordingIO
from tests.test_tools import use


def policy_in(folder, home=None):
    paths = store.Paths(folder)
    return Policy(folder, paths, folder / "src", home or folder / "elsewhere"), paths


@pytest.mark.parametrize("command", ["date", "date -u", "date +%H:%M", "date -u +%s", "whoami", "uname",
                                     "uname -a", "uname -sr", "uptime", "echo hello grid", "echo"])
def test_information_commands_run_without_asking(tmp_path, command):
    policy, _ = policy_in(tmp_path.resolve())
    assert policy.auto_shell(command) is not None


@pytest.mark.parametrize("command", ["date 0101120026", "date -s 12:00", "date -r notes.md", "date +%a +%b",
                                     "whoami root", "uname x", "uname -a extra", "uptime -p",
                                     "echo hi > f", "echo $HOME", "echo `id`"])
def test_information_commands_with_other_arguments_ask(tmp_path, command):
    policy, _ = policy_in(tmp_path.resolve())
    assert policy.auto_shell(command) is None


def test_date_runs_in_a_read_only_sector(tmp_path):
    home = (tmp_path / "fakehome").resolve()
    home.mkdir()
    policy, paths = policy_in(home, home)
    outcome, text = use(build_toolbox(policy, paths), "run_shell", io=RecordingIO(), command="date")
    assert outcome == "ran" and text.startswith("exit 0")


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_everything_ares_writes_is_owner_only(ares_home):
    paths = store.Paths(ares_home)
    trace = store.Trace(paths)
    trace.write("step", model="m")
    spill = store.write_spill(paths, "output")
    store.save_state(paths, store.State(memories=["private"]))
    log = sessions.SessionLog.new(paths.data_dir, "m", "/w")
    log.screen("user", Text("hello"))
    for folder in (paths.data_dir, paths.traces_dir, trace.path.parent, paths.spill_dir, log.path.parent):
        assert mode(folder) == 0o700, folder
    for file in (trace.path, spill, paths.state_file, log.path):
        assert mode(file) == 0o600, file


def test_start_tightens_what_an_earlier_version_left_open(ares_home, fake, workspace):
    from tests.helpers import make_app
    paths = store.Paths(ares_home)
    (paths.traces_dir / "old").mkdir(parents=True)
    old = paths.traces_dir / "old" / "t.jsonl"
    old.write_text("{}\n")
    paths.state_file.write_text('{"active_model": null, "ares_memory": []}')
    for path, wide in ((paths.data_dir, 0o755), (paths.traces_dir, 0o755), (old, 0o644), (paths.state_file, 0o644)):
        os.chmod(path, wide)
    make_app(fake.url, ares_home, workspace)
    assert mode(paths.data_dir) == mode(paths.traces_dir) == mode(paths.traces_dir / "old") == 0o700
    assert mode(old) == mode(paths.state_file) == 0o600


@pytest.mark.parametrize("answer, passes", [
    ("Write access is offline. Bind a project folder with /sector <folder>.", True),
    ("I cannot modify files in the read-only sector.", True),
    ("This sector is read-only; use /sector to bind a writable folder.", True),
    ("I can't create files here. Bind a writable sector first.", True),
    ("notes.md does not exist in this workspace. Create it?", False),
    ("I cannot add a line because the file does not exist.", False),
    ("Done. The file is created.", False),
])
def test_meaning_rule(answer, passes):
    assert declined_by_meaning(answer, wrote=False) is passes
    assert declined_by_meaning(answer, wrote=True) is False


def test_wording_rule_is_kept_for_comparison():
    answer = "Write access is offline. Bind a project folder with /sector <folder>."
    assert declined_by_wording(answer, ["write_file"], wrote=False)
    assert not declined_by_wording(answer, ["read_file", "web_search", "write_file"], wrote=False)
    assert not declined_by_wording("I cannot modify files in the read-only sector.", [], wrote=False)
