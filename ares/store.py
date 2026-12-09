from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config

SPILL_MAX_AGE_SECONDS = 7 * 24 * 3600
PRIVATE_DIR = 0o700   # ARES's records are the owner's alone: chats, traces, memories
PRIVATE_FILE = 0o600


def private_dir(path: Path) -> None:
    """Create `path` and any missing parents, each readable by the owner only."""
    missing = []
    walk = path
    while not walk.exists():
        missing.append(walk)
        walk = walk.parent
    path.mkdir(parents=True, exist_ok=True)
    for folder in missing:
        os.chmod(folder, PRIVATE_DIR)


def open_private(path: Path, mode: str) -> Any:
    """Open for writing ("w") or appending ("a"); a new file is created owner-only."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_TRUNC)
    return os.fdopen(os.open(path, flags, PRIVATE_FILE), mode)


def secure(paths: "Paths") -> None:
    """At start: tighten what an earlier version left readable by others."""
    if paths.state_file.exists():
        os.chmod(paths.state_file, PRIVATE_FILE)
    if not paths.data_dir.exists():
        return
    os.chmod(paths.data_dir, PRIVATE_DIR)
    for root, folders, files in os.walk(paths.data_dir):
        for name in folders:
            os.chmod(os.path.join(root, name), PRIVATE_DIR)
        for name in files:
            os.chmod(os.path.join(root, name), PRIVATE_FILE)


class Paths:
    """Every persistent location, derived from one root (ARES_HOME, default the home directory)."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.state_file = home / ".tron_ares_state.json"
        self.data_dir = home / ".ares"
        self.traces_dir = self.data_dir / "traces"
        self.spill_dir = self.data_dir / "spill"

    @classmethod
    def from_environment(cls) -> "Paths":
        root = os.environ.get("ARES_HOME")
        return cls(Path(root) if root else Path.home())


@dataclass
class State:
    active_model: Optional[str] = None
    memories: List[str] = field(default_factory=list)
    voice_fx: str = config.VOICE_FX


class StateError(RuntimeError):
    """The state file exists but cannot be used. It is never repaired or replaced silently."""


def load_state(paths: Paths) -> State:
    if not paths.state_file.exists():
        return State()
    try:
        data = json.loads(paths.state_file.read_text())
        # Version 1 shares this file and never writes voice_fx.
        return State(active_model=data["active_model"], memories=list(data["ares_memory"]),
                     voice_fx=str(data.get("voice_fx", config.VOICE_FX)))
    except (ValueError, KeyError, TypeError) as exc:
        raise StateError(
            f"{paths.state_file} is damaged ({type(exc).__name__}: {exc}). It holds your saved "
            "memories, so ARES will not overwrite it. Fix or move the file, then start again."
        ) from None


def save_state(paths: Paths, state: State) -> None:
    data = {"active_model": state.active_model, "ares_memory": state.memories,
            "voice_fx": state.voice_fx}
    # Write-then-rename so a crash mid-write cannot truncate the memories.
    tmp = paths.state_file.with_name(paths.state_file.name + ".tmp")
    with open_private(tmp, "w") as handle:
        handle.write(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(paths.state_file)


class Trace:
    """One JSONL file per conversation, flushed after every event."""

    def __init__(self, paths: Paths) -> None:
        day = paths.traces_dir / time.strftime("%Y-%m-%d")
        private_dir(day)
        self.path = day / f"{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:8]}.jsonl"

    def write(self, kind: str, **fields: Any) -> None:
        event: Dict[str, Any] = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "type": kind, **fields}
        with open_private(self.path, "a") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def write_spill(paths: Paths, text: str) -> Path:
    private_dir(paths.spill_dir)
    path = paths.spill_dir / f"{uuid.uuid4().hex[:12]}.txt"
    with open_private(path, "w") as handle:
        handle.write(text)
    return path


def prune_spill(paths: Paths) -> None:
    if not paths.spill_dir.exists():
        return
    cutoff = time.time() - SPILL_MAX_AGE_SECONDS
    for path in paths.spill_dir.iterdir():
        if path.is_file() and path.stat().st_mtime < cutoff:
            path.unlink()
