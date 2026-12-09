"""Where ARES may read and write, and which shell commands run without asking.

The read-only shell rule is a convenience filter, NOT a security boundary: it decides
what is asked about, and the approval screen is the control that matters.
"""
from __future__ import annotations

import fnmatch
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from . import store

CREDENTIAL_PATTERNS = (
    ".env*", "*.pem", "*.key", "*.p12", "id_rsa*", "id_ed25519*", ".netrc", ".npmrc",
    ".git-credentials", "credentials*", "secrets.*",
    # Shell profiles: where API keys are usually exported (the owner's search key lives in one).
    ".zshrc", ".zshenv", ".zprofile", ".bashrc", ".bash_profile", ".profile",
)
SHELL_FORBIDDEN_CHARS = set(";&|><$`\\\n")
READ_ONLY_COMMANDS = {
    "ls", "cat", "head", "tail", "wc", "pwd", "stat", "du", "df", "which", "grep", "find",
}
GIT_READ_ONLY = {"status", "log", "diff", "show", "rev-parse", "branch"}
# Information commands that read no files. Each has its own argument rule (info_arguments_ok).
INFO_COMMANDS = {"date", "whoami", "uname", "uptime", "echo"}
# "git branch" with a name creates or deletes a branch; only these listing forms are read-only.
GIT_BRANCH_LISTING = {"--show-current", "-a", "-r", "-v", "-vv", "--list", "-l", "--all"}
FIND_PATTERN_OPTIONS = {"-name", "-iname", "-path", "-ipath", "-regex", "-iregex"}
FORBIDDEN_OPTIONS = {
    "find": {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0",
             "-fprintf", "-fls", "-f", "-follow"},
    "git": {"--output", "--ext-diff", "--textconv", "--show-signature"},
    # A pattern given through an option would leave the next word unchecked as "the pattern".
    "grep": {"--file", "--regexp", "--dereference-recursive"},
}
# Single-letter flags that make a command follow symlinks, or (grep) take its pattern or a
# pattern file from an option. They are refused wherever they sit in a cluster like -rS.
FORBIDDEN_FLAGS = {"find": "LH", "ls": "LH", "du": "LH", "stat": "L", "grep": "Sfe",
                   "cat": "", "head": "", "tail": "", "wc": ""}
GIT_HARDENING = ["-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
                 "-c", "gpg.program=/usr/bin/false", "-c", "log.showSignature=false"]
GIT_DIFF_HARDENING = ["--no-ext-diff", "--no-textconv"]


@dataclass
class ApprovalRequest:
    action: str
    target: str
    cwd: str
    diff: str = ""
    warning: str = ""
    allow_always: bool = False


@dataclass
class Approval:
    decision: str  # yes | always | no | halt
    reason: str = ""


def _within(path: Path, root: Path) -> bool:
    """Case-insensitive containment: this disk treats .GIT and .git as the same folder."""
    a, b = str(path).casefold(), str(root).casefold()
    return a == b or a.startswith(b.rstrip("/") + "/")


def info_arguments_ok(program: str, arguments: List[str]) -> bool:
    """date: only -u and one +FORMAT (anything else may set the clock); uname: flags only;
    whoami, uptime: nothing; echo: any words (no shell runs it, so nothing is redirected)."""
    if program == "date":
        formats = [a for a in arguments if a.startswith("+")]
        return len(formats) <= 1 and all(a == "-u" or a.startswith("+") for a in arguments)
    if program == "uname":
        return all(len(a) > 1 and a[0] == "-" and a[1:].isalpha() for a in arguments)
    if program == "echo":
        return True
    return not arguments


class Policy:
    def __init__(self, workspace: Path, paths: store.Paths, source_dir: Path, home: Path) -> None:
        self.workspace = workspace
        self.spill_dir = paths.spill_dir.resolve()
        self._private = [paths.data_dir.resolve(), paths.state_file.resolve()]
        self._private_names = [paths.data_dir.name, paths.state_file.name]
        self._protected = [paths.data_dir.resolve(), paths.state_file.resolve(),
                           source_dir.resolve()]
        # A workspace that contains the home directory is too wide to write or execute in.
        self.write_tools = not _within(home.resolve(), workspace)

    def resolve(self, raw: str) -> Path:
        """Raises OSError, RuntimeError or ValueError for a path that cannot be resolved."""
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = self.workspace / path
        return path.resolve()

    def inside(self, path: Path) -> bool:
        return path.is_relative_to(self.workspace)

    def spill(self, path: Path) -> bool:
        return path.is_relative_to(self.spill_dir)

    def protected(self, path: Path) -> bool:
        if ".git" in (part.casefold() for part in path.parts):
            return True
        return any(_within(path, root) for root in self._protected)

    def private(self, path: Path) -> bool:
        """ARES's own records (memories, traces, saved sessions): never read through a tool.
        Spilled command output is the exception: the module is pointed at it."""
        return not self.spill(path) and any(_within(path, root) for root in self._private)

    def credential(self, path: Path) -> bool:
        name = path.name.casefold()
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in CREDENTIAL_PATTERNS)

    def mentions_credentials(self, command: str) -> bool:
        try:
            words = shlex.split(command)
        except ValueError:
            return False
        return any(self.credential(Path(word)) for word in words)

    def auto_shell(self, command: str) -> Optional[List[str]]:
        """The argument list to execute without a shell, or None if the command must be asked."""
        if SHELL_FORBIDDEN_CHARS & set(command):
            return None
        try:
            words = shlex.split(command)
        except ValueError:
            return None
        if not words:
            return None
        program = words[0]
        if program in INFO_COMMANDS:
            return words if info_arguments_ok(program, words[1:]) else None
        if program == "git":
            if len(words) < 2 or words[1] not in GIT_READ_ONLY:
                return None
            arguments = words[2:]
            if words[1] == "branch" and not set(arguments) <= GIT_BRANCH_LISTING:
                return None
        elif program in READ_ONLY_COMMANDS:
            arguments = words[1:]
        else:
            return None

        forbidden = FORBIDDEN_OPTIONS.get(program, set())
        flags = FORBIDDEN_FLAGS.get(program, "")
        recursive_grep = False
        pattern_next = False
        grep_pattern_seen = False
        for word in arguments:
            is_pattern, pattern_next = pattern_next, False
            if "%G" in word:
                return None  # git signature formats run the configured gpg program
            if word.startswith("-") and not is_pattern:
                option, _, value = word.partition("=")
                if option in forbidden:
                    return None
                if not word.startswith("--"):
                    if any(flag in word[1:] for flag in flags):
                        return None
                    recursive_grep |= program == "grep" and any(f in word[1:] for f in "rR")
                recursive_grep |= program == "grep" and option == "--recursive"
                if program == "find" and option in FIND_PATTERN_OPTIONS:
                    pattern_next = True
                if not value:
                    if "/" in word or "~" in word:
                        return None
                    continue
                word = value
            elif program == "grep" and not grep_pattern_seen:
                grep_pattern_seen = True  # the search pattern itself may be any text
                continue
            if not is_pattern and (any(c in word for c in "*?[{") or word.startswith("~")):
                return None
            if program == "df":
                continue  # df reports on file systems; its arguments are not files to read
            if program == "git" and ":" in word:
                word = word.split(":", 1)[1] or "."  # HEAD:path names a file in a revision
            try:
                path = self.resolve(word)
            except (OSError, RuntimeError, ValueError):
                return None
            if not self.inside(path) or self.credential(path) or self.private(path):
                return None

        if recursive_grep:
            # A recursive search would otherwise print credential files it walks past.
            # ...and ARES's own records, when the workspace contains them (the home folder).
            words = [words[0], *(f"--exclude={pattern}" for pattern in CREDENTIAL_PATTERNS),
                     f"--exclude-dir={self._private_names[0]}", f"--exclude={self._private_names[1]}",
                     *words[1:]]
        if program == "git":
            extra = GIT_DIFF_HARDENING if words[1] in ("log", "diff", "show") else []
            return ["git", *GIT_HARDENING, words[1], *extra, *arguments]
        return words
