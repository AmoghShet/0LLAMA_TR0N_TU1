"""Tool registry: schemas, argument validation, permission flow, execution and display."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

from rich.text import Text

from . import config, theme
from .permissions import ApprovalRequest, Policy
from .prompt import neutralise

READ_MAX_LINES = 150
LIST_MAX_ENTRIES = 200


class ToolFailure(Exception):
    """A tool could not do what was asked. The message is written for the model."""


@dataclass
class Param:
    kind: type
    required: bool
    description: str
    max_chars: int = 0
    one_line: bool = False


@dataclass
class Prepared:
    """What a tool call will do, decided before anything happens."""

    kind: str  # auto | ask | refuse
    run: Optional[Callable[[], Awaitable[str]]] = None
    request: Optional[ApprovalRequest] = None
    text: str = ""


@dataclass
class Tool:
    name: str
    description: str
    params: Dict[str, Param]
    label: str
    target: Callable[[Dict[str, Any]], str]
    prepare: Callable[[Dict[str, Any], Any], Prepared]


class Toolbox:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        self._offline: Dict[str, str] = {}
        self._grants: Set[str] = set()

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def mark_offline(self, name: str, reason: str) -> None:
        self._offline[name] = reason

    def names(self) -> List[str]:
        return list(self._tools)

    def schemas(self) -> List[Dict[str, Any]]:
        kinds = {str: "string", int: "integer"}
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            name: {"type": kinds[p.kind], "description": p.description}
                            for name, p in tool.params.items()
                        },
                        "required": [n for n, p in tool.params.items() if p.required],
                    },
                },
            }
            for tool in self._tools.values()
        ]

    def status_lines(self) -> List[str]:
        lines = [f"{name}: online" for name in self._tools]
        lines += [f"{name}: offline — {reason}" for name, reason in self._offline.items()]
        return lines

    def validate(self, name: str, args: Any) -> Optional[str]:
        """Describe what is wrong in words. Never echo the arguments back."""
        tool = self._tools.get(name)
        if tool is None:
            return f"No such tool. Tools: {', '.join(self._tools)}."
        if not isinstance(args, dict):
            return f"{name} failed: the arguments must be an object. Call it again with named arguments."
        unknown = sorted(set(args) - set(tool.params))
        if unknown:
            return (f"{name} failed: it does not take the argument(s) {', '.join(unknown)}. "
                    f"It takes: {', '.join(tool.params)}.")
        for key, param in tool.params.items():
            if key not in args:
                if param.required:
                    return f"{name} failed: the argument {key} is missing. Call it again with {key}."
                continue
            value = args[key]
            if param.kind is int and isinstance(value, str) and value.isdigit():
                value = args[key] = int(value)
            if not isinstance(value, param.kind) or isinstance(value, bool):
                wanted = "a whole number" if param.kind is int else "text"
                return f"{name} failed: the argument {key} must be {wanted}."
            if isinstance(value, str):
                if "\x00" in value:
                    return f"{name} failed: the argument {key} contains a NUL character."
                if param.max_chars and len(value) > param.max_chars:
                    return (f"{name} failed: the argument {key} is longer than "
                            f"{param.max_chars} characters. Shorten it.")
                if param.one_line and "\n" in value:
                    return f"{name} failed: the argument {key} must be a single line."
        return None

    def display(self, call: Any) -> Text:
        tool = self._tools[call.name]
        return theme.tool_entry(tool.label, tool.target(call.args))

    async def execute(self, call: Any, conv: Any, io: Any) -> Tuple[str, str]:
        tool = self._tools[call.name]
        try:
            prepared = tool.prepare(call.args, conv)
            if prepared.kind == "refuse":
                return "refused", f"{call.name} failed: {prepared.text}"
            if prepared.kind == "ask" and call.key not in self._grants:
                approval = await io.approve(prepared.request)
                if approval.decision == "halt":
                    return "halt", ""
                if approval.decision == "no":
                    reason = f" Reason: {approval.reason}" if approval.reason else ""
                    return "denied", "User denied this action." + reason
                if approval.decision == "always":
                    self._grants.add(call.key)
            text = await prepared.run()
        except ToolFailure as failure:
            return "failed", f"{call.name} failed: {failure}"
        return "ran", neutralise(text)


# --- read_file ---------------------------------------------------------------

def _list_folder(path: Path) -> str:
    entries = sorted(path.iterdir(), key=lambda p: p.name.casefold())
    lines = [p.name + ("/" if p.is_dir() else "") for p in entries[:LIST_MAX_ENTRIES]]
    footer = "[more entries not shown]" if len(entries) > LIST_MAX_ENTRIES else "[end of listing]"
    return "\n".join([f"Folder {path.name}/ contains:", *lines, footer])


def _read_lines(path: Path, offset: int, limit: int) -> str:
    cap = config.TOOL_OUTPUT_CAP
    with path.open("rb") as probe:
        if b"\x00" in probe.read(8192):
            raise ToolFailure("it is a binary file and cannot be shown as text.")
    lines: List[str] = []
    used = 0
    number = 0
    more = False
    with path.open("r", errors="replace", newline="") as handle:
        while True:
            # Bounded reads, so one enormous line cannot be pulled into memory whole.
            piece = handle.readline(cap + 1)
            if not piece:
                break
            number += 1
            complete = piece.endswith("\n")
            while not complete:
                rest = handle.readline(65536)
                if not rest:
                    break
                complete = rest.endswith("\n")
            if number < offset:
                continue
            text = piece.rstrip("\r\n")
            if len(lines) == limit:
                more = True
                break
            if used + len(text) > cap:
                if lines:
                    more = True
                    break
                text = text[:cap] + " [line cut]"
            lines.append(f"{number}| {text}")
            used += len(text) + 1
            if used >= cap:
                more = bool(handle.readline(1))
                break
    if more:
        footer = f"[more lines follow — call again with offset={int(lines[-1].split('|')[0]) + 1}]"
    else:
        footer = "[end of file]"
    return "\n".join([*lines, footer])


def read_file_tool(policy: Policy) -> Tool:
    def prepare(args: Dict[str, Any], conv: Any) -> Prepared:
        path = policy.resolve(args["path"])
        offset = args.get("offset", 1)
        limit = min(args.get("limit", READ_MAX_LINES), READ_MAX_LINES)
        if offset < 1 or limit < 1:
            raise ToolFailure("offset and limit start at 1.")
        if not path.exists():
            raise ToolFailure("there is no such file or folder. Use read_file on the folder to list it.")
        if not (path.is_dir() or path.is_file()):
            raise ToolFailure("it is not a regular file or a folder.")

        async def run() -> str:
            return _list_folder(path) if path.is_dir() else _read_lines(path, offset, limit)

        credential = policy.credential(path)
        if policy.spill(path) or (policy.inside(path) and not credential):
            return Prepared("auto", run=run)
        return Prepared("ask", run=run, request=ApprovalRequest(
            action="read a file outside the workspace" if not policy.inside(path)
            else "read a file that may hold credentials",
            target=str(path), cwd=str(policy.workspace),
            warning="This looks like a credentials file." if credential else "",
            allow_always=True,
        ))

    return Tool(
        name="read_file",
        description="Read a text file with line numbers, or list a folder.",
        params={
            "path": Param(str, True, "File or folder path relative to the workspace. Use . for the workspace folder itself."),
            "offset": Param(int, False, "First line to read. Default 1."),
            "limit": Param(int, False, "Lines to read, at most 150."),
        },
        label="SCAN",
        target=lambda args: str(policy.resolve(str(args.get("path", "")))),
        prepare=prepare,
    )


def build_toolbox(policy: Policy) -> Toolbox:
    toolbox = Toolbox()
    toolbox.register(read_file_tool(policy))
    return toolbox
