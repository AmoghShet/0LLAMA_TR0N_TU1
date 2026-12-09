"""Tool registry: schemas, argument validation, execution and transcript display."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from rich.text import Text

from . import config, theme
from .prompt import neutralise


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
class Tool:
    name: str
    description: str
    params: Dict[str, Param]
    run: Callable[[Dict[str, Any]], Awaitable[str]]
    label: str
    target: Callable[[Dict[str, Any]], str]


class Toolbox:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        self._offline: Dict[str, str] = {}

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
            text = await tool.run(call.args)
        except ToolFailure as failure:
            return "failed", f"{call.name} failed: {failure}"
        return "ran", neutralise(text)
