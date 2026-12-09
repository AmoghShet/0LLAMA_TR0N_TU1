"""The turn loop: one user turn, any number of model requests and tool calls, every guard.

Nothing here imports Textual. The UI is reached only through a TurnIO object.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Set, Tuple

from . import config
from .prompt import NOTE_MARK, harness_note, neutralise
from .web import urls_in

MASK_TEXT = "[output of {tool} removed to save context; call again if needed]"
MASK_MIN_CHARS = 200

NOTE_CUT = "Your reply was cut off. Make one tool call with shorter arguments, or answer briefly."
NOTE_TEXT_CALL = (
    "Your tool call was written as text and was not run. "
    "Use the tool-calling interface. Tools: {names}."
)
NOTE_EMPTY_TOOLS = "Your reply was empty. Answer the User, or call one of: {names}."
NOTE_EMPTY = "Your reply was empty. Answer the User's last message."
NOTE_STEP_LIMIT = (
    "Step limit reached. For this reply only, answer in text: what you did and what remains."
)
RESULT_CUT = "Not run: your reply was cut off at the output limit."
RESULT_REPEAT = (
    "Not run: identical to your previous call. Its result is above; change the arguments or answer."
)
RESULT_STEP_LIMIT = "Not run: step limit reached."
RESULT_CONTEXT = "Not run: context is full."
RESULT_INTERRUPTED = "Interrupted by user."
REREAD_SECONDS = 5.0
PROFILE_MISMATCH = (
    "profile mismatch: this module reasons even with reasoning off — /think on, or switch module"
)
WEB_WORDS = re.compile(r"\b(web|online|internet|google)\b", re.I)


def web_requested(text: str) -> bool:
    """The User asked for the web in words; "search" alone does not count ("search this folder")."""
    return bool(WEB_WORDS.search(text))


CONTEXT_FULL = ("CONTEXT FULL — /compact summarises the older turns, or /clear starts a new session "
                "(memories are kept)")
COMPACT_KEEP_TOKENS = 1500
COMPACT_NUM_PREDICT = 512
COMPACT_REQUEST = (
    "Summarise the conversation above for your own later use: the User's goals, the facts and decisions "
    "stated, the files and web addresses touched, and anything left unfinished. At most 200 words, plain "
    "text. Include nothing that was not said."
)
COMPACT_NOTE = (
    "Summary of the earlier part of this conversation, written by you (ARES) when it was compacted. "
    "It may have lost detail.\n{summary}"
)


class ToolCall:
    def __init__(self, raw: Dict[str, Any]) -> None:
        self.raw = raw
        function = raw.get("function") or {}
        self.name: str = str(function.get("name", ""))
        self.args: Any = function.get("arguments")

    @property
    def key(self) -> str:
        return self.name + json.dumps(self.args, sort_keys=True, default=str)


@dataclass
class Usage:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    eval_tokens: int = 0
    eval_seconds: float = 0.0
    done_reason: str = ""
    load_seconds: float = 0.0
    prompt_eval_seconds: float = 0.0


@dataclass
class TurnResult:
    status: str
    detail: str = ""
    produced: bool = False
    returned_text: str = ""
    requests: int = 0
    calls: int = 0
    eval_tokens: int = 0
    eval_seconds: float = 0.0
    seconds: float = 0.0
    reread_seconds: float = 0.0  # prompt evaluation on later steps that found no cached tokens


class TurnIO(Protocol):
    def step_started(self, index: int) -> None: ...
    def reasoning(self, text: str) -> None: ...
    def reply(self, text: str) -> None: ...
    def reply_rejected(self, reason: str) -> None: ...
    def tool_started(self, call: ToolCall) -> None: ...
    def tool_finished(self, call: ToolCall, outcome: str, text: str) -> None: ...
    def note(self, text: str) -> None: ...
    def usage(self, usage: Usage) -> None: ...


class Toolbox(Protocol):
    def schemas(self) -> List[Dict[str, Any]]: ...
    def names(self) -> List[str]: ...
    def validate(self, name: str, args: Any) -> Optional[str]: ...

    async def execute(self, call: ToolCall, conv: "Conversation", io: Any) -> Tuple[str, str]:
        """Return (outcome, result text). Outcome: ran, failed, denied, refused or halt."""


class NullTrace:
    def write(self, kind: str, **fields: Any) -> None:
        pass


class Conversation:
    """Append-only message history with a frozen system prompt in two variants."""

    def __init__(self, system_plain: str, system_tools: str, trace: Any = None) -> None:
        self.system = {False: system_plain, True: system_tools}
        self.messages: List[Dict[str, Any]] = []
        self.seen_urls: Set[str] = set()
        self.trace = trace if trace is not None else NullTrace()
        self.last_result: Optional[TurnResult] = None
        self.last_usage = Usage()
        self.requests = 0
        self.generation = 0  # bumped when the history is replaced (/compact, /resume)
        # This turn's answer about web search: True allowed, False declined, None not asked yet.
        self.search_permission: Optional[bool] = None
        # Files this conversation may overwrite: path -> ((mtime_ns, size) when last read or written,
        # index of the read's tool result, None for ARES's own write). See may_overwrite.
        self.files: Dict[str, Tuple[Tuple[int, int], Optional[int]]] = {}
        self._base_tokens = 0
        self._pending_chars = len(system_tools)

    def add(self, message: Dict[str, Any], *, counted: bool = False) -> None:
        """`counted` marks a model reply whose tokens the last usage report already includes."""
        self.messages.append(message)
        if not counted:
            self._pending_chars += len(json.dumps(message, ensure_ascii=False))

    def estimate(self) -> int:
        return self._base_tokens + self._pending_chars // 4

    def size_state(self) -> Tuple[int, int]:
        return self._base_tokens, self._pending_chars

    def restore_size(self, state: Tuple[int, int]) -> None:
        self._base_tokens, self._pending_chars = state

    def record_usage(self, usage: Usage) -> None:
        self.last_usage = usage
        self._base_tokens = usage.prompt_tokens + usage.eval_tokens
        self._pending_chars = 0

    def request_messages(self, tools: bool) -> List[Dict[str, Any]]:
        return [{"role": "system", "content": self.system[tools]}] + self.messages

    def replace_messages(self, messages: List[Dict[str, Any]]) -> None:
        """New history under the same frozen system prompt; the size estimate starts over."""
        self.messages = messages
        self.generation += 1
        self.files = {}  # what was read is no longer in the conversation word for word
        self._base_tokens = 0
        self._pending_chars = len(self.system[True]) + sum(
            len(json.dumps(m, ensure_ascii=False)) for m in messages)

    def remember_file(self, path: Any, *, read: bool) -> None:
        """Called after read_file returns a file (the result is the next message) or ARES writes one."""
        stat = path.stat()
        self.files[str(path)] = ((stat.st_mtime_ns, stat.st_size), len(self.messages) if read else None)

    def may_overwrite(self, path: Any) -> bool:
        """Read (or written by ARES) in this conversation, and unchanged on disk since."""
        known = self.files.get(str(path))
        if known is None:
            return False
        stat = path.stat()
        return known[0] == (stat.st_mtime_ns, stat.st_size)

    def mask_old_tool_results(self) -> bool:
        """Blank every substantial tool result except the two most recent ones."""
        substantial = [
            i for i, m in enumerate(self.messages)
            if m.get("role") == "tool" and len(m["content"]) > MASK_MIN_CHARS
            and not m["content"].startswith("[output of ")
        ]
        removed = 0
        for index in substantial[:-2]:
            message = self.messages[index]
            content = message["content"]
            message["content"] = MASK_TEXT.format(tool=message.get("tool_name", "tool"))
            removed += len(content) - len(message["content"])
        masked = set(substantial[:-2])
        # A read whose result is gone from the conversation no longer counts for overwriting.
        self.files = {path: known for path, known in self.files.items() if known[1] not in masked}
        self._pending_chars -= removed
        return removed > 0


@dataclass
class _Reply:
    text: str = ""
    calls: List[ToolCall] = field(default_factory=list)
    usage: Optional[Usage] = None
    error: Optional[str] = None
    reasoning_chars: int = 0

    @property
    def done_reason(self) -> str:
        return self.usage.done_reason if self.usage else ""

    def message(self) -> Dict[str, Any]:
        message: Dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.calls:
            message["tool_calls"] = [call.raw for call in self.calls]
        return message


@dataclass
class _Turn:
    calls: int = 0
    format_errors: int = 0
    last_key: Optional[str] = None
    repeats: int = 0
    requests: int = 0
    produced: bool = False
    eval_tokens: int = 0
    eval_seconds: float = 0.0
    in_flight: Optional[_Reply] = None
    pending: List[ToolCall] = field(default_factory=list)
    reread_seconds: float = 0.0


Exit = Tuple[str, str]


async def run_turn(
    conv: Conversation,
    text: str,
    *,
    model: str,
    think: Optional[bool],
    tools_enabled: bool,
    client: Any,
    toolbox: Toolbox,
    io: Any,
    typed: Optional[str] = None,
    web: bool = False,
) -> TurnResult:
    """`typed` is what the user actually typed, when `text` also carries other material.
    `web`: the turn came from /web, so searching needs no question."""
    started = time.monotonic()
    turn = _Turn()
    first_index = len(conv.messages)
    size_before = conv.size_state()
    conv.add({"role": "user", "content": text})
    conv.search_permission = True if web or web_requested(text if typed is None else typed) else None
    # Only addresses the user typed count as seen; text added around them does not.
    conv.seen_urls.update(urls_in(text if typed is None else typed))
    schemas = toolbox.schemas() if tools_enabled else []
    names = toolbox.names() if tools_enabled else []
    status, detail = "error", ""
    try:
        status, detail = await _loop(
            conv, turn, model=model, think=think, schemas=schemas, names=names,
            client=client, toolbox=toolbox, io=io,
        )
    except asyncio.CancelledError:
        status, detail = "interrupted", ""
        if turn.in_flight is not None and turn.in_flight.text.strip():
            conv.add(turn.in_flight.message())
            turn.pending = list(turn.in_flight.calls)
            turn.produced = True
        _close_pending(conv, turn, RESULT_INTERRUPTED)
        raise
    except Exception as exc:  # noqa: BLE001 - whatever broke, the history must stay well-formed
        status, detail = "error", f"{type(exc).__name__}: {exc}"
        _close_pending(conv, turn, "Not run: turn ended (error).")
    finally:
        result = TurnResult(
            status=status, detail=detail, produced=turn.produced, requests=turn.requests,
            calls=turn.calls, eval_tokens=turn.eval_tokens, eval_seconds=turn.eval_seconds,
            seconds=time.monotonic() - started, reread_seconds=turn.reread_seconds,
        )
        if not turn.produced:
            # Nothing came back: drop the prompt so the next turn does not resend it.
            del conv.messages[first_index:]
            conv.restore_size(size_before)
            result.returned_text = text if typed is None else typed
        conv.trace.write(
            "exit", status=status, detail=detail, requests=turn.requests, calls=turn.calls,
            produced=turn.produced,
        )
        conv.last_result = result
    return result


async def _loop(conv: Conversation, turn: _Turn, *, model: str, think: Optional[bool],
                schemas: List[Dict[str, Any]], names: List[str], client: Any,
                toolbox: Toolbox, io: Any) -> Exit:
    full_at = config.full_at(think)
    mask_at = config.mask_at(think)

    async def request() -> _Reply:
        return await _request(conv, turn, model=model, think=think, schemas=schemas,
                              client=client, io=io)

    while True:
        if conv.estimate() > mask_at and conv.mask_old_tool_results():
            turn.last_key = None
            io.note("CONTEXT TRIMMED — older tool output derezzed")
        if conv.estimate() > full_at:
            if turn.requests == 0:
                return "context_full", (
                    f"PROMPT TOO LARGE — about {conv.estimate()} tokens; the limit is {full_at}. "
                    "/compact summarises the older turns, or /clear starts a new session"
                )
            return "context_full", CONTEXT_FULL
        if turn.requests >= config.MAX_REQUESTS:
            return "step_limit", "request ceiling reached"

        reply = await request()
        text = reply.text.strip()

        if reply.error is not None:
            if text:
                # Text only: calls from a stream that died are never recorded.
                conv.add({"role": "assistant", "content": reply.text})
                turn.produced = True
            return "error", reply.error

        if "</think>" in reply.text:
            _append_reply(conv, turn, reply)
            _close_pending(conv, turn, "Not run: turn ended (error).")
            return "error", PROFILE_MISMATCH

        if reply.calls and reply.done_reason == "length":
            _append_reply(conv, turn, reply)
            _close_pending(conv, turn, RESULT_CUT)
            exit_ = _format_error(conv, turn, io, "reply cut off at the output limit", NOTE_CUT)
            if exit_:
                return exit_
            continue

        if reply.calls:
            _append_reply(conv, turn, reply)
            exit_ = await _run_calls(conv, turn, toolbox, io, full_at)
            if exit_:
                return exit_
            if turn.calls >= config.MAX_STEPS:
                if turn.requests >= config.MAX_REQUESTS:
                    return "step_limit", "request ceiling reached"
                return await _forced_final(conv, turn, request)
            continue

        if names and _looks_like_tool_call(text, names):
            _append_reply(conv, turn, reply)
            note = NOTE_TEXT_CALL.format(names=", ".join(names))
            exit_ = _format_error(conv, turn, io, "tool call written as text", note)
            if exit_:
                return exit_
            continue

        if not text and reply.reasoning_chars:
            # Ollama issue 18916: a reasoning module can stop after reasoning. Asking again
            # costs another full reasoning pass, so it is reported instead of retried.
            return "reasoning_only", f"the module reasoned ({reply.reasoning_chars} characters) but gave no answer"

        if not text:
            note = NOTE_EMPTY_TOOLS.format(names=", ".join(names)) if names else NOTE_EMPTY
            exit_ = _format_error(conv, turn, io, "empty reply", note)
            if exit_:
                return exit_
            continue

        _append_reply(conv, turn, reply)
        if reply.done_reason == "length":
            io.note("reply reached the output limit")
        return "done", ""


async def _request(conv: Conversation, turn: _Turn, *, model: str, think: Optional[bool],
                   schemas: List[Dict[str, Any]], client: Any, io: Any) -> _Reply:
    turn.requests += 1
    io.step_started(turn.requests)
    reply = _Reply()
    turn.in_flight = reply
    try:
        stream = client.chat(
            model, conv.request_messages(bool(schemas)), think=think,
            tools=schemas or None, num_predict=config.num_predict(think),
        )
        async for chunk in stream:
            message = chunk.get("message") or {}
            if message.get("thinking"):
                reply.reasoning_chars += len(message["thinking"])
                io.reasoning(message["thinking"])
            if message.get("content"):
                reply.text += message["content"]
                io.reply(message["content"])
            for raw in message.get("tool_calls") or []:
                reply.calls.append(ToolCall(raw))
            if chunk.get("done"):
                reply.usage = Usage(
                    prompt_tokens=int(chunk.get("prompt_eval_count", 0)),
                    cached_tokens=int(chunk.get("prompt_eval_cached_count", 0)),
                    eval_tokens=int(chunk.get("eval_count", 0)),
                    eval_seconds=int(chunk.get("eval_duration", 0)) / 1e9,
                    done_reason=str(chunk.get("done_reason", "")),
                    load_seconds=int(chunk.get("load_duration", 0)) / 1e9,
                    prompt_eval_seconds=int(chunk.get("prompt_eval_duration", 0)) / 1e9,
                )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - any transport failure ends the turn with its text
        reply.error = f"{type(exc).__name__}: {exc}"
    turn.in_flight = None

    if reply.usage is not None:
        # A later step that re-read the whole context: the prompt cache was lost (W8, R6).
        if (conv.requests > 0 and reply.usage.cached_tokens == 0
                and reply.usage.prompt_eval_seconds > REREAD_SECONDS):
            turn.reread_seconds += reply.usage.prompt_eval_seconds
        conv.requests += 1
        conv.record_usage(reply.usage)
        turn.eval_tokens += reply.usage.eval_tokens
        turn.eval_seconds += reply.usage.eval_seconds
        io.usage(reply.usage)
    usage = reply.usage or Usage()
    conv.trace.write(
        "step", model=model, think=think, num_ctx=config.NUM_CTX,
        num_predict=config.num_predict(think), tools=len(schemas),
        prompt_tokens=usage.prompt_tokens, cached_tokens=usage.cached_tokens,
        eval_tokens=usage.eval_tokens, eval_seconds=round(usage.eval_seconds, 3),
        load_seconds=round(usage.load_seconds, 3),
        prompt_eval_seconds=round(usage.prompt_eval_seconds, 3),
        done_reason=usage.done_reason, tool_calls=[c.name for c in reply.calls],
        reply_chars=len(reply.text), error=reply.error,
    )
    return reply


def _append_reply(conv: Conversation, turn: _Turn, reply: _Reply) -> None:
    conv.add(reply.message(), counted=True)
    turn.pending = list(reply.calls)
    turn.produced = True


def _give(conv: Conversation, turn: _Turn, call: ToolCall, text: str) -> None:
    conv.add({"role": "tool", "tool_name": call.name, "content": text})
    turn.pending.remove(call)


def _close_pending(conv: Conversation, turn: _Turn, text: str) -> None:
    for call in list(turn.pending):
        _give(conv, turn, call, text)


def _end(conv: Conversation, turn: _Turn, status: str, detail: str = "") -> Exit:
    text = RESULT_INTERRUPTED if status == "interrupted" else f"Not run: turn ended ({status})."
    _close_pending(conv, turn, text)
    return status, detail


def _format_error(conv: Conversation, turn: _Turn, io: Any, reason: str, note: str) -> Optional[Exit]:
    turn.format_errors += 1
    io.reply_rejected(reason)
    if turn.format_errors >= config.MAX_FORMAT_ERRORS:
        return "format_errors", reason
    conv.add(harness_note(note))
    return None


async def _run_calls(conv: Conversation, turn: _Turn, toolbox: Toolbox, io: Any,
                     full_at: int) -> Optional[Exit]:
    for call in list(turn.pending):
        if turn.calls >= config.MAX_STEPS:
            _give(conv, turn, call, RESULT_STEP_LIMIT)
            io.tool_finished(call, "not_run", RESULT_STEP_LIMIT)
            continue

        problem = toolbox.validate(call.name, call.args)
        if problem is not None:
            _give(conv, turn, call, problem)
            turn.calls += 1
            turn.format_errors += 1
            io.tool_finished(call, "invalid", problem)
            if turn.format_errors >= config.MAX_FORMAT_ERRORS:
                return _end(conv, turn, "format_errors", "tool calls kept failing validation")
            continue
        turn.format_errors = 0

        if call.key == turn.last_key:
            _give(conv, turn, call, RESULT_REPEAT)
            turn.calls += 1
            turn.repeats += 1
            io.tool_finished(call, "not_run", RESULT_REPEAT)
            if turn.repeats >= 2:
                return _end(conv, turn, "doom_loop", "the same tool call was repeated")
            continue
        turn.last_key = call.key
        turn.repeats = 0

        io.tool_started(call)
        outcome, text = await toolbox.execute(call, conv, io)
        if outcome == "halt":
            return _end(conv, turn, "interrupted")
        _give(conv, turn, call, text)
        turn.calls += 1
        io.tool_finished(call, outcome, text)
        conv.trace.write("tool", name=call.name, outcome=outcome, result_chars=len(text))

        if conv.estimate() > full_at:
            for rest in list(turn.pending):
                io.tool_finished(rest, "not_run", RESULT_CONTEXT)
            _close_pending(conv, turn, RESULT_CONTEXT)
            return None
    return None


async def _forced_final(conv: Conversation, turn: _Turn, request: Any) -> Exit:
    conv.add(harness_note(NOTE_STEP_LIMIT))
    reply = await request()
    if reply.error is not None:
        if reply.text.strip():
            conv.add({"role": "assistant", "content": reply.text})
        return "error", reply.error
    if reply.text.strip() or reply.calls:
        _append_reply(conv, turn, reply)
        _close_pending(conv, turn, RESULT_STEP_LIMIT)
    return "step_limit", "the step limit for one request was reached"


def _looks_like_tool_call(text: str, names: List[str]) -> bool:
    if text.startswith(("<tool_call>", "<|tool_call", '{"name":')):
        return True
    return any(text.startswith(name + "(") for name in names)


# --- /compact ---------------------------------------------------------------------


class CompactError(Exception):
    """Why nothing was compacted. The conversation is unchanged whenever this is raised."""


@dataclass
class Compacted:
    summary: str
    before: int
    after: int
    seconds: float


def _is_user_turn(message: Dict[str, Any]) -> bool:
    return message.get("role") == "user" and not str(message.get("content", "")).startswith(NOTE_MARK)


def compact_cut(messages: List[Dict[str, Any]]) -> int:
    """Index of the first message kept word for word: always a user turn, so tool calls stay with
    their results. At least the last two user turns are kept, more while they fit in about
    COMPACT_KEEP_TOKENS; at least the first turn is summarised. 0 means nothing older to compact."""
    turns = [i for i, m in enumerate(messages) if _is_user_turn(m)]
    if len(turns) < 3:
        return 0
    cut = turns[-2]
    for start in reversed(turns[1:-2]):
        if len(json.dumps(messages[start:], ensure_ascii=False)) // 4 > COMPACT_KEEP_TOKENS:
            break
        cut = start
    return cut


async def compact(conv: Conversation, *, model: str, tools: bool, reasoning_mode: bool,
                  client: Any) -> Compacted:
    """Summarise everything before the kept turns, with the older part as the request's prefix.

    `reasoning_mode`: the module has one, so it is switched off here; otherwise it is not mentioned.
    """
    cut = compact_cut(conv.messages)
    if cut == 0:
        raise CompactError("nothing older to compact: the last two turns are always kept word for word")
    started = time.monotonic()
    before = conv.estimate()
    older, kept = conv.messages[:cut], conv.messages[cut:]
    request = [{"role": "system", "content": conv.system[tools]}] + older + [harness_note(COMPACT_REQUEST)]
    summary = ""
    try:
        async for chunk in client.chat(model, request, think=False if reasoning_mode else None, tools=None,
                                       num_predict=COMPACT_NUM_PREDICT):
            summary += (chunk.get("message") or {}).get("content") or ""
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - any failure leaves the history as it was
        raise CompactError(f"{type(exc).__name__}: {exc}") from None
    summary = summary.strip()
    if not summary:
        raise CompactError("the module returned an empty summary")
    # Session instructions (/system) are the User's words, not something to summarise away.
    instructions = [m for m in older if m.get("role") == "system"]
    note = harness_note(COMPACT_NOTE.format(summary=neutralise(summary)))
    conv.replace_messages(instructions + [note] + kept)
    seconds = time.monotonic() - started
    conv.trace.write("compact", before=before, after=conv.estimate(), seconds=round(seconds, 2),
                     kept=len(kept), summarised=len(older))
    return Compacted(summary, before, conv.estimate(), seconds)
