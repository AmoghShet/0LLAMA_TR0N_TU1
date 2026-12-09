from __future__ import annotations

import asyncio
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import psutil
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.widgets import Collapsible, Footer, Input, ListView, Static

from . import agent, config, sessions, store, theme, voice, web
from .approval import ApprovalScreen
from .ollama import OllamaClient, OllamaError
from .permissions import Approval, ApprovalRequest, Policy
from .prompt import build_system_prompt, harness_note, memory_record, neutralise
from .tools import build_toolbox, search_text
from .widgets import ModelItem, PromptInput, ReplyEntry

BUSY = "ARES is mid-cycle. Press esc to interrupt."
DISCLAIMER = (
    "Unofficial fan project inspired by the TRON films; not affiliated with or endorsed by Disney."
)
READ_ONLY_COMMANDS = {
    "help", "h", "?", "mem", "memory", "memories", "tools", "trace", "copy",
    "bye", "exit", "quit", "terminate",
}

HELP = f"""Commands
  /switch model <name>      switch module by name or prefix
  /rescan                   reload the module list
  /think on|off             reasoning for the current module
  /think <question>         reasoning for this one message (slow: often a minute or more)
  /tools                    tools, workspace and module profile
  /sector <folder>          bind the workspace (new session); /sector shows it
  /trace                    hide or show the TRACE pane (reasoning and tool steps)
  /web <query>              search the web and answer from the results
                            (a search ARES starts itself asks first, once per request, unless
                            your message says web, online, internet or google)
  /clear, /cls              start a new session (memories are kept; the old one is saved)
  /sessions [words]         list saved sessions, optionally filtered by words
  /resume <n>               reopen session n from the last /sessions list
  /sessions delete <n|all>  delete saved sessions (/yes to confirm)
  /export                   write this session as Markdown into the sector
  /compact                  summarise older turns to free context (the summary is shown)
  /remember <fact>          save a memory
  /mem, /memory, /memories  list memories
  /forget <n>, /delete mem <n>   delete a memory (/yes or /no to confirm)
  /reset mem                delete all memories
  /system <text>            add an instruction for this session
  /copy                     copy the last ARES reply
  /voice on|off             spoken replies
  /voice fx [name]          list or switch the voice effect (saved)
  /bye, /exit, /quit        close ARES
Keys
  ctrl+p prompt · ctrl+t modules · ctrl+r voice input · ctrl+l clear · esc interrupt · ctrl+c quit
{DISCLAIMER}"""


def copy_to_clipboard(text: str) -> None:
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)


class TranscriptIO:
    """What the turn loop is allowed to do to the screen."""

    def __init__(self, app: "AresApp") -> None:
        self.app = app
        self._reply: Optional[ReplyEntry] = None
        self.trace = Text()
        self._open_step: Optional[agent.ToolCall] = None
        self.last_reply = ""

    def reset_trace(self) -> None:
        self.reasoning_chars = 0
        self.reasoning_seconds = 0.0
        self._reasoning_started: Optional[float] = None
        self.trace = Text()
        self._open_step = None
        self.app.show_trace()

    def step_started(self, index: int) -> None:
        if index > 1 and self.trace.plain:
            self.trace.append(f"\n── step {index} ──\n", style=theme.MUTED)

    def reasoning(self, text: str) -> None:
        now = time.monotonic()
        # Time between reasoning chunks of one stream; gaps (tools, other steps) are not counted.
        if self._reasoning_started is not None and now - self._reasoning_started < 2.0:
            self.reasoning_seconds += now - self._reasoning_started
        self._reasoning_started = now
        self.reasoning_chars += len(text)
        self.trace.append_text(theme.trace_reasoning(text))
        self.app.show_trace()

    def _trace_step(self, call: agent.ToolCall) -> None:
        label, target = self.app.toolbox.label_and_target(call)
        self.trace.append_text(theme.trace_step(label, target))
        self._open_step = call

    def _trace_outcome(self, call: agent.ToolCall, outcome: str) -> None:
        if self._open_step is not call:
            self._trace_step(call)
        self.trace.append_text(theme.trace_outcome("ok" if outcome == "ran" else outcome))
        self._open_step = None
        self.app.show_trace()

    def reply(self, text: str) -> None:
        if self._reply is None:
            self._reply = ReplyEntry()
            self.app.entries.mount(self._reply)
        self._reply.write(text)
        if self.app.voice_on:
            self.app.transmitter.feed(text)

    def close_reply(self) -> None:
        if self._reply is None:
            return
        if self._reply.text.strip():
            self._reply.close()
            self.last_reply = self._reply.text.strip()
            self.app.log_screen("reply", Text(self._reply.text))
        else:
            self._reply.remove()
        self._reply = None
        if self.app.voice_on:
            self.app.transmitter.end_of_reply()

    def reply_rejected(self, reason: str) -> None:
        self.close_reply()
        if self.app.voice_on:
            self.app.transmitter.cut()  # a rejected reply is never spoken
        self.app.post(theme.muted_entry(f"not accepted — {reason}"), step=True)

    def tool_started(self, call: agent.ToolCall) -> None:
        self.close_reply()
        self.app.post(self.app.toolbox.display(call), step=True,
                      tags="uplink" if call.name in ("web_search", "web_fetch") else "")
        self._trace_step(call)
        self.app.show_trace()

    def tool_finished(self, call: agent.ToolCall, outcome: str, text: str) -> None:
        self.close_reply()
        self.app.post_tool_outcome(call, outcome, text)
        self._trace_outcome(call, outcome)

    def note(self, text: str) -> None:
        self.app.system(text)

    def usage(self, usage: agent.Usage) -> None:
        self.app.refresh_activity()

    async def approve(self, request: ApprovalRequest) -> Approval:
        return await self.app.ask_approval(request)


class AresApp(App):
    TITLE = "ARES"
    CSS = theme.CSS
    # The app has its own slash commands; the palette would also claim ctrl+p.
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("ctrl+p", "focus_prompt", "Prompt"),
        # Not ctrl+m: most terminals send the same byte for it as for Enter.
        Binding("ctrl+t", "focus_modules", "Modules"),
        Binding("ctrl+r", "receive", "Voice"),
        Binding("ctrl+l", "clear_chat", "Clear"),
        Binding("escape", "interrupt", "Interrupt"),
        # priority: the focused Input would otherwise take ctrl+c as "copy".
        Binding("ctrl+c", "quit", "Quit", priority=True),
    ]

    def __init__(self, *, paths: store.Paths, base_url: str, workspace: Path,
                 model: Optional[str] = None) -> None:
        super().__init__()
        self.paths = paths
        store.secure(paths)
        self.client = OllamaClient(base_url)
        self.state = store.load_state(paths)
        self.active_model: Optional[str] = model or self.state.active_model
        self.model_names: List[str] = []
        self.profiles: Dict[str, config.Profile] = {}
        self.think_overrides: Dict[str, bool] = {}
        self._bind(workspace)
        self.busy = False
        self.closing = False
        self.io = TranscriptIO(self)
        self.voice_on = False
        self.conv = self._new_conversation()
        self._pending: Optional[Tuple[str, Any]] = None  # what /yes would delete
        self._listing: List[sessions.Saved] = []  # the last /sessions list; /resume n counts in it
        self._redrawing = False
        self._glyph = 0
        self._stats = ""
        self.listening = False
        self._receiver: Optional[voice.Receiver] = None
        self._meter = ""
        self.transmitter: Optional[voice.Transmitter] = None
        self.installed: List[str] = []
        self.capabilities: Dict[str, List[str]] = {}
        self._trace_choice = True
        self.reason_once = False

    # --- layout ----------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Horizontal(id="root"):
            with Vertical(id="sidebar"):
                yield Static("ARES // GRID", id="logo")
                yield Static("THINKING MODULES", classes="section-title")
                yield ListView(id="model-list")
                yield Static("ctrl+p prompt  ctrl+t modules  ctrl+r voice  ctrl+l clear  esc interrupt",
                             id="help-text")
            with Vertical(id="main"):
                yield Static(id="identity")
                yield Static(id="activity")
                with Horizontal(id="chat-row"):
                    with VerticalScroll(id="chat-log"):
                        yield Vertical(id="chat-entries")
                    with VerticalScroll(id="trace-log"):
                        yield Static(id="trace-text")
                yield PromptInput(
                    placeholder="Address ARES. /help lists commands.", id="prompt-input",
                )
        yield Footer()

    def on_mount(self) -> None:
        self.register_theme(theme.ARES_THEME)
        self.theme = theme.ARES_THEME.name
        self.entries = self.query_one("#chat-entries", Vertical)
        self.chat_log = self.query_one("#chat-log", VerticalScroll)
        self.trace_log = self.query_one("#trace-log", VerticalScroll)
        self.trace_text = self.query_one("#trace-text", Static)
        self.prompt = self.query_one("#prompt-input", PromptInput)
        self.identity = self.query_one("#identity", Static)
        self.activity = self.query_one("#activity", Static)
        self.model_list = self.query_one("#model-list", ListView)
        self.sidebar = self.query_one("#sidebar", Vertical)
        self.sidebar.border_title = "MODULES"
        self.chat_log.border_title = "SESSION"
        self.trace_log.border_title = "TRACE"
        self.chat_log.anchor()
        self.trace_log.anchor()
        self.prompt.focus()
        self.io.reset_trace()
        store.prune_spill(self.paths)
        self._sample_stats()
        self.refresh_header()
        self.set_interval(1.0, self._sample_stats)
        self._glyph_timer = self.set_interval(0.12, self._tick_glyph, pause=True)
        self.post_word_art()
        self.rescan()

    def on_resize(self) -> None:
        if getattr(self, "identity", None) is not None:
            self.refresh_header()

    async def on_unmount(self) -> None:
        await self.client.aclose()

    def exit(self, *args: Any, **kwargs: Any) -> None:
        self.closing = True
        super().exit(*args, **kwargs)

    # --- conversation ----------------------------------------------------

    def _bind(self, workspace: Path) -> None:
        """The workspace decides the policy and the tools; both are rebuilt with it."""
        self.workspace = workspace
        self.policy = Policy(workspace, self.paths, Path(__file__).resolve().parent, Path.home())
        self.toolbox = build_toolbox(self.policy, self.paths)

    def _new_conversation(self) -> agent.Conversation:
        def system(tools: bool) -> str:
            return build_system_prompt(
                memories=self.state.memories, workspace=str(self.workspace),
                today=time.strftime("%Y-%m-%d"), tools=tools,
                write_tools=self.policy.write_tools,
            )
        conv = agent.Conversation(system(False), system(True), store.Trace(self.paths))
        if self.voice_on:
            conv.add(harness_note(voice.VOICE_ON_NOTE))
        # A new conversation is a new saved session; nothing is written before the first message.
        self.session = sessions.SessionLog.new(self.paths.data_dir, self.active_model or "", str(self.workspace))
        self._session_started = False
        return conv

    def log_screen(self, role: str, text: Text, title: str = "") -> None:
        """Save what was shown, from the session's first User message on, with the messages so far."""
        if self._redrawing:
            return
        if role == "user":
            self._session_started = True
        if self._session_started:
            self.session.sync(self.conv.messages, self.conv.generation)
            self.session.screen(role, text, title)

    def profile(self) -> Optional[config.Profile]:
        return self.profiles.get(self.active_model or "")

    def think(self) -> Optional[bool]:
        profile = self.profile()
        if profile is None:
            return None
        return self.think_overrides.get(self.active_model or "", profile.think)

    def tools_enabled(self) -> bool:
        profile = self.profile()
        return bool(profile and profile.tools and self.toolbox.names())

    # --- transcript ------------------------------------------------------

    def post(self, content: Text, *, step: bool = False, user: bool = False, tags: str = "") -> Static:
        """`step` is turn machinery (tools, output, stats): indented under a dim gutter.
        `tags`: extra classes - "uplink" (came from outside the machine) or "stats"."""
        base = "step" if step else "user-entry" if user else ""
        entry = Static(content, classes=f"{base} {tags}".strip())
        self.entries.mount(entry)
        self.log_screen("user" if user else "step" if step else "system", content)
        return entry

    def post_word_art(self) -> None:
        """V1's boot art; its side labels go when the transcript is too narrow for them."""
        room = self.chat_log.size.width or self.size.width - 8
        if room < theme.WORD_ART_WIDTH + 2:
            return
        self.post(theme.word_art(labels=room >= theme.WORD_ART_LABELLED_WIDTH + 2))

    def system(self, text: str) -> None:
        self.post(theme.system_entry(text))

    def fault(self, error: str, fix: str = "") -> None:
        self.post(theme.fault_entry(error, fix))

    def post_tool_outcome(self, call: agent.ToolCall, outcome: str, text: str) -> None:
        if outcome == "ran" and call.name in ("write_file", "edit_file"):
            self.post(theme.outcome_entry("PRINTED", text), step=True)
        elif call.name == "run_shell" and outcome in ("ran", "failed"):
            status, _, output = text.partition("\n")
            label = status.upper()
            self.post(theme.outcome_entry(label) if outcome == "ran" else theme.failed_entry(label),
                      step=True)
            self._post_output(output)
        elif outcome == "ran" and call.name == "web_search":
            lines = text.splitlines()
            self._post_search(lines[0], [line for line in lines if line.startswith("http")])
        elif outcome == "ran":
            self._post_output(text, uplink=call.name == "web_fetch")
        elif outcome == "failed":
            self.post(theme.failed_entry("FAILED", text), step=True)
        else:
            self.post(theme.failed_entry("NOT RUN", text), step=True)

    def _post_output(self, output: str, *, uplink: bool = False) -> None:
        """Short output inline; longer output folded away under its size."""
        if not output:
            return
        tags = "uplink" if uplink else ""
        lines = output.count("\n") + 1
        if lines <= 3:
            self.post(theme.muted_entry(output), step=True, tags=tags)
            return
        self._post_fold(f"output · {lines} lines", output, tags)

    def _post_fold(self, title: str, body: str, tags: str = "") -> None:
        self.entries.mount(Collapsible(
            Static(theme.muted_entry(body)), title=Content(title), collapsed=True,
            classes=f"step {tags}".strip()))
        self.log_screen("fold", theme.muted_entry(body), title)

    async def ask_approval(self, request: ApprovalRequest) -> Approval:
        screen = ApprovalScreen(request)
        try:
            return await self.push_screen_wait(screen)
        except asyncio.CancelledError:
            # Textual shields the wait, so a cancelled turn would leave the screen up.
            if screen.is_attached:
                screen.dismiss(None)
            raise

    # --- header ----------------------------------------------------------

    def fit_panes(self) -> None:
        """Give the transcript the room: side panes go when the window is narrow."""
        width = self.size.width
        self.trace_log.display = self._trace_choice and width >= 100
        # With TRACE showing, the sidebar would leave the transcript about 35 columns.
        self.sidebar.display = width >= (120 if self.trace_log.display else 90)

    def trace_note(self) -> str:
        """What the TRACE pane holds, or why nothing in it is reasoning."""
        profile = self.profile()
        if profile is None:
            return "no module active"
        think = True if self.reason_once else self.think()
        if think:
            return "model reasoning — unverified"
        if think is None:
            return "this module has no reasoning mode; tool steps appear here"
        return ("reasoning offline — /think on engages it, but replies get much slower "
                "(often a minute or more); tool steps appear here")

    def show_trace(self) -> None:
        self.trace_text.update(theme.trace_text(self.trace_note(), self.io.trace))

    def refresh_header(self) -> None:
        self.fit_panes()
        self.show_trace()
        module = self.active_model or "— none —"
        profile = self.profile()
        tools = think = ""
        if profile is not None:
            if not self.tools_enabled():
                tools = "chat only"
            elif not self.policy.write_tools:
                tools = "read tools only"
            else:
                tools = "tools online"
            value = self.think()
            if value is not None:
                think = f"think {'on' if value else 'off'}" + (" (locked)" if profile.locked else "")
        sector = self._short_path(self.workspace)
        if len(sector) > 36:
            sector = "…/" + self.workspace.name
        width = self.identity.size.width or 80
        self.identity.update(theme.identity_line(
            module, [theme.sector_part(sector, not self.policy.write_tools), tools, think], width))
        self.refresh_activity()

    def refresh_activity(self) -> None:
        if self.voice_on and self.transmitter.speaking and not self.busy:
            line = Text.assemble(("◂ TRANSMITTING ", theme.HOT), ("(esc to cut)", theme.MUTED))
        elif self.busy:
            glyph = theme.ACTIVITY_GLYPHS[self._glyph % len(theme.ACTIVITY_GLYPHS)]
            line = Text.assemble((f"{glyph} processing… ", theme.HOT), ("(esc to interrupt)", theme.MUTED))
        else:
            line = Text("· idle", style=theme.MUTED)
        used = self.conv.estimate()
        hot = used > config.mask_at(self.think())
        line.append("    ")
        line.append_text(theme.context_meter(used, config.NUM_CTX, hot))
        line.append("    " + self._stats, style=theme.MUTED)
        self.activity.update(line, layout=False)

    def _sample_stats(self) -> None:
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory().percent
        self._stats = f"cpu {cpu:.0f}%   mem {mem:.0f}%"
        if not self.busy:
            self.refresh_activity()

    def _tick_glyph(self) -> None:
        self._glyph += 1
        self.refresh_activity()

    def _read_only_notice(self) -> str:
        return (f"SECTOR {self._short_path(self.workspace)} IS READ-ONLY — ARES cannot create, change "
                "or run anything here. Bind a project folder: /sector <folder>")

    @staticmethod
    def _short_path(path: Path) -> str:
        home = str(Path.home())
        text = str(path)
        return "~" + text[len(home):] if text.startswith(home) else text

    # --- modules ---------------------------------------------------------

    @work(exclusive=True, group="modules")
    async def rescan(self) -> None:
        await self.model_list.clear()
        try:
            models = await self.client.list_models()
        except (httpx.HTTPError, OllamaError) as exc:
            self.fault(f"Ollama not reachable at {self.client.base_url}: {exc}",
                       "Start it with: ollama serve   then /rescan")
            return
        self.post(theme.boot_entry("SCAN", f"ollama at {self.client.base_url} … ok"))
        for name in models:
            if name in self.capabilities:
                continue
            try:
                self.capabilities[name] = await self.client.capabilities(name)
            except (httpx.HTTPError, OllamaError) as exc:
                # One module Ollama cannot describe must not hide the others.
                self.fault(f"Ollama could not describe {name}: {exc}", "It is left out. /rescan retries.")
        self.installed = models
        # Speech and embedding models are installed too, but they cannot hold a conversation.
        models = [name for name in models if "completion" in self.capabilities.get(name, [])]
        if not models:
            self.fault("No modules installed.", "Pull one with: ollama pull " + config.RECOMMENDED_MODEL)
            return
        self.model_names = models
        for name in models:
            await self.model_list.append(ModelItem(name))
        if self.active_model not in models:
            self.active_model = models[0]
        self.model_list.index = models.index(self.active_model)
        self.post(theme.boot_entry("TRACK", f"modules found … {len(models)}"))
        uplink = web.providers_line()
        self.post(theme.boot_entry(
            "CONNECT", f"permanence records … {len(self.state.memories)} · {uplink}"))
        try:
            await self._activate(self.active_model, previous=None)
        except (httpx.HTTPError, OllamaError) as exc:
            self.fault(f"Could not prepare {self.active_model}: {exc}", "/rescan retries.")
            return
        tools = ", ".join(self.toolbox.working_names()) if self.tools_enabled() else "none (chat only)"
        self.post(theme.boot_entry(
            "POPULATE", f"module {self.active_model} · sector "
            f"{self._short_path(self.workspace)} · tools: {tools}"))
        if not self.policy.write_tools:
            self.post(theme.warning_entry(self._read_only_notice()))
        self._announce_last_session()
        profile = self.profile()
        if profile and not profile.tools:
            options = [f"/switch model {name} ({why})" for name, why in (
                (config.TASK_MODEL, "most reliable at short tasks"),
                (config.RECOMMENDED_MODEL, "best in character and at multi-step work")) if name in models]
            if options:
                self.system("This module cannot use tools. Try " + " or ".join(options) + ".")

    async def _activate(self, model: str, *, previous: Optional[str]) -> None:
        """Make `model` the active module: profile, memory hygiene, saved choice."""
        if previous and previous != model:
            await self.client.unload(previous)
        if model not in self.profiles:
            self.profiles[model] = config.PROFILES.get(model) or config.profile_from_capabilities(
                self.capabilities[model])
        # A model another client loaded keeps that client's context size.
        loaded = await self.client.loaded()
        if model in loaded and loaded[model] != config.NUM_CTX:
            await self.client.unload(model)
        self.active_model = model
        self.state.active_model = model
        store.save_state(self.paths, self.state)
        self.refresh_header()

    @work(exclusive=True, group="modules")
    async def switch_module(self, model: str) -> None:
        previous = self.active_model
        try:
            await self._activate(model, previous=previous)
        except (httpx.HTTPError, OllamaError) as exc:
            self.fault(f"Module switch failed: {exc}")
            return
        self.model_list.index = self.model_names.index(model)
        self.system(f"MODULE ONLINE — {model}")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, ModelItem) or event.item.model_name == self.active_model:
            return
        if self.busy:
            self.system(BUSY)
            self.model_list.index = self.model_names.index(self.active_model)
            return
        self.switch_module(event.item.model_name)

    # --- turns -----------------------------------------------------------

    def can_start(self) -> bool:
        if self.busy:
            self.system(BUSY)
            return False
        if self.profile() is None:
            self.fault("No module is active.", "Choose one on the left, or /rescan.")
            return False
        return True

    def start_turn(self, text: str, *, reason_once: bool = False) -> bool:
        """`reason_once`: /think <question> - reasoning on for this turn only."""
        if not self.can_start():
            return False
        self.busy = True
        self.run_turn(text, reason_once)
        return True

    @work(group="turn")
    async def run_turn(self, text: str, reason_once: bool) -> None:
        self.post(theme.user_entry(text), user=True)
        self.reason_once = reason_once
        try:
            await self._turn(text, shown=text)
        finally:
            self.reason_once = False

    @work(group="turn")
    async def run_web_turn(self, query: str) -> None:
        """Search, then answer from the results. A worker, so the app stays live meanwhile."""
        self.post(theme.user_entry(query), user=True)
        self._glyph_timer.resume()
        self.refresh_activity()
        # The query leaves this machine, so it is shown before it is sent.
        self.post(theme.tool_entry("UPLINK", f'"{query}"'), step=True, tags="uplink")
        try:
            found = await web.search(query)
        except web.WebError as error:
            self.conv.trace.write("search", provider="none", detail=str(error))
            self.busy = False
            self._glyph_timer.pause()
            self.fault(f"UPLINK failed: {error}")
            self.refresh_activity()
            return
        except BaseException:
            self.busy = False
            raise
        self.conv.trace.write("search", provider=found.provider, detail=found.backup_reason,
                              results=len(found.results))
        self._post_search(found.header(), [result.url for result in found.results])
        self.conv.seen_urls.update(result.url for result in found.results)
        await self._turn(f"{query}\n\n{neutralise(search_text(found))}", shown=query, web=True)

    @work(group="turn")
    async def run_compact(self) -> None:
        self._glyph_timer.resume()
        self.refresh_activity()
        self.post(theme.tool_entry("COMPACT", "summarising older turns"), step=True)
        try:
            done = await agent.compact(
                self.conv, model=self.active_model, tools=self.tools_enabled(),
                reasoning_mode=self.think() is not None, client=self.client)
        except agent.CompactError as error:
            self.fault(f"COMPACT failed: {error}", "The conversation is unchanged.")
        else:
            if self.voice_on:
                self.conv.add(harness_note(voice.VOICE_ON_NOTE))
            self.post(theme.compact_entry(done.before, done.after, done.seconds, done.summary))
        finally:
            self.busy = False
            self._glyph_timer.pause()
            if not self.closing:
                self.refresh_header()

    async def _turn(self, text: str, shown: str, web: bool = False) -> None:
        """`shown` is what the user typed; `text` may carry search results after it."""
        self.io.reset_trace()
        self.trace_log.anchor()
        self._glyph_timer.resume()
        self.refresh_activity()
        try:
            await agent.run_turn(
                self.conv, text, model=self.active_model, think=True if self.reason_once else self.think(),
                tools_enabled=self.tools_enabled(), client=self.client,
                toolbox=self.toolbox, io=self.io, typed=shown, web=web,
            )
        finally:
            self.busy = False
            # Also runs when the app is closing, when the widgets are already gone.
            if not self.closing:
                self._finish_turn(self.conv.last_result)

    def _finish_turn(self, result: Optional[agent.TurnResult]) -> None:
        self._glyph_timer.pause()
        self.io.close_reply()
        if self._session_started:
            self.session.sync(self.conv.messages, self.conv.generation)
        if self.voice_on and (result is None or result.status != "done"):
            self.transmitter.cut()
        if result is not None:
            self._report_exit(result)
            if result.returned_text and not self.prompt.value:
                self.prompt.value = result.returned_text
            if result.eval_tokens:
                rate = result.eval_tokens / result.eval_seconds if result.eval_seconds else 0.0
                stats = (f"{result.calls} steps · {result.eval_tokens} tok · {rate:.1f} tok/s · "
                         f"{result.seconds:.1f} s")
                if self.io.reasoning_chars:
                    # Ollama counts reasoning inside eval tokens; characters / 4 estimates its share.
                    stats += (f" · reasoning ~{self.io.reasoning_chars // 4} tok, "
                              f"{self.io.reasoning_seconds:.1f} s")
                self.post(theme.muted_entry(stats), step=True, tags="stats")
            if result.reread_seconds:
                self.post(theme.muted_entry(self._reread_note(result.reread_seconds)), step=True, tags="stats")
        self.refresh_header()

    def _reread_note(self, seconds: float) -> str:
        lighter = (f" A lighter module ({config.TASK_MODEL}) is less likely to lose it."
                   if self.active_model != config.TASK_MODEL and config.TASK_MODEL in self.model_names else "")
        return (f"context re-read: {seconds:.0f} s — the prompt cache was lost, usually because memory "
                f"was short (voice and other apps take memory).{lighter}")

    def _report_exit(self, result: agent.TurnResult) -> None:
        status, detail = result.status, result.detail
        if status == "done":
            return
        if status == "interrupted":
            self.system("HALTED BY USER")
        elif status == "error":
            self.fault(detail, "Check that Ollama is running and the module is installed (/rescan).")
        elif status == "context_full":
            self.system(detail)
        elif status == "reasoning_only":
            self.fault(f"ARES reasoned but gave no answer: {detail}.",
                       "A known Ollama issue with reasoning modules. Ask again, or without /think.")
        elif status == "format_errors":
            self.system(f"ARES could not produce a usable reply ({detail}). "
                        "Try again, change /think, or switch module.")
        elif status == "doom_loop":
            self.system("ARES repeated the same action and was stopped. Rephrase the request.")
        elif status == "step_limit":
            self.system("Step limit reached. Ask ARES to continue if more is needed.")

    # --- input -----------------------------------------------------------

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text:
            return
        # Jump back to the newest entry if the user had scrolled up.
        self.chat_log.anchor()
        self.prompt.border_subtitle = None
        if text.startswith("/"):
            self.prompt.remember(text)
            event.input.value = ""
            await self.handle_command(text)
        elif self.start_turn(self.prompt.expand(text)):
            self.prompt.remember(text)
            event.input.value = ""

    # --- actions ---------------------------------------------------------

    def action_focus_prompt(self) -> None:
        self.prompt.focus()

    def action_focus_modules(self) -> None:
        self.model_list.focus()

    def action_interrupt(self) -> None:
        """One key, in order: stop listening, else interrupt the turn, else stop speech."""
        if self.listening:
            self.workers.cancel_group(self, "receive")
        elif self.busy:
            self.workers.cancel_group(self, "turn")
        elif self.voice_on and self.transmitter.speaking:
            self.transmitter.cut()
            self.system("TRANSMISSION HALTED")

    def action_receive(self) -> None:
        if self.listening:
            self._receiver.stop()
            return
        if not voice.HELPER.exists():
            self.system(f"RECEIVING OFFLINE — build it: {voice.BUILD_HINT}")
            return
        self.listening = True
        self.receive()

    @work(exclusive=True, group="receive")
    async def receive(self) -> None:
        before = self.prompt.value
        heard = voice.Heard()
        self._receiver = voice.Receiver(config.SPEECH_LOCALE)
        self._meter = ""
        self.prompt.receiving(self._meter)
        finished = False
        try:
            async for event in self._receiver.events():
                kind = event["type"]
                if kind == "level":
                    self._meter = (self._meter + voice.level_bar(event["db"]))[-12:]
                    self.prompt.receiving(self._meter)
                elif kind in ("volatile", "final"):
                    heard.apply(event)
                    self.prompt.value = before + heard.text
                    self.prompt.cursor_position = len(self.prompt.value)
                elif kind == "error":
                    self.fault(f"RECEIVING failed: {event['text']}",
                               voice.MIC_FIX if event.get("code") == "mic" else "")
                    return
                elif kind == "done":
                    finished = True
        finally:
            self.listening = False
            self._receiver = None
            if not self.closing:
                if not finished:
                    self.prompt.value = before  # cancelled or failed: leave the box as it was
                self.prompt.received("" if not finished else
                                     "HEARD — Enter to send" if heard.text.strip() else "NOTHING HEARD")
        if not finished and not self.closing:
            self.fault("RECEIVING stopped unexpectedly.", "Press ctrl+r to try again.")

    def action_clear_chat(self) -> None:
        if self.busy:
            self.system(BUSY)
            return
        self.busy = True
        self.clear_session()

    @work(exclusive=True, group="clear")
    async def clear_session(self) -> None:
        try:
            plain = self._visible_plain()
            await self.entries.remove_children()
            if plain:
                ghost = Static()
                await self.entries.mount(ghost)
                for glyph in theme.DEREZ_FRAMES:
                    ghost.update(theme.derez_frame(plain, glyph))
                    await asyncio.sleep(0.06)
                await ghost.remove()
            self.io.reset_trace()
            self.conv = self._new_conversation()
        finally:
            self.busy = False
        if not self.closing:
            self.post_word_art()
            self.system("SESSION DEREZZED — permanence kept")
            self.refresh_header()

    def _visible_plain(self) -> str:
        lines: List[str] = []
        for entry in self.entries.children:
            if isinstance(entry, ReplyEntry):
                lines.extend(("◢ ARES  " + entry.text.strip()).splitlines())
            elif isinstance(entry, Static):
                lines.extend(getattr(entry.content, "plain", "").splitlines())
        return "\n".join(lines[-max(self.chat_log.size.height, 1):])

    async def action_quit(self) -> None:
        self.closing = True
        self.workers.cancel_group(self, "turn")
        if self.voice_on:
            self.transmitter.sink.close()
        if self.active_model:
            try:
                await self.client.unload(self.active_model)
            except (httpx.HTTPError, OllamaError):
                pass  # Ollama is already gone; nothing left to free
        self.exit()

    # --- commands --------------------------------------------------------

    async def handle_command(self, raw: str) -> None:
        parts = raw[1:].split(maxsplit=1)
        if not parts:
            return
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if self.busy and cmd not in READ_ONLY_COMMANDS:
            self.system(BUSY)
            return

        if cmd in ("help", "h", "?"):
            self.system(HELP)
        elif cmd in ("bye", "exit", "quit", "terminate"):
            self.system("ARES OFFLINE")
            await self.action_quit()
        elif cmd in ("clear", "cls"):
            self.action_clear_chat()
        elif cmd == "compact":
            if agent.compact_cut(self.conv.messages) == 0:
                self.system("Nothing older to compact: the last two turns are always kept word for word.")
            elif self.can_start():
                self.busy = True
                self.run_compact()
        elif cmd == "rescan":
            self.rescan()
        elif cmd == "switch":
            self._command_switch(arg)
        elif cmd == "think":
            self._command_think(arg)
        elif cmd == "trace":
            self._trace_choice = not self.trace_log.display
            self.fit_panes()
            if self._trace_choice and not self.trace_log.display:
                self.system("TRACE needs a window at least 100 columns wide.")
            else:
                self.system("TRACE VISIBLE" if self.trace_log.display else "TRACE HIDDEN")
        elif cmd == "tools":
            self._command_tools()
        elif cmd == "sector":
            self._command_sector(arg)
        elif cmd == "copy":
            self._command_copy()
        elif cmd == "voice":
            self._command_voice(arg)
        elif cmd == "web":
            await self._command_web(arg)
        elif cmd in ("remember", "rem"):
            self._command_remember(arg)
        elif cmd in ("mem", "memory", "memories"):
            self._command_memories()
        elif cmd in ("forget", "delete"):
            self._command_forget(cmd, arg)
        elif cmd == "sessions":
            self._command_sessions(arg)
        elif cmd == "resume":
            await self._command_resume(arg)
        elif cmd == "export":
            self._command_export()
        elif cmd in ("yes", "y"):
            self._command_confirm(True)
        elif cmd in ("no", "n"):
            self._command_confirm(False)
        elif cmd == "reset":
            self._command_reset(arg)
        elif cmd == "system":
            self._command_system(arg)
        else:
            self.system(f"Unknown command: /{cmd}   (/help lists commands)")

    async def _command_web(self, arg: str) -> None:
        """Search, then answer from the results. Works for modules without tools too."""
        if not arg:
            self.system("Usage: /web <query>")
            return
        if self.can_start():
            self.busy = True
            self.run_web_turn(arg)

    def _post_search(self, header: str, urls: List[str]) -> None:
        """Which provider answered; a backup answer says why, in amber, so a dead key is seen."""
        provider = web.BACKUP if "(backup)" in header else web.TAVILY
        if provider == web.BACKUP:
            self.post(theme.backup_entry(header.strip("[]")), step=True, tags="uplink")
        title = f"UPLINK ▸ {len(urls)} sources via {provider}"
        if urls:
            self._post_fold(title, "\n".join(urls), "uplink")
        else:
            self.post(theme.outcome_entry(title), step=True, tags="uplink")

    def _command_voice(self, arg: str) -> None:
        if arg == "on" and not self.voice_on:
            if config.SPEECH_MODEL not in self.installed:
                self.system(f"VOICE MODULE MISSING — run: ollama pull {config.SPEECH_MODEL}  then /rescan")
                return
            self.transmitter = voice.Transmitter(self.client, voice.make_sink(), self.state.voice_fx)
            self.voice_on = True
            self.speak()
            self.conv.add(harness_note(voice.VOICE_ON_NOTE))
            profile = self.profile()
            if profile is not None and self.think():
                if profile.locked:
                    self.system("This module cannot stop reasoning, so spoken replies will be slow.")
                else:
                    self.think_overrides[self.active_model] = False
                    self.system("Reasoning switched off for spoken replies.")
            self.system("ARES VOICE ONLINE — replies are spoken. /voice off to stop.")
        elif arg == "off" and self.voice_on:
            self._voice_off()
            self.conv.add(harness_note(voice.VOICE_OFF_NOTE))
            self.system("ARES VOICE OFFLINE")
        elif arg == "fx" or arg.startswith("fx "):
            self._command_voice_fx(arg[2:].strip())
        elif arg not in ("on", "off"):
            self.system("Usage: /voice on|off   or   /voice fx [name]")
        self.refresh_header()

    def _command_voice_fx(self, name: str) -> None:
        names = " · ".join(voice.EFFECTS)
        if not name:
            self.system(f"VOICE EFFECTS: {names}   (active: {self.state.voice_fx}). /voice fx <name> switches.")
            return
        if name not in voice.EFFECTS:
            self.system(f"No voice effect named {name}. Choose one of: {names}")
            return
        self.state.voice_fx = name
        store.save_state(self.paths, self.state)
        if self.transmitter is not None:
            self.transmitter.effect = name
        self.system(f"VOICE EFFECT — {name} (saved; applies from the next sentence)")

    def _voice_off(self) -> None:
        self.voice_on = False
        self.workers.cancel_group(self, "voice")
        self.transmitter.cut()
        self.transmitter.sink.close()

    @work(exclusive=True, group="voice")
    async def speak(self) -> None:
        try:
            await self.transmitter.run()
        except (httpx.HTTPError, OllamaError) as exc:
            self.fault(f"TRANSMIT failed: {exc}", "Spoken replies are now off.")
            self._voice_off()

    def _command_copy(self) -> None:
        if not self.io.last_reply:
            self.system("Nothing to copy yet.")
            return
        try:
            copy_to_clipboard(self.io.last_reply)
        except (OSError, subprocess.CalledProcessError) as exc:
            self.fault(f"Copy failed: {exc}")
            return
        self.system("Last reply copied.")

    def _command_switch(self, arg: str) -> None:
        tokens = arg.split(maxsplit=1)
        if len(tokens) < 2 or tokens[0].lower() != "model":
            self.system("Usage: /switch model <name or prefix>")
            return
        target = tokens[1].strip().lower()
        names = self.model_names
        match = (
            next((n for n in names if n.lower() == target), None)
            or next((n for n in names if n.lower().startswith(target)), None)
            or next((n for n in names if target in n.lower()), None)
        )
        if match is None:
            self.system(f"MODULE NOT INSTALLED — {target}   (run: ollama pull <name>, then /rescan)")
            return
        if match != self.active_model:
            self.switch_module(match)

    def _command_think(self, arg: str) -> None:
        profile = self.profile()
        if profile is None:
            self.system("No module is active.")
            return
        if not arg:
            state = ("no reasoning mode" if profile.think is None else
                     ("on" if self.think() else "off") + (" (locked)" if profile.locked else ""))
            self.system(f"Reasoning for {self.active_model}: {state}. /think on|off, or /think <question> "
                        "for one message.")
            return
        if profile.think is None:
            self.system("This module has no reasoning mode.")
            return
        if profile.locked:
            self.system("Reasoning cannot be changed for this module.")
            return
        if arg not in ("on", "off"):
            self.start_turn(self.prompt.expand(arg), reason_once=True)
            return
        self.think_overrides[self.active_model] = arg == "on"
        self.system(f"Reasoning {arg} for {self.active_model}, from the next request.")
        self.refresh_header()

    def _command_sector(self, arg: str) -> None:
        if not arg:
            state = "read-only" if not self.policy.write_tools else "write tools online"
            self.system(f"SECTOR {self.workspace} — {state}. /sector <folder> binds another.")
            return
        target = Path(arg).expanduser()
        if not target.is_absolute():
            target = self.workspace / target
        if not target.is_dir():
            self.fault(f"SECTOR NOT FOUND — {target} is not a folder.")
            return
        self._bind(target.resolve())
        self.io.reset_trace()
        self.conv = self._new_conversation()
        self.system(f"SECTOR BOUND — {self._short_path(self.workspace)}. The system prompt is set "
                    "per session, so the context was cleared (memories are kept).")
        if self.policy.write_tools:
            self.system("Write tools online: " + ", ".join(self.toolbox.names()))
        else:
            self.post(theme.warning_entry(self._read_only_notice()))
        self.refresh_header()

    def _command_tools(self) -> None:
        profile = self.profile()
        lines = [f"Workspace: {self.workspace}"]
        if profile is not None:
            kind = "profiled" if profile.profiled else "unprofiled"
            lines.append(f"Module {self.active_model} ({kind}): {profile.note or 'no note'}")
            if not profile.tools:
                lines.append("This module cannot use tools.")
        lines.extend(self.toolbox.status_lines() or ["No tools are online."])
        self.system("\n".join(lines))

    def _command_remember(self, arg: str) -> None:
        if not arg:
            self.system("Usage: /remember <fact>")
            return
        self.state.memories.append(arg)
        store.save_state(self.paths, self.state)
        self.post(theme.permanence_entry(f"COMMITTED TO PERMANENCE: {arg}"))
        self._memory_changed(f"Record saved. {memory_record(arg)}")

    def _memory_changed(self, note: str) -> None:
        """The system prompt is frozen per session, so a running session gets a note instead."""
        if self.conv.messages:
            self.conv.add(harness_note(note))
            self.system("ARES is told now; the change joins its core memory after /clear.")
        else:
            self.conv = self._new_conversation()

    def _command_memories(self) -> None:
        if not self.state.memories:
            self.system("PERMANENCE: no records")
            return
        listing = "\n".join(f"{i}. {m}" for i, m in enumerate(self.state.memories, 1))
        self.system(f"PERMANENCE: {len(self.state.memories)} records\n{listing}")

    def _command_forget(self, cmd: str, arg: str) -> None:
        tokens = arg.split()
        if cmd == "delete" and tokens and tokens[0].lower() in ("mem", "memory"):
            tokens = tokens[1:]
        if not tokens or not tokens[0].isdigit():
            self.system("Usage: /forget <n>   or   /delete mem <n>")
            return
        index = int(tokens[0]) - 1
        if not 0 <= index < len(self.state.memories):
            self.system("No memory with that number. /memories lists them.")
            return
        self._pending = ("memory", index)
        self.system(f"About to delete memory {index + 1}: {self.state.memories[index]}\n"
                    "Type /yes to confirm or /no to cancel.")

    def _command_confirm(self, confirmed: bool) -> None:
        pending, self._pending = self._pending, None
        if pending is None:
            self.system("Nothing is waiting for confirmation.")
        elif not confirmed:
            self.system("Deletion cancelled.")
        elif pending[0] == "memory" and 0 <= pending[1] < len(self.state.memories):
            index = pending[1]
            gone = self.state.memories.pop(index)
            store.save_state(self.paths, self.state)
            self.system(f"RECORD {index + 1} DEREZZED: {gone}")
            self._memory_changed(f"Record removed. {memory_record(gone)}")
        elif pending[0] == "sessions":
            for saved in pending[1]:
                saved.path.unlink(missing_ok=True)
            self._listing = []
            self.system(f"SESSIONS DEREZZED: {len(pending[1])}. /sessions lists what is left.")

    def _command_reset(self, arg: str) -> None:
        if arg.lower() not in ("mem", "memory", "memories"):
            self.system("Usage: /reset mem")
            return
        count = len(self.state.memories)
        self.state.memories.clear()
        self._pending = None
        store.save_state(self.paths, self.state)
        self.system(f"PERMANENCE: {count} records derezzed")
        self._memory_changed("All saved memories were removed.")

    # --- saved sessions ---------------------------------------------------

    def _past_sessions(self, query: str = "") -> List[sessions.Saved]:
        """Saved sessions other than the live one, newest first; damaged files are named and skipped."""
        found, problems = sessions.list_saved(self.paths.data_dir, query)
        for problem in problems:
            self.system(f"Skipped a saved session: {problem}")
        return [saved for saved in found if saved.path != self.session.path]

    def _announce_last_session(self) -> None:
        self._listing = self._past_sessions()
        if self._listing:
            last = self._listing[0]
            self.post(theme.muted_entry(
                f"last session: \"{last.title}\" · {last.started.replace('T', ' ')[:16]} · /resume 1 reopens it, "
                "/sessions lists all"))

    def _command_sessions(self, arg: str) -> None:
        words = arg.split()
        if words and words[0].lower() == "delete":
            self._command_sessions_delete(words[1:])
            return
        self._listing = self._past_sessions(arg)[:20]
        if not self._listing:
            self.system("No saved sessions" + (f" match \"{arg}\"." if arg else " yet."))
            return
        lines = [f"{i}. {s.started.replace('T', ' ')[:16]} · {s.title} · {s.turns} turns · {s.module} · "
                 f"{self._short_path(Path(s.sector))}" for i, s in enumerate(self._listing, 1)]
        self.system("SAVED SESSIONS (/resume <n>)\n" + "\n".join(lines))

    def _command_sessions_delete(self, words: List[str]) -> None:
        if words == ["all"]:
            doomed = self._past_sessions()
        elif len(words) == 1 and words[0].isdigit() and 1 <= int(words[0]) <= len(self._listing):
            doomed = [self._listing[int(words[0]) - 1]]
        else:
            self.system("Usage: /sessions delete <n> (from the last /sessions list) or /sessions delete all")
            return
        if not doomed:
            self.system("No saved sessions to delete.")
            return
        self._pending = ("sessions", doomed)
        names = "all saved sessions" if words == ["all"] else f'"{doomed[0].title}"'
        self.system(f"About to delete {names} ({len(doomed)}). This cannot be undone. "
                    "Type /yes to confirm or /no to cancel.")

    async def _command_resume(self, arg: str) -> None:
        if not (arg.isdigit() and 1 <= int(arg) <= len(self._listing)):
            self.system("Usage: /resume <n>, a number from the last /sessions list.")
            return
        try:
            saved = sessions.load(self._listing[int(arg) - 1].path)
        except sessions.SessionError as error:
            self.fault(f"Cannot resume: {error}")
            return
        sector = Path(saved.sector)
        if sector.is_dir() and sector != self.workspace:
            self._bind(sector)
        conv = self._new_conversation()
        conv.replace_messages(list(saved.messages))
        if self.voice_on:
            conv.add(harness_note(voice.VOICE_ON_NOTE))
        self.conv = conv
        self.session = sessions.SessionLog.reopen(saved.path, len(saved.messages), conv.generation)
        self.session.sync(conv.messages, conv.generation)  # the voice note, if any
        self._session_started = True
        await self._redraw(saved)
        if not sector.is_dir():
            self.system(f"The session's sector {saved.sector} no longer exists; staying in "
                        f"{self._short_path(self.workspace)}.")
        if conv.estimate() > config.full_at(self.think()):
            self.system(f"This session is over the context budget (about {conv.estimate()} tokens). "
                        "/compact summarises the older turns before you continue.")
        self.refresh_header()

    async def _redraw(self, saved: sessions.Saved) -> None:
        """The saved screen, marked as restored; nothing is re-run and nothing is re-saved."""
        await self.entries.remove_children()
        self.io.reset_trace()
        self._redrawing = True
        try:
            for entry in saved.screen:
                text = sessions.restore_text(entry["text"], entry["spans"])
                role = entry["role"]
                if role == "reply":
                    reply = ReplyEntry()
                    await self.entries.mount(reply)
                    reply.write(text.plain)
                    reply.close()
                elif role == "fold":
                    self._post_fold(entry.get("title", ""), text.plain)
                else:
                    self.post(text, step=role == "step", user=role == "user")
            self.post(theme.permanence_entry(
                f"SESSION RESTORED — \"{saved.title}\" · {saved.turns} turns · from {saved.started[:16]}"))
        finally:
            self._redrawing = False

    def _command_export(self) -> None:
        if not self._session_started or not self.session.path.exists():
            self.system("Nothing to export yet.")
            return
        if self.can_start():
            self.busy = True
            self.run_export()

    @work(group="turn")
    async def run_export(self) -> None:
        """Through write_file, so the normal approval (and the read-only refusal) applies."""
        try:
            self.session.sync(self.conv.messages, self.conv.generation)
            text = sessions.as_markdown(sessions.load(self.session.path))
            name = f"ares-session-{time.strftime('%Y-%m-%d-%H%M%S')}.md"
            call = agent.ToolCall({"function": {"name": "write_file",
                                                "arguments": {"path": name, "content": text}}})
            self.post(self.toolbox.display(call), step=True)
            outcome, result = await self.toolbox.execute(call, self.conv, self.io)
            if outcome != "halt":
                self.post_tool_outcome(call, outcome, result)
        except sessions.SessionError as error:
            self.fault(f"Export failed: {error}")
        finally:
            self.busy = False

    def _command_system(self, arg: str) -> None:
        if not arg:
            self.system("Usage: /system <instruction>")
            return
        self.conv.add({"role": "system", "content": arg})
        self.system("Instruction recorded for this session.")
