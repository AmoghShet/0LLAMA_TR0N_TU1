from __future__ import annotations

import asyncio
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import psutil
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.widgets import Collapsible, Footer, Input, ListView, Static

from . import agent, config, store, theme, voice, web
from .approval import ApprovalScreen
from .ollama import OllamaClient, OllamaError
from .permissions import Approval, ApprovalRequest, Policy
from .prompt import build_system_prompt, harness_note, neutralise
from .tools import UNTRUSTED, build_toolbox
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
  /tools                    tools, workspace and module profile
  /sector <folder>          bind the workspace (new session); /sector shows it
  /trace                    show or hide the TRACE pane
  /web <query>              search the web and answer from the results
  /clear, /cls              start a new session (memories are kept)
  /remember <fact>          save a memory
  /mem, /memory, /memories  list memories
  /forget <n>, /delete mem <n>   delete a memory (/yes or /no to confirm)
  /reset mem                delete all memories
  /system <text>            add an instruction for this session
  /copy                     copy the last ARES reply
  /voice on|off             spoken replies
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
        self._trace = ""
        self.last_reply = ""

    def reset_trace(self) -> None:
        self._trace = ""
        self.app.trace_text.update(theme.trace_text(""))

    def step_started(self, index: int) -> None:
        if index > 1 and self._trace:
            self._trace += f"\n── step {index} ──\n"

    def reasoning(self, text: str) -> None:
        self._trace += text
        self.app.trace_text.update(theme.trace_text(self._trace))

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
        else:
            self._reply.remove()
        self._reply = None
        if self.app.voice_on:
            self.app.transmitter.end_of_reply()

    def reply_rejected(self, reason: str) -> None:
        self.close_reply()
        if self.app.voice_on:
            self.app.transmitter.cut()  # a rejected reply is never spoken
        self.app.post(theme.muted_entry(f"not accepted — {reason}"))

    def tool_started(self, call: agent.ToolCall) -> None:
        self.close_reply()
        self.app.post(self.app.toolbox.display(call))

    def tool_finished(self, call: agent.ToolCall, outcome: str, text: str) -> None:
        self.close_reply()
        self.app.post_tool_outcome(call, outcome, text)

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
        self._pending_memory_delete: Optional[int] = None
        self._glyph = 0
        self._stats = ""
        self.listening = False
        self._receiver: Optional[voice.Receiver] = None
        self._meter = ""
        self.transmitter: Optional[voice.Transmitter] = None
        self.installed: List[str] = []
        self.capabilities: Dict[str, List[str]] = {}
        self._trace_choice: Optional[bool] = None  # None = follow the module and the width

    # --- layout ----------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Horizontal(id="root"):
            with Vertical(id="sidebar"):
                yield Static("ARES // GRID", id="logo")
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
                write_tools=self.policy.write_tools, web_search="web_search" in self.toolbox.names(),
            )
        conv = agent.Conversation(system(False), system(True), store.Trace(self.paths))
        if self.voice_on:
            conv.add(harness_note(voice.VOICE_ON_NOTE))
        return conv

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

    def post(self, content: Text) -> Static:
        entry = Static(content)
        self.entries.mount(entry)
        return entry

    def system(self, text: str) -> None:
        self.post(theme.system_entry(text))

    def fault(self, error: str, fix: str = "") -> None:
        self.post(theme.fault_entry(error, fix))

    def post_tool_outcome(self, call: agent.ToolCall, outcome: str, text: str) -> None:
        if outcome == "ran" and call.name in ("write_file", "edit_file"):
            self.post(theme.outcome_entry("PRINTED", text))
        elif call.name == "run_shell" and outcome in ("ran", "failed"):
            status, _, output = text.partition("\n")
            self.post(theme.outcome_entry(status.upper()))
            self._post_output(output)
        elif outcome == "ran" and call.name == "web_search":
            self._post_sources([line for line in text.splitlines() if line.startswith("http")])
        elif outcome == "ran":
            self._post_output(text)
        elif outcome == "failed":
            self.post(theme.muted_entry(text))
        else:
            self.post(theme.muted_entry(f"not run — {text}"))

    def _post_output(self, output: str) -> None:
        """Short output inline; longer output folded away under its size."""
        if not output:
            return
        lines = output.count("\n") + 1
        if lines <= 3:
            self.post(theme.muted_entry(output))
            return
        self.entries.mount(Collapsible(
            Static(theme.muted_entry(output)), title=Content(f"output · {lines} lines"),
            collapsed=True))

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
        """Give the transcript the room: side panes go when the window is narrow.

        TRACE shows by default only for a module that reasons; /trace overrides that.
        """
        width = self.size.width
        self.sidebar.display = width >= 90
        wanted = bool(self.think()) if self._trace_choice is None else self._trace_choice
        self.trace_log.display = wanted and width >= 100

    def refresh_header(self) -> None:
        self.fit_panes()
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
        if self.listening:
            line = Text.assemble(("● RECEIVING (mic on) ", theme.HOT), (self._meter, theme.HOT),
                                 ("  ctrl+r to finish · esc to cancel", theme.MUTED))
        elif self.voice_on and self.transmitter.speaking and not self.busy:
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
        uplink = ("uplink online" if "web_search" in self.toolbox.names()
                  else "UPLINK OFFLINE — set OLLAMA_API_KEY")
        self.post(theme.boot_entry(
            "CONNECT", f"permanence records … {len(self.state.memories)} · {uplink}"))
        try:
            await self._activate(self.active_model, previous=None)
        except (httpx.HTTPError, OllamaError) as exc:
            self.fault(f"Could not prepare {self.active_model}: {exc}", "/rescan retries.")
            return
        tools = ", ".join(self.toolbox.names()) if self.tools_enabled() else "none (chat only)"
        self.post(theme.boot_entry(
            "POPULATE", f"module {self.active_model} · sector "
            f"{self._short_path(self.workspace)} · tools: {tools}"))
        if not self.policy.write_tools:
            self.post(theme.warning_entry(self._read_only_notice()))
        profile = self.profile()
        if profile and not profile.tools:
            options = [f"/switch model {name} ({why})" for name, why in (
                (config.TASK_MODEL, "most reliable at tasks"),
                (config.RECOMMENDED_MODEL, "best in character")) if name in models]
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

    def start_turn(self, text: str) -> bool:
        if not self.can_start():
            return False
        self.busy = True
        self.run_turn(text)
        return True

    @work(group="turn")
    async def run_turn(self, text: str) -> None:
        await self._turn(text, shown=text)

    @work(group="turn")
    async def run_web_turn(self, query: str, key: str) -> None:
        """Search, then answer from the results. A worker, so the app stays live meanwhile."""
        self._glyph_timer.resume()
        self.refresh_activity()
        # The query leaves this machine, so it is shown before it is sent.
        self.post(theme.tool_entry("UPLINK", f'"{query}" via {web.SEARCH_PROVIDER}'))
        try:
            results = await web.search(query, key)
        except web.WebError as error:
            self.busy = False
            self._glyph_timer.pause()
            self.fault(f"UPLINK failed: {error}")
            self.refresh_activity()
            return
        except BaseException:
            self.busy = False
            raise
        self._post_sources([result.url for result in results])
        self.conv.seen_urls.update(result.url for result in results)
        found = neutralise(web.format_results(results))
        await self._turn(f"{query}\n\n{UNTRUSTED.format(source=web.SEARCH_PROVIDER)}\n{found}",
                         shown=query)

    async def _turn(self, text: str, shown: str) -> None:
        """`shown` is what the user typed; `text` may carry search results after it."""
        self.post(theme.user_entry(shown))
        self.io.reset_trace()
        self.trace_log.anchor()
        self._glyph_timer.resume()
        self.refresh_activity()
        try:
            await agent.run_turn(
                self.conv, text, model=self.active_model, think=self.think(),
                tools_enabled=self.tools_enabled(), client=self.client,
                toolbox=self.toolbox, io=self.io, typed=shown,
            )
        finally:
            self.busy = False
            # Also runs when the app is closing, when the widgets are already gone.
            if not self.closing:
                self._finish_turn(self.conv.last_result)

    def _finish_turn(self, result: Optional[agent.TurnResult]) -> None:
        self._glyph_timer.pause()
        self.io.close_reply()
        if self.voice_on and (result is None or result.status != "done"):
            self.transmitter.cut()
        if result is not None:
            self._report_exit(result)
            if result.returned_text and not self.prompt.value:
                self.prompt.value = result.returned_text
            if result.eval_tokens:
                rate = result.eval_tokens / result.eval_seconds if result.eval_seconds else 0.0
                self.post(theme.muted_entry(
                    f"{result.calls} steps · {result.eval_tokens} tok · {rate:.1f} tok/s · "
                    f"{result.seconds:.1f} s"))
        self.refresh_header()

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
        self.refresh_activity()
        finished = False
        try:
            async for event in self._receiver.events():
                kind = event["type"]
                if kind == "level":
                    self._meter = (self._meter + voice.level_bar(event["db"]))[-12:]
                    self.refresh_activity()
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
                self.refresh_activity()
        if finished:
            self.system("HEARD — Enter to send" if heard.text.strip() else "Nothing was heard.")
        else:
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
        key = os.environ.get("OLLAMA_API_KEY")
        if not arg:
            self.system("Usage: /web <query>")
            return
        if not key:
            self.system("UPLINK OFFLINE — web search needs a key. Create one at ollama.com "
                        "(Settings › Keys), then start ARES with OLLAMA_API_KEY set.")
            return
        if self.can_start():
            self.busy = True
            self.run_web_turn(arg, key)

    def _post_sources(self, urls: List[str]) -> None:
        self.post(theme.outcome_entry(f"UPLINK ▸ {len(urls)} sources"))
        if urls:
            self.post(theme.muted_entry("\n".join(urls)))

    def _command_voice(self, arg: str) -> None:
        if arg == "on" and not self.voice_on:
            if config.SPEECH_MODEL not in self.installed:
                self.system(f"VOICE MODULE MISSING — run: ollama pull {config.SPEECH_MODEL}  then /rescan")
                return
            self.transmitter = voice.Transmitter(self.client, voice.make_sink())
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
        elif arg not in ("on", "off"):
            self.system("Usage: /voice on|off")
        self.refresh_header()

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
        if arg not in ("on", "off"):
            self.system("Usage: /think on|off")
            return
        if profile.think is None:
            self.system("This module has no reasoning mode.")
            return
        if profile.locked:
            self.system("Reasoning cannot be changed for this module.")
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
        self._memory_changed(f"Memory saved: {arg}")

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
        self._pending_memory_delete = index
        self.system(f"About to delete memory {index + 1}: {self.state.memories[index]}\n"
                    "Type /yes to confirm or /no to cancel.")

    def _command_confirm(self, confirmed: bool) -> None:
        index = self._pending_memory_delete
        self._pending_memory_delete = None
        if index is None:
            self.system("Nothing is waiting for confirmation.")
        elif not confirmed:
            self.system("Deletion cancelled.")
        elif 0 <= index < len(self.state.memories):
            gone = self.state.memories.pop(index)
            store.save_state(self.paths, self.state)
            self.system(f"RECORD {index + 1} DEREZZED: {gone}")
            self._memory_changed(f"Memory removed: {gone}")

    def _command_reset(self, arg: str) -> None:
        if arg.lower() not in ("mem", "memory", "memories"):
            self.system("Usage: /reset mem")
            return
        count = len(self.state.memories)
        self.state.memories.clear()
        self._pending_memory_delete = None
        store.save_state(self.paths, self.state)
        self.system(f"PERMANENCE: {count} records derezzed")
        self._memory_changed("All saved memories were removed.")

    def _command_system(self, arg: str) -> None:
        if not arg:
            self.system("Usage: /system <instruction>")
            return
        self.conv.add({"role": "system", "content": arg})
        self.system("Instruction recorded for this session.")
