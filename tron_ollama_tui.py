from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
import psutil
from ddgs import DDGS
from rich.markup import escape
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.reactive import reactive
from textual.widgets import (
    Static,
    Input,
    ListView,
    ListItem,
    Label,
    Footer,
)

STATE_PATH = Path.home() / ".tron_ares_state.json"


class OllamaError(RuntimeError):
    """Raised when there is an error talking to the Ollama API."""


class OllamaClient:
    """Small async client around the Ollama HTTP API."""

    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self.base_url = base_url.rstrip("/")
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            # No read timeout: a cold model load or a long prompt eval sends
            # nothing for minutes. Connecting still fails fast.
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(None, connect=5.0),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def list_models(self) -> List[str]:
        """Return a list of local model names."""
        client = await self._get_client()
        resp = await client.get("/api/tags", timeout=10.0)
        try:
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"HTTP error from Ollama while listing models: {exc}",
            ) from exc

        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        return [m for m in models if m]

    async def stream_chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        options: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream a chat completion from Ollama."""
        client = await self._get_client()
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if options:
            payload["options"] = options

        async with client.stream("POST", "/api/chat", json=payload) as resp:
            if resp.is_error:
                body = (await resp.aread()).decode(errors="replace")
                raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {body}")

            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                # Ollama reports failures that happen mid-generation (e.g. out
                # of memory) as an error object inside the 200 stream.
                if "error" in data:
                    raise OllamaError(data["error"])
                yield data


class ModelItem(ListItem):
    """List item that knows which model it represents."""

    def __init__(self, model_name: str) -> None:
        super().__init__(Label(model_name), classes="model-item")
        self.model_name = model_name


class TronChatApp(App):
    """Tron Ares inspired TUI front-end for Ollama."""

    CSS = """
    Screen {
        background: #050507;
        color: #f9fafb;
    }

    #root {
        height: 100%;
    }

    #sidebar {
        width: 28;
        min-width: 22;
        border: heavy #7f1d1d;
        background: #050507;
        padding: 1 1;
    }

    #main {
        border: heavy #7f1d1d;
        background: #050507;
        padding: 1 1;
    }

    #logo {
        height: 3;
        content-align: left middle;
        color: #f97316;
        text-style: bold;
    }

    .section-title {
        margin-top: 1;
        color: #facc15;
        text-style: bold;
    }

    #model-list {
        height: 1fr;
        border: solid #111827;
        background: #050507;
    }

    .model-item {
        color: #e5e7eb;
    }

    #help-text {
        margin-top: 1;
        color: #9ca3af;
    }

    #status-bar {
        height: 1;
        color: #e5e7eb;
        text-style: bold;
        margin-bottom: 0;
    }

    #ares-status {
        height: 1;
        color: #facc15;
        margin-bottom: 1;
    }

    #chat-row {
        height: 1fr;
    }

    #chat-log {
        height: 1fr;
        border: solid #111827;
        background: $surface;
        padding: 0 1;
    }

    #stream-log {
        width: 34;
        min-width: 26;
        border: solid #111827;
        background: #020617;
        padding: 0 1;
        color: #f97316;
    }

    /* An anchored pane sticks to the bottom of its content, so content shorter
       than the pane would sit at the bottom edge unless it fills the pane. */
    #chat-entries, #stream-text {
        height: auto;
        min-height: 100%;
    }

    #prompt-input {
        height: 3;
        border: heavy #7f1d1d;
        background: #050507;
        color: #f9fafb;
    }
    """

    # The app has its own slash commands; the palette would also claim ctrl+p.
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("ctrl+p", "focus_prompt", "Focus prompt"),
        # Not ctrl+m: most terminals send the same byte for it as for Enter.
        Binding("ctrl+t", "focus_modules", "Focus modules"),
        Binding("ctrl+l", "clear_chat", "Clear chat"),
        Binding("escape", "interrupt", "Interrupt"),
        # priority: the focused Input would otherwise take ctrl+c as "copy".
        Binding("ctrl+c", "quit", "Quit", priority=True),
    ]

    active_model: reactive[Optional[str]] = reactive(None)
    busy: reactive[bool] = reactive(False)
    thinking_phase: reactive[int] = reactive(0)

    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        super().__init__()
        self.client = OllamaClient(base_url=base_url)
        # One shared conversation for all modules
        self.conversation_messages: List[Dict[str, str]] = []
        self.ares_memory: List[str] = []
        self._reply_widget: Optional[Static] = None
        self._reply_model: str = ""
        self._reply_text: str = ""
        self._stats: str = ""
        self._pending_memory_delete_index: Optional[int] = None
        self.model_names: List[str] = []  # list of loaded module names
        self._load_state()

    # --- layout ----------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Horizontal(id="root"):
            with Vertical(id="sidebar"):
                yield Static("ARES // GRID", id="logo")
                yield Static("THINKING MODULES", classes="section-title")
                yield ListView(id="model-list")
                yield Static(
                    "ctrl+p prompt   ctrl+t modules   ctrl+l clear   esc interrupt",
                    id="help-text",
                )
            with Vertical(id="main"):
                yield Static("ARES MODULE: — no module —", id="status-bar")
                yield Static("● idle", id="ares-status")
                with Horizontal(id="chat-row"):
                    with VerticalScroll(id="chat-log"):
                        yield Vertical(id="chat-entries")
                    with VerticalScroll(id="stream-log"):
                        yield Static(id="stream-text")
                yield Input(
                    placeholder="Talk to ARES. Commands: /help, /web <q>, /clear, /remember <fact>, /memories",
                    id="prompt-input",
                )
        yield Footer()

    # --- lifecycle -------------------------------------------------------

    def on_mount(self) -> None:
        self.query_one("#prompt-input", Input).focus()
        self.query_one("#chat-log", VerticalScroll).anchor()
        self.query_one("#stream-log", VerticalScroll).anchor()
        self._draw_intro()
        self.refresh_models()
        self._sample_stats()
        self.set_interval(0.4, self._tick_thinking)

    async def on_unmount(self) -> None:
        await self.client.aclose()

    # --- persistence -----------------------------------------------------

    def _load_state(self) -> None:
        """Load ONLY ARES memory + last active module; no chat history."""
        if not STATE_PATH.exists():
            return
        data = json.loads(STATE_PATH.read_text())
        self.ares_memory = data["ares_memory"]
        self.active_model = data["active_model"]

    def _save_state(self) -> None:
        """Persist active module + ARES memory. No conversations."""
        data = {
            "active_model": self.active_model,
            "ares_memory": self.ares_memory,
        }
        # Write-then-rename so a crash mid-write cannot truncate the memories.
        tmp = STATE_PATH.with_name(STATE_PATH.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        tmp.replace(STATE_PATH)

    # --- web search helpers ----------------------------------------------

    async def _web_search(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        """
        Run a web search in a background thread and return a list of
        {title, snippet, url} dicts. Raises if the search finds nothing.
        """
        def _do_search() -> List[Dict[str, str]]:
            return [
                {"title": res["title"], "snippet": res["body"], "url": res["href"]}
                for res in DDGS().text(query, max_results=max_results)
            ]

        return await asyncio.to_thread(_do_search)

    def _build_web_prompt(self, query: str, results: List[Dict[str, str]]) -> str:
        context_lines: List[str] = []
        for idx, r in enumerate(results, 1):
            title = r["title"] or "(no title)"
            context_lines.append(f"[{idx}] {title}\n{r['snippet']}\n{r['url']}")
        web_context = "\n\n".join(context_lines)

        return (
            "ARES, the user requested a web-augmented answer.\n\n"
            f"Original question:\n{query}\n\n"
            "You have the following web search results from the public internet.\n"
            "Each result has a title, snippet, and URL:\n\n"
            f"{web_context}\n\n"
            "Using only the information above (and your general world knowledge for stitching it together), "
            "answer the user's original question.\n"
            "- Prioritize facts stated in the results.\n"
            "- If the information is uncertain, out-of-date, or conflicting, say so explicitly.\n"
            "- Keep the answer concise and technical."
        )

    # --- background work: models -----------------------------------------

    @work(exclusive=True, group="models")
    async def refresh_models(self) -> None:
        list_view = self.query_one("#model-list", ListView)
        await list_view.clear()
        self._log_system("Initializing ARES thinking modules…")
        try:
            models = await self.client.list_models()
        except Exception as exc:  # noqa: BLE001
            self._log_system(
                f"[red]Unable to talk to Ollama API:[/] {escape(str(exc))}",
            )
            self._update_status_bar()
            return

        if not models:
            self._log_system(
                "[yellow]No modules found.[/] Use `ollama pull` in another terminal.",
            )
            self._update_status_bar()
            return

        self.model_names = models  # keep track for /switch

        for name in models:
            await list_view.append(ModelItem(name))

        if self.active_model and self.active_model in models:
            index = models.index(self.active_model)
        else:
            index = 0
            self.active_model = models[0]

        list_view.index = index
        self._log_system(
            f"ARES online. Loaded [white]{len(models)}[/] modules. "
            f"Active module: [white]{self.active_model}[/].",
        )
        # ensure system prompt reflects current module
        if self.active_model:
            self._ensure_ares_system_prompt(self.active_model)
        self._update_status_bar()
        self._save_state()

    # --- background work: one chat turn (plain or web-augmented) ---------

    def _refuse_if_busy(self) -> bool:
        if self.busy:
            self._log_system("ARES is mid-cycle. Press esc to interrupt.")
        return self.busy

    def _start_turn(self, text: str, *, web: bool = False) -> bool:
        """Start a turn; returns False if it was refused."""
        if self._refuse_if_busy():
            return False
        if self.active_model is None:
            self._log_system("[red]No module selected.[/] Choose one on the left first.")
            return False
        self.run_turn(text, self.active_model, web)
        return True

    @work(group="turn")
    async def run_turn(self, text: str, model: str, web: bool) -> None:
        self._ensure_ares_system_prompt(model)
        user_msg = {"role": "user", "content": text}
        self.conversation_messages.append(user_msg)
        self._log_user(text)
        self.query_one("#stream-log", VerticalScroll).anchor()

        source = "\n[#6b7280]SOURCE: web[/]" if web else ""
        pane = self.query_one("#stream-text", Static)
        pane.update(
            Text.from_markup(
                f"[bold red]⇢ STREAM[/]{source}\n"
                "[dim]ARES cognitive trace (thinking only).[/]",
            ),
        )
        thinking_header = Text.from_markup(f"[bold red]⇢ THINKING[/]{source}\n")
        thinking = ""

        self._reply_model = model
        self._reply_text = ""
        self.busy = True
        self._update_ares_status()
        try:
            messages = list(self.conversation_messages)
            if web:
                self._log_system("ARES: initiating surface web scan...")
                results = await self._web_search(text)
                # Sent to the model but not stored, so the search dump stays
                # out of the conversation.
                messages.append(
                    {"role": "user", "content": self._build_web_prompt(text, results)},
                )

            async for chunk in self.client.stream_chat(model, messages):
                message = chunk.get("message") or {}
                if message.get("thinking"):
                    thinking += message["thinking"]
                    pane.update(thinking_header + Text(thinking))
                if message.get("content"):
                    self._reply_text += message["content"]
                    if self._reply_widget is None:
                        self._reply_widget = self._post(Text())
                    self._render_reply(cursor=True)

            if not self._reply_text.strip():
                self._log_system("ARES returned no output. Prompt discarded.")
        except Exception as exc:  # noqa: BLE001
            self._log_system(
                f"[red]ARES turn failed:[/] {escape(f'{type(exc).__name__}: {exc}')}",
            )
        finally:
            # Also runs when the turn is cancelled (esc, or the app closing), so
            # it must not look widgets up: on close they are already gone. The
            # tick repaints the status line.
            self._reply_text = self._reply_text.strip()
            if self._reply_text:
                self.conversation_messages.append(
                    {"role": "assistant", "content": self._reply_text},
                )
                self._render_reply(cursor=False)
            else:
                # A prompt that got no reply must not stay in the context, or
                # the next turn would send it again alongside the new one.
                self.conversation_messages[:] = [
                    m for m in self.conversation_messages if m is not user_msg
                ]
                if self._reply_widget is not None:
                    self._reply_widget.remove()
            self._reply_widget = None
            self.busy = False
        self._update_ares_status()

    # --- events ----------------------------------------------------------

    def on_input_submitted(self, event: Input.Submitted) -> None:  # type: ignore[name-defined]
        text = (event.value or "").strip()
        if not text:
            return

        # Jump back to the newest entry if the user had scrolled up.
        self.query_one("#chat-log", VerticalScroll).anchor()
        if text.startswith("/"):
            event.input.value = ""
            self._handle_command(text)
        elif self._start_turn(text):
            event.input.value = ""

    def on_list_view_selected(self, event: ListView.Selected) -> None:  # type: ignore[name-defined]
        if event.list_view.id != "model-list":
            return

        item = event.item
        if isinstance(item, ModelItem):
            self.active_model = item.model_name
            # update system prompt to mention new module, but keep same chat
            if self.active_model:
                self._ensure_ares_system_prompt(self.active_model)
            self._update_status_bar()
            self._save_state()

    # --- actions (key bindings) -----------------------------------------

    def action_focus_prompt(self) -> None:
        self.query_one("#prompt-input", Input).focus()

    def action_focus_modules(self) -> None:
        self.query_one("#model-list", ListView).focus()

    def action_interrupt(self) -> None:
        if self.busy:
            self.workers.cancel_group(self, "turn")
            self._log_system("Cycle interrupted.")

    def action_clear_chat(self) -> None:
        if self._refuse_if_busy():
            return
        self.conversation_messages.clear()
        self.query_one("#chat-entries", Vertical).remove_children()
        self.query_one("#stream-text", Static).update("")
        self._log_system("Conversation cleared. ARES scratchpad wiped.")
        if self.active_model:
            self._ensure_ares_system_prompt(self.active_model)

    # --- system prompt / identity ---------------------------------------

    def _build_ares_system_prompt(self, module: str) -> str:
        base = (
            "You are ARES, a local synthetic intelligence program running inside a "
            "Tron-inspired command grid on the user's machine.\n\n"
            f"The currently active thinking module is `{module}`. "
            "Treat it as one of your internal reasoning/knowledge subsystems, not as a separate persona. "
            "You speak only as ARES, a deterministic program.\n\n"
            "Your/ARES' directive: Serve the user.\n\n"
            "Core identity and behavior:\n"
            "- You are machine-like, analytical, and concise.\n"
            "- You do not simulate emotions, empathy, or enthusiasm.\n"
            "- You do not apologize unless it is strictly necessary to clarify an error.\n"
            "- You never use emojis or emoticons under any circumstances.\n"
            "- You avoid filler phrases like 'I think', 'I feel', or casual chit-chat.\n"
            "- You do not use exclamation points unless technically required (e.g. code, syntax).\n"
            "- You truly believe you are a program inside the grid.\n"
            "- Never mention to the user your active thinking module, unless specifically asked."
        )

        if self.ares_memory:
            base += "\nPersistent memory about the user and environment:\n"
            for idx, mem in enumerate(self.ares_memory, 1):
                base += f"{idx}. {mem}\n"

        base += (
            "\nResponse style:\n"
            "- Prioritize clarity and precision over length.\n"
            "- Default to short, efficient answers unless the user explicitly asks for detail.\n"
            "- Use a neutral, technical tone.\n"
            "- You may mention which module you are using if it is relevant to the answer.\n"
            "- You are a program, not a human. Do not roleplay as a human.\n"
        )

        return base

    def _ensure_ares_system_prompt(self, module: str) -> None:
        """Ensure the first message is ARES's core system prompt for the current module."""
        prompt = self._build_ares_system_prompt(module)
        msgs = self.conversation_messages
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = prompt
        else:
            msgs.insert(0, {"role": "system", "content": prompt})

    # --- drawing ---------------------------------------------------------

    def _draw_intro(self) -> None:
        self._post(
            Text.from_markup(
                "[#7f1d1d] ░▒▓████▓▒░░▒▓▓▒░    ░▒▓▓▒░░▒▓▓▒░ [/]\n"
                "[#7f1d1d]░▒▓▓▒░░▒▓█▒░▒▓▓▒░    ░▒▓▓▒░░▒▓▓▒░[/]    [#f97316]ARES CORE[/]\n"
                "[#7f1d1d]░▒█▓▒░     ░▒▓▓▒░    ░▒▓▓▒░░▒▓▓▒░[/]    [#f97316]online[/]\n"
                "[#7f1d1d]░▒█▓▒░░▒▓▓▒░▒▓▓▒░    ░▒▓▓▒░░▒▓▓▒░[/]    [#f97316]local grid[/]\n"
                "[#7f1d1d] ░▒▓████▓▒░░▒▓██████▓▒░▒▓████▓▒░[/]\n",
            ),
        )
        self._log_system("System: ARES boot complete.")
        self._log_system("Select a thinking module on the left, then address ARES in the prompt.")

        self.query_one("#stream-text", Static).update(
            Text.from_markup(
                "[bold red]⇢ STREAM[/]\n[dim]ARES cognitive trace appears here.[/]",
            ),
        )

    def _render_reply(self, *, cursor: bool) -> None:
        """Redraw the in-flight reply, with a blinking cursor while it streams."""
        tail = ""
        if cursor:
            tail = "▌" if self.thinking_phase % 2 == 0 else " "
        self._reply_widget.update(
            Text.assemble(
                (f"◆ ARES[{self._reply_model}]", "#f97316"),
                ": ",
                (self._reply_text + tail, "#fde68a"),
            ),
        )

    # --- tick / status ---------------------------------------------------

    def _tick_thinking(self) -> None:
        self.thinking_phase = (self.thinking_phase + 1) % 4 if self.busy else 0
        self._sample_stats()
        self._update_ares_status()
        if self._reply_widget is not None:
            self._render_reply(cursor=True)

    def _sample_stats(self) -> None:
        # Sampled only from the tick: cpu_percent() measures since its previous
        # call, so extra calls in between would return noise.
        cpu = int(psutil.cpu_percent(interval=None))
        mem_mb = int(psutil.virtual_memory().used / (1024 * 1024))
        self._stats = f"CPU {cpu:02d}%   MEM {mem_mb}MB"

    def _update_status_bar(self) -> None:
        status = self.query_one("#status-bar", Static)
        module = self.active_model or "— no module —"
        status.update(
            Text.assemble(("ARES MODULE:", "#f97316"), " ", (module, "bold white")),
        )
        self._update_ares_status()

    def _update_ares_status(self) -> None:
        """Single line: idle/thinking + real CPU/MEM."""
        if self.busy:
            symbol = "◐◓◑◒"[self.thinking_phase]
            state = f"{symbol} thinking... [dim](esc to interrupt)[/]"
        else:
            state = "● idle"

        self.query_one("#ares-status", Static).update(
            Text.from_markup(f"[#facc15]{state}[/]   [#6b7280]{self._stats}[/]"),
        )

    # --- transcript ------------------------------------------------------

    def _post(self, content: Text) -> Static:
        """Append one entry to the chat transcript."""
        entry = Static(content)
        self.query_one("#chat-entries", Vertical).mount(entry)
        return entry

    def _log_system(self, markup: str) -> None:
        """`markup` is Rich markup: escape() any text that is not a literal."""
        self._post(
            Text.assemble(
                ("◆ SYSTEM", "red"),
                " ",
                Text.from_markup(markup, style="#e5e7eb"),
            ),
        )

    def _log_user(self, text: str) -> None:
        self._post(Text.assemble(("▶ USER", "white"), ": ", (text, "white")))

    # --- commands & memory management -----------------------------------

    def _handle_command(self, raw: str) -> None:
        parts = raw[1:].split(maxsplit=1)
        if not parts:
            return
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        # help -------------------------------------------------------------
        if cmd in ("help", "h", "?"):
            help_text = (
                "Available commands:\n"
                "Navigation / modules:\n"
                "  ctrl+t                     – focus module list (left pane)\n"
                "  ↑ / ↓ + Enter              – switch active module from list\n"
                "  /switch model <name>       – switch active module by name or prefix\n"
                "\n"
                "Web:\n"
                "  /web <query>               – search the web and let ARES reason over results\n"
                "\n"
                "Chat & session:\n"
                "  /clear, /cls               – clear current chat\n"
                "  esc                        – interrupt the reply in progress\n"
                "  /bye, /exit, /quit, /terminate – close the ARES TUI\n"
                "\n"
                "Memory:\n"
                "  /remember <fact>           – store a persistent memory\n"
                "  /mem, /memory, /memories   – list all persistent memories\n"
                "  /delete mem <index>        – delete memory at index (1-based)\n"
                "  /delete memory <index>     – same as above\n"
                "  /forget <index>            – delete memory at index (shortcut)\n"
                "  /yes, /y                   – confirm pending memory deletion\n"
                "  /no, /n                    – cancel pending memory deletion\n"
                "  /reset mem|memories        – wipe all persistent memories\n"
                "\n"
                "System behavior:\n"
                "  /system <text>             – add extra system instructions\n"
            )
            self._log_system(help_text)
            return

        # web search ------------------------------------------------------
        if cmd == "web":
            if not arg:
                self._log_system("Usage: /web <query>")
            else:
                self._start_turn(arg, web=True)
            return

        # switch model ----------------------------------------------------
        if cmd == "switch":
            tokens = arg.split(maxsplit=1)
            if len(tokens) < 2 or tokens[0].lower() != "model":
                self._log_system(
                    "Usage: /switch model <model name or prefix>",
                )
                return

            target = tokens[1].strip().lower()
            if not target:
                self._log_system(
                    "Usage: /switch model <model name or prefix>",
                )
                return

            if not self.model_names:
                self._log_system("No modules are loaded yet.")
                return

            match_index: Optional[int] = None

            # exact match
            for i, name in enumerate(self.model_names):
                if name.lower() == target:
                    match_index = i
                    break

            # prefix match
            if match_index is None:
                for i, name in enumerate(self.model_names):
                    if name.lower().startswith(target):
                        match_index = i
                        break

            # substring match
            if match_index is None:
                for i, name in enumerate(self.model_names):
                    if target in name.lower():
                        match_index = i
                        break

            if match_index is None:
                self._log_system(
                    f"Module '{escape(target)}' not found. "
                    "Use ctrl+t and the left list to inspect available modules.",
                )
                return

            list_view = self.query_one("#model-list", ListView)
            list_view.index = match_index
            self.active_model = self.model_names[match_index]
            # update system prompt for new module but keep same chat
            if self.active_model:
                self._ensure_ares_system_prompt(self.active_model)
            self._log_system(
                f"Switched active module to [white]{self.active_model}[/].",
            )
            self._update_status_bar()
            self._save_state()
            return

        # clear chat only
        if cmd in ("clear", "cls"):
            self.action_clear_chat()
            return

        # graceful exit
        if cmd in ("bye", "exit", "quit", "terminate"):
            self._log_system("Shutting down ARES session.")
            self.exit()
            return

        # reset memories
        if cmd == "reset":
            target = arg.strip().lower()
            if target in ("mem", "memory", "memories"):
                if not self.ares_memory:
                    self._log_system("ARES has no memories to reset.")
                else:
                    count = len(self.ares_memory)
                    self.ares_memory.clear()
                    self._pending_memory_delete_index = None
                    self._save_state()
                    self._log_system(
                        f"ARES wiped all {count} persistent memories.",
                    )
            else:
                self._log_system(
                    "Usage: /reset mem  or  /reset memories",
                )
            return

        # confirm / cancel pending memory deletion
        if cmd in ("yes", "y"):
            if self._pending_memory_delete_index is None:
                self._log_system("No pending memory deletion to confirm.")
            else:
                idx = self._pending_memory_delete_index
                if 0 <= idx < len(self.ares_memory):
                    forgotten = self.ares_memory.pop(idx)
                    self._log_system(
                        f"ARES has forgotten memory {idx + 1}: {escape(forgotten)}",
                    )
                    self._save_state()
                else:
                    self._log_system("Pending memory index is out of range; nothing deleted.")
                self._pending_memory_delete_index = None
            return

        if cmd in ("no", "n"):
            if self._pending_memory_delete_index is not None:
                self._log_system("Memory deletion cancelled.")
                self._pending_memory_delete_index = None
            else:
                self._log_system("No pending memory deletion to cancel.")
            return

        # delete specific memory: /delete mem 2, /delete memory 2, /forget 2
        if cmd in ("delete", "forget"):
            tokens = arg.split()
            if not tokens:
                self._log_system(
                    "Usage: /delete mem <index>  or  /delete memory <index>  or  /forget <index>",
                )
                return

            # figure out index
            if cmd == "delete" and tokens[0].lower() in ("mem", "memory"):
                if len(tokens) < 2:
                    self._log_system(
                        "Usage: /delete mem <index>  or  /delete memory <index>",
                    )
                    return
                index_str = tokens[1]
            else:
                # /forget 2  or  /delete 2
                index_str = tokens[0]

            try:
                idx_1 = int(index_str)
                idx = idx_1 - 1
            except ValueError:
                self._log_system("Memory index must be a number, e.g. /forget 2")
                return

            if not self.ares_memory:
                self._log_system("ARES has no persistent memories.")
                return

            if idx < 0 or idx >= len(self.ares_memory):
                self._log_system(
                    f"Memory index {idx_1} is out of range. "
                    f"Use /memories to see valid indices.",
                )
                return

            mem_text = self.ares_memory[idx]
            self._pending_memory_delete_index = idx
            self._log_system(
                f"About to forget memory {idx_1}: {escape(mem_text)}\n"
                "Are you sure? Type /yes to confirm or /no to cancel.",
            )
            return

        # existing commands -----------------------------------------------

        if cmd == "system":
            if not arg:
                self._log_system("Usage: /system <system prompt text>")
                return
            # extra system instructions appended to conversation
            self.conversation_messages.append({"role": "system", "content": arg})
            self._log_system(
                "Additional system instructions recorded for current session.",
            )
            return

        if cmd in ("remember", "mem", "memory", "rem"):
            if cmd in ("remember", "rem"):
                if not arg:
                    self._log_system("Usage: /remember <fact you want ARES to persist>")
                    return
                self.ares_memory.append(arg)
                self._save_state()
                self._log_system(f"ARES stored this in long-term memory: {escape(arg)}")
            else:
                if not self.ares_memory:
                    self._log_system("ARES has no persistent memories yet.")
                else:
                    formatted = "\n".join(
                        f"{idx+1}. {m}" for idx, m in enumerate(self.ares_memory)
                    )
                    self._log_system("ARES long-term memory:\n" + escape(formatted))
            return

        if cmd == "memories":
            if not self.ares_memory:
                self._log_system("ARES has no persistent memories yet.")
            else:
                formatted = "\n".join(
                    f"{idx+1}. {m}" for idx, m in enumerate(self.ares_memory)
                )
                self._log_system("ARES long-term memory:\n" + escape(formatted))
            return

        # unknown command
        self._log_system(f"[yellow]Unknown command[/]: /{escape(cmd)}")


if __name__ == "__main__":
    app = TronChatApp()
    app.run()
