"""The screen that asks before anything changes the machine."""
from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from . import theme
from .permissions import Approval, ApprovalRequest

INPUT_LOCK_SECONDS = 0.7


class ApprovalScreen(ModalScreen[Approval]):
    BINDINGS = [Binding("escape", "halt", "Deny and stop")]

    def __init__(self, request: ApprovalRequest) -> None:
        super().__init__()
        self.request = request

    def _choices(self) -> str:
        always = " · /always to allow this exact action for this session" if self.request.allow_always else ""
        return (f"Type /yes to allow once{always} · /no [reason] to deny and let ARES continue. "
                "Esc = deny and stop.")

    def compose(self) -> ComposeResult:
        request = self.request
        with Vertical(id="approval"):
            yield Static(Text(f"PERMISSION NEEDED: {request.action}", style=f"bold {theme.AMBER}"))
            if request.warning:
                yield Static(Text(request.warning, style=f"bold {theme.AMBER}"))
            yield Static(Text(theme.visible(request.target), style=theme.BODY), id="approval-target")
            if request.cwd:
                yield Static(Text(f"in {theme.visible(request.cwd)}", style=theme.MUTED))
            if request.diff:
                with VerticalScroll(id="approval-diff"):
                    yield Static(theme.diff_text(request.diff))
            yield Static(Text(self._choices(), style=theme.MUTED), id="approval-choices")
            yield Input(id="approval-input", disabled=True)
            yield Static(id="approval-feedback")

    def on_mount(self) -> None:
        self.query_one("#approval", Vertical).border_title = Content("USER AUTHORIZATION")
        # Keys already in flight when the screen appears must not answer it.
        self.set_timer(INPUT_LOCK_SECONDS, self._unlock)

    def _unlock(self) -> None:
        field = self.query_one("#approval-input", Input)
        field.disabled = False
        field.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        text = event.value.strip()
        if text == "/yes":
            self.dismiss(Approval("yes"))
        elif text == "/always" and self.request.allow_always:
            self.dismiss(Approval("always"))
        elif text == "/no" or text.startswith("/no "):
            self.dismiss(Approval("no", text[3:].strip()))
        else:
            event.input.value = ""
            options = "/yes, /always or /no" if self.request.allow_always else "/yes or /no"
            self.query_one("#approval-feedback", Static).update(
                Text(f"Type {options}.", style=theme.AMBER))

    def action_halt(self) -> None:
        self.dismiss(Approval("halt"))
