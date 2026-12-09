"""Palette, glyphs, CSS and text builders. The only module that holds colour values."""
from __future__ import annotations

from rich.text import Text
from textual.theme import Theme

BG = "#050507"
FRAME = "#7f1d1d"
FRAME_FOCUS = "#b91c1c"
RED = "#ff3b30"
HOT = "#ff6b5b"
BODY = "#efe3dc"
MUTED = "#9ca3af"
USER = "#7dd3fc"
PERMANENCE = "#f2f7ff"
AMBER = "#facc15"

PALETTE = {BG, FRAME, FRAME_FOCUS, RED, HOT, BODY, MUTED, USER, PERMANENCE, AMBER}

# Everything Textual colours by itself (links, tables, quote bars) comes from this theme.
ARES_THEME = Theme(
    name="ares", primary=RED, secondary=FRAME_FOCUS, accent=RED, foreground=BODY,
    background=BG, surface=BG, panel=BG, warning=AMBER, error=RED, success=BODY, dark=True,
)

ACTIVITY_GLYPHS = "◢◣◤◥"
DEREZ_FRAMES = "█▓▒░"
WRITE_HEAD = "▌"


def visible(text: str) -> str:
    """Show control and bidirectional characters as escapes instead of obeying them."""
    return "".join(
        c if c.isprintable() or c in "\n\t" else f"\\u{ord(c):04x}" for c in text
    )


def user_entry(text: str) -> Text:
    return Text.assemble(("▷ USER", f"bold {USER}"), "  ", (visible(text), USER))


def system_entry(text: str) -> Text:
    return Text.assemble(("· SYSTEM", MUTED), "  ", (visible(text), MUTED))


def warning_entry(text: str) -> Text:
    return Text.assemble(("▲ SYSTEM", f"bold {AMBER}"), "  ", (visible(text), AMBER))


def muted_entry(text: str) -> Text:
    return Text(visible(text), style=MUTED)


def fault_entry(error: str, fix: str = "") -> Text:
    entry = Text.assemble((" FAULT ", f"bold {BG} on {RED}"), " ", (visible(error), BODY))
    if fix:
        entry.append("\n" + fix, style=MUTED)
    return entry


def reply_entry(text: str, *, streaming: bool) -> Text:
    entry = Text.assemble(("◢ ARES", f"bold {RED}"), "  ", (visible(text), BODY))
    if streaming:
        entry.append(WRITE_HEAD, style=HOT)
    return entry


def tool_entry(label: str, target: str) -> Text:
    return Text.assemble((label, f"bold {RED}"), (" ▸ ", MUTED), (visible(target), BODY))


def outcome_entry(label: str, detail: str = "") -> Text:
    entry = Text(label, style=f"bold {RED}")
    if detail:
        entry.append("  " + visible(detail), style=MUTED)
    return entry


def boot_entry(stage: str, detail: str) -> Text:
    return Text.assemble((f"{stage:<9}", f"bold {RED}"), (visible(detail), MUTED))


def derez_frame(plain: str, glyph: str) -> Text:
    return Text("".join(c if c.isspace() else glyph for c in plain), style=FRAME)


def permanence_entry(text: str) -> Text:
    return Text.assemble(("◇ ", PERMANENCE), (visible(text), PERMANENCE))


def trace_text(reasoning: str) -> Text:
    return Text.assemble(
        ("⋯ TRACE", f"bold {RED}"), ("  model reasoning — unverified\n", MUTED),
        (visible(reasoning), MUTED),
    )


def context_meter(used: int, total: int, hot: bool) -> Text:
    cells = 8
    filled = min(cells, round(cells * used / total)) if total else 0
    colour = HOT if hot else MUTED
    return Text.assemble(
        ("ctx ", MUTED), ("▰" * filled + "▱" * (cells - filled), colour),
        (f" {used / 1000:.1f}k/{total / 1000:.1f}k", colour),
    )


def diff_text(diff: str) -> Text:
    """A unified diff with its +a −b heading; long lines wrap, nothing is cut."""
    heading, _, body = diff.partition("\n")
    text = Text(heading + "\n", style=f"bold {AMBER}")
    for line in body.splitlines():
        style = USER if line.startswith("+") else HOT if line.startswith("-") else MUTED
        text.append(visible(line) + "\n", style=style)
    return text


def sector_part(sector: str, read_only: bool) -> Text:
    part = Text("sector " + sector, style=MUTED)
    if read_only:
        part.append(" READ-ONLY", style=f"bold {AMBER}")
    return part


def identity_line(module: str, parts: list, width: int) -> Text:
    """Module first; further parts (str or Text) are added left to right only while they fit."""
    line = Text.assemble(("◢ ARES", f"bold {RED}"), (" ─ module ", MUTED), (module, f"bold {BODY}"))
    for part in parts:
        if not part:
            continue
        piece = part if isinstance(part, Text) else Text(part, style=MUTED)
        if line.cell_len + 3 + piece.cell_len > width:
            break
        line.append(" ─ ", style=MUTED)
        line.append_text(piece)
    return line


CSS = f"""
Screen {{
    background: {BG};
    color: {BODY};
}}
#root {{ height: 100%; }}
#sidebar {{
    width: 28;
    min-width: 22;
    border: solid {FRAME};
    border-title-color: {RED};
    padding: 0 1;
}}
#main {{
    border: solid {FRAME};
    padding: 0 1;
}}
#logo {{
    height: 2;
    color: {RED};
    text-style: bold;
}}
#model-list {{
    height: 1fr;
    background: {BG};
}}
#model-list > ListItem {{ background: {BG}; color: {BODY}; }}
#model-list > ListItem.-highlight {{ background: {FRAME}; color: {PERMANENCE}; }}
#help-text {{ color: {MUTED}; margin-top: 1; }}
#identity {{ height: 1; }}
#activity {{ height: 1; margin-bottom: 1; }}
#chat-row {{ height: 1fr; }}
#chat-log, #trace-log {{
    border: solid {FRAME};
    border-title-color: {RED};
    padding: 0 1;
    scrollbar-color: {FRAME};
    scrollbar-color-hover: {FRAME_FOCUS};
    scrollbar-color-active: {RED};
    scrollbar-background: {BG};
    scrollbar-background-hover: {BG};
    scrollbar-background-active: {BG};
    scrollbar-corner-color: {BG};
    scrollbar-size-vertical: 1;
}}
#chat-log:focus, #trace-log:focus, #model-list:focus {{ border: solid {FRAME_FOCUS}; }}
#chat-log {{ height: 1fr; }}
#trace-log {{ width: 34; min-width: 26; }}
/* An anchored pane sticks to the bottom of its content, so content shorter
   than the pane would sit at the bottom edge unless it fills the pane. */
#chat-entries, #trace-text {{
    height: auto;
    min-height: 100%;
}}
#prompt-input {{
    height: 3;
    border: solid {FRAME};
    background: {BG};
    color: {BODY};
}}
#prompt-input:focus {{ border: solid {FRAME_FOCUS}; }}
Input > .input--placeholder, Input > .input--suggestion {{ color: {MUTED}; }}
Input > .input--cursor {{ background: {BODY}; color: {BG}; }}
Input > .input--selection {{ background: {FRAME}; color: {PERMANENCE}; }}
.reply {{ height: auto; }}
.reply-row {{ height: auto; }}
.reply-label {{ width: 8; }}
.write-head {{ height: 1; padding-left: 8; }}
ReplyMarkdown {{
    width: 1fr;
    height: auto;
    margin: 0;
    padding: 0;
    background: {BG};
    color: {BODY};
}}
ReplyMarkdown, ReplyMarkdown * {{
    link-color: {USER};
    link-background: {BG};
    link-style: underline;
    link-color-hover: {USER};
    link-background-hover: {BG};
    link-style-hover: bold underline;
}}
ReplyMarkdown > * {{ margin: 0; }}
ReplyMarkdown MarkdownParagraph, ReplyMarkdown MarkdownBulletList,
ReplyMarkdown MarkdownOrderedList {{ margin: 0; color: {BODY}; }}
ReplyMarkdown MarkdownH1, ReplyMarkdown MarkdownH2, ReplyMarkdown MarkdownH3,
ReplyMarkdown MarkdownH4, ReplyMarkdown MarkdownH5, ReplyMarkdown MarkdownH6 {{
    color: {RED};
    background: {BG};
    text-style: bold;
    content-align: left middle;
    border: none;
    margin: 0;
    padding: 0;
}}
ReplyMarkdown MarkdownFence {{
    background: {BG};
    color: {BODY};
    border: solid {FRAME};
    margin: 0;
}}
ReplyMarkdown MarkdownFence > Label {{ padding: 0 1; }}
ReplyMarkdown MarkdownBullet {{ color: {RED}; }}
ReplyMarkdown MarkdownBlockQuote {{
    background: {BG};
    color: {MUTED};
    border-left: outer {FRAME};
    margin: 0;
}}
ReplyMarkdown MarkdownTable {{ background: {BG}; color: {BODY}; }}
ReplyMarkdown MarkdownHorizontalRule {{ color: {FRAME}; }}
ReplyMarkdown .code_inline {{ color: {PERMANENCE}; background: {BG}; }}
ReplyMarkdown .em {{ text-style: italic; }}
ReplyMarkdown .strong {{ text-style: bold; }}
Collapsible {{
    background: {BG};
    border: none;
    padding: 0;
    margin: 0;
    height: auto;
}}
CollapsibleTitle {{ color: {MUTED}; background: {BG}; padding: 0; }}
CollapsibleTitle:hover, CollapsibleTitle:focus {{ color: {BODY}; background: {BG}; }}
Collapsible > Contents {{ padding: 0 0 0 2; height: auto; }}
ApprovalScreen {{ align: center middle; background: {BG} 60%; }}
#approval {{
    width: 80%;
    max-width: 110;
    height: auto;
    max-height: 90%;
    border: double {AMBER};
    border-title-color: {AMBER};
    border-title-style: bold;
    background: {BG};
    padding: 1 2;
}}
#approval > Static {{ height: auto; }}
#approval-body {{
    height: auto;
    scrollbar-color: {AMBER};
    scrollbar-background: {BG};
    scrollbar-size-vertical: 1;
}}
#approval-body > Static {{ height: auto; }}
#approval-target {{ margin-top: 1; }}
#approval-diff {{ margin-top: 1; }}
#approval-choices {{ margin-top: 1; }}
#approval-input {{
    border: solid {AMBER};
    background: {BG};
    color: {BODY};
    margin-top: 1;
}}
Footer {{ background: {BG}; color: {MUTED}; }}
Footer > .footer--key, FooterKey > .footer-key--key {{ color: {RED}; background: {BG}; }}
FooterKey {{ background: {BG}; color: {MUTED}; }}
"""
