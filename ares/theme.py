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
SURFACE = "#0c1218"  # the User's block: one step raised from BG, cool like the User colour

SURFACE_ARES = "#1f0d10"  # ARES's reply panel: one step raised from BG, warm
VIOLET = "#b48cff"  # UPLINK: everything that came from outside the machine (never near USER)
STEP_RED = "#dc4b42"  # machinery labels; FRAME_FOCUS is under 4.5:1 contrast as text

PALETTE = {BG, FRAME, FRAME_FOCUS, RED, HOT, BODY, MUTED, USER, PERMANENCE, AMBER, SURFACE,
           SURFACE_ARES, VIOLET, STEP_RED}

# Everything Textual colours by itself (links, tables, quote bars) comes from this theme.
ARES_THEME = Theme(
    name="ares", primary=RED, secondary=FRAME_FOCUS, accent=RED, foreground=BODY,
    background=BG, surface=BG, panel=BG, warning=AMBER, error=RED, success=BODY, dark=True,
)

ACTIVITY_GLYPHS = "◢◣◤◥"
# Version 1's word art, verbatim, with its side labels (None: no label on that row).
WORD_ART = (
    (" ░▒▓████▓▒░░▒▓▓▒░    ░▒▓▓▒░░▒▓▓▒░ ", None),
    ("░▒▓▓▒░░▒▓█▒░▒▓▓▒░    ░▒▓▓▒░░▒▓▓▒░", "ARES CORE"),
    ("░▒█▓▒░     ░▒▓▓▒░    ░▒▓▓▒░░▒▓▓▒░", "online"),
    ("░▒█▓▒░░▒▓▓▒░▒▓▓▒░    ░▒▓▓▒░░▒▓▓▒░", "local grid"),
    (" ░▒▓████▓▒░░▒▓██████▓▒░▒▓████▓▒░", None),
)
WORD_ART_WIDTH = max(len(art) for art, _ in WORD_ART)
WORD_ART_LABELLED_WIDTH = WORD_ART_WIDTH + 4 + max(len(label or "") for _, label in WORD_ART)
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
    colour = VIOLET if label == "UPLINK" else STEP_RED
    return Text.assemble((label, colour), (" ▸ ", MUTED), (visible(target), MUTED))


def outcome_entry(label: str, detail: str = "") -> Text:
    return Text.assemble((label, STEP_RED), ("  " + visible(detail) if detail else "", MUTED))


def failed_entry(label: str, detail: str = "") -> Text:
    return Text.assemble(("✕ " + label, f"bold {AMBER}"),
                         ("  " + visible(detail) if detail else "", MUTED))


def backup_entry(detail: str) -> Text:
    return Text.assemble(("▲ BACKUP", f"bold {AMBER}"), ("  " + visible(detail), AMBER))


def compact_entry(before: int, after: int, seconds: float, summary: str) -> Text:
    return Text.assemble(
        ("◇ COMPACTED", f"bold {PERMANENCE}"),
        (f"  about {before / 1000:.1f}k → {after / 1000:.1f}k tokens · {seconds:.0f} s · "
         "summary written by the module; check it\n", MUTED),
        (visible(summary), BODY))


def boot_entry(stage: str, detail: str) -> Text:
    return Text.assemble((f"{stage:<9}", STEP_RED), (visible(detail), MUTED))


def word_art(labels: bool) -> Text:
    text = Text()
    for i, (art, label) in enumerate(WORD_ART):
        text.append(("\n" if i else "") + art, style=FRAME)
        if labels and label:
            text.append(" " * (WORD_ART_WIDTH - len(art) + 4) + label, style=HOT)
    return text


def derez_frame(plain: str, glyph: str) -> Text:
    return Text("".join(c if c.isspace() else glyph for c in plain), style=FRAME)


def permanence_entry(text: str) -> Text:
    return Text.assemble(("◇ ", PERMANENCE), (visible(text), PERMANENCE))


def trace_text(note: str, body: Text) -> Text:
    """`note` says what the pane holds (or why nothing reasons); `body` is this turn's trace."""
    return Text.assemble(("⋯ TRACE", f"bold {RED}"), ("  " + note + "\n", MUTED), body)


def trace_reasoning(text: str) -> Text:
    return Text(visible(text), style=MUTED)


def trace_step(label: str, target: str) -> Text:
    colour = VIOLET if label == "UPLINK" else STEP_RED
    return Text.assemble(("\n▸ ", colour), (label, f"bold {colour}"), " ",
                         (visible(target), BODY))


def trace_outcome(outcome: str) -> Text:
    return Text(f" · {outcome}", style=MUTED if outcome == "ok" else AMBER)


def context_meter(used: int, total: int, masking: bool) -> Text:
    """Its own segment; the bar's colour is the level, amber once masking starts."""
    cells = 12
    share = used / total if total else 0.0
    filled = min(cells, round(cells * share))
    colour = AMBER if masking else HOT if share > 0.5 else BODY
    gauge = Text.assemble(
        ("CONTEXT ", f"bold {RED}"), ("█" * filled, colour), ("░" * (cells - filled), FRAME),
        (f" {share:.0%}", f"bold {colour}"), (f"  {used / 1000:.1f}k/{total / 1000:.1f}k", BODY))
    if masking:
        gauge.append("  /compact frees room", style=AMBER)
    return gauge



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
    line = Text.assemble(("ARES MODULE:", f"bold {HOT}"), " ", (module, f"bold {BODY}"))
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
.section-title {{ color: {HOT}; text-style: bold; }}
#help-text {{ color: {MUTED}; margin-top: 1; }}
#identity {{ height: 1; }}
#activity {{ height: 1; margin-bottom: 1; }}
#chat-row {{ height: 1fr; }}
#chat-log, #trace-log {{
    border: solid {FRAME};
    border-title-color: {RED};
    padding: 0 1;
}}
/* Scrollbars everywhere: one column, dim, never brighter than the frame. */
* {{
    scrollbar-size-vertical: 1;
    scrollbar-size-horizontal: 1;
    scrollbar-color: {FRAME} 70%;
    scrollbar-color-hover: {FRAME};
    scrollbar-color-active: {FRAME_FOCUS};
    scrollbar-background: {BG};
    scrollbar-background-hover: {BG};
    scrollbar-background-active: {BG};
    scrollbar-corner-color: {BG};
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
#prompt-input.-receiving {{ border: solid {HOT}; }}
Input > .input--placeholder, Input > .input--suggestion {{ color: {MUTED}; }}
Input > .input--cursor {{ background: {BODY}; color: {BG}; }}
Input > .input--selection {{ background: {FRAME}; color: {PERMANENCE}; }}
.user-entry {{
    margin-top: 1;
    border-left: outer {USER};
    background: {SURFACE};
    padding: 0 1;
}}
/* Machinery sits deeper than the reply, behind a thin gutter; web steps in violet. */
.step {{ margin-left: 4; border-left: solid {FRAME}; padding-left: 1; }}
.step.uplink {{ border-left: solid {VIOLET}; }}
.step.stats {{ border-left: none; padding-left: 2; color: {MUTED}; }}
.reply {{ height: auto; }}
.reply-label {{ height: 1; }}
.reply-body {{
    height: auto;
    margin-left: 2;
    border-left: outer {RED};
    background: {SURFACE_ARES};
    padding: 0 1;
}}
.write-head {{ height: 1; background: {SURFACE_ARES}; }}
ReplyMarkdown {{
    width: 1fr;
    height: auto;
    margin: 0;
    padding: 0;
    background: {SURFACE_ARES};
    color: {BODY};
}}
ReplyMarkdown, ReplyMarkdown * {{
    link-color: {VIOLET};
    link-background: {SURFACE_ARES};
    link-style: underline;
    link-color-hover: {VIOLET};
    link-background-hover: {SURFACE_ARES};
    link-style-hover: bold underline;
}}
ReplyMarkdown > * {{ margin: 0; }}
ReplyMarkdown MarkdownParagraph, ReplyMarkdown MarkdownBulletList,
ReplyMarkdown MarkdownOrderedList {{ margin: 0; color: {BODY}; }}
ReplyMarkdown MarkdownH1, ReplyMarkdown MarkdownH2, ReplyMarkdown MarkdownH3,
ReplyMarkdown MarkdownH4, ReplyMarkdown MarkdownH5, ReplyMarkdown MarkdownH6 {{
    color: {RED};
    background: {SURFACE_ARES};
    text-style: bold;
    content-align: left middle;
    border: none;
    margin: 0;
    padding: 0;
}}
ReplyMarkdown MarkdownFence {{
    background: {SURFACE_ARES};
    color: {BODY};
    border: solid {FRAME};
    margin: 0;
}}
ReplyMarkdown MarkdownFence > Label {{ padding: 0 1; }}
ReplyMarkdown MarkdownFence {{
    scrollbar-color: {FRAME} 50%;
    scrollbar-background: {SURFACE_ARES};
    scrollbar-background-hover: {SURFACE_ARES};
    scrollbar-background-active: {SURFACE_ARES};
}}
ReplyMarkdown MarkdownBullet {{ color: {RED}; }}
ReplyMarkdown MarkdownBlockQuote {{
    background: {SURFACE_ARES};
    color: {MUTED};
    border-left: outer {FRAME};
    margin: 0;
}}
ReplyMarkdown MarkdownTable {{ background: {SURFACE_ARES}; color: {BODY}; }}
ReplyMarkdown MarkdownHorizontalRule {{ color: {FRAME}; }}
/* Inline code is coloured: Textual drops the background of inline spans. */
ReplyMarkdown .code_inline {{ color: {RED}; }}
ReplyMarkdown .em {{ text-style: italic; }}
ReplyMarkdown .strong {{ color: {HOT}; text-style: bold; }}
Collapsible {{
    background: {BG};
    border: none;
    padding: 0;
    margin: 0;
    height: auto;
}}
Collapsible.step {{ margin-left: 4; border-left: solid {FRAME}; padding-left: 1; }}
Collapsible.step.uplink {{ border-left: solid {VIOLET}; }}
Collapsible.uplink CollapsibleTitle {{ color: {VIOLET}; }}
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
