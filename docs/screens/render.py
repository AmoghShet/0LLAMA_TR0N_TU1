"""Render the README screenshots against a fake Ollama:  python3 docs/screens/render.py [suffix]

Re-creates the owner's first session (a chat turn, a tool turn with a failure, a fetch with
folded output), a long Markdown reply, and voice input, at 200x62 and 100x40. Nothing leaves
the machine: the web fetch and the speech helper are fakes. Needs rsvg-convert for the PNGs.
"""
from __future__ import annotations

import asyncio
import os
import pathlib
import stat
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["ARES_HOME"] = tempfile.mkdtemp(prefix="ares-screens-")
os.environ.pop("TAVILY_API_KEY", None)

import ares.voice as voice  # noqa: E402
import ares.web as web  # noqa: E402
from tests.fake_ollama import FakeOllama, text_reply, tool_reply  # noqa: E402
from tests.helpers import idle, make_app, submit, until  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
SIZES = {"": (200, 62), "-120": (120, 40), "-narrow": (100, 40)}
PAGE = "\n".join(f"Markdown Here line {i}: render Markdown in any text box." for i in range(1, 64))
REPLY = ("Three findings.\n\n- The parser drops empty lines.\n- `port` is read as text, not a number.\n"
         "- No test covers the retry path.\n\n```python\ndef parse(line: str) -> list[int]:\n"
         "    return [int(x) for x in line.split()]\n```\n\nRun the suite before merging.")
FAKE_RX = '''#!/usr/bin/env python3
import json, sys
for db in (-48, -30, -22, -15, -26, -12, -20, -35):
    print(json.dumps({"type": "level", "db": db}), flush=True)
print(json.dumps({"type": "volatile", "text": "list the files in this"}), flush=True)
for line in sys.stdin:
    if line.strip() == "stop":
        break
print(json.dumps({"type": "done"}), flush=True)
'''


async def fake_fetch(url: str) -> str:
    return PAGE


def fake_ddgs(query: str):
    return [{"title": f"{query} — result {i}", "href": f"https://grid.example/{i}", "body": "Release notes."}
            for i in range(1, 4)]


def shoot(app, name: str, suffix: str) -> None:
    svg = OUT / f"{name}{suffix}.svg"
    app.save_screenshot(str(svg))
    subprocess.run(["rsvg-convert", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)
    svg.unlink()


async def scene(suffix: str, size, tag: str) -> None:
    fake = FakeOllama()
    fake.models = ["qwen3.5:4b", "ibm/granite4:3b-h", "lfm3:1.7b", "phi4-mini:3.8b-q4_K_M"]
    tmp = pathlib.Path(tempfile.mkdtemp()).resolve()
    (tmp / "h").mkdir()
    ws = tmp / "grid-project"
    ws.mkdir()
    (ws / "parser.py").write_text("def parse(line):\n    return line.split()\n")
    rx = tmp / "fake_rx"
    rx.write_text(FAKE_RX)
    rx.chmod(rx.stat().st_mode | stat.S_IXUSR)
    voice.HELPER = rx
    web.fetch = fake_fetch
    web.ddgs_text = fake_ddgs
    app = make_app(fake.url, tmp / "h", ws, model="ibm/granite4:3b-h")
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.6)
        shoot(app, "boot", tag)
        fake.script += [text_reply("Operational. Voice channel open. State the task.")]
        await submit(app, pilot, "Hey Ares, can you hear me?")
        await idle(app, pilot)
        fake.script += [tool_reply({"name": "read_file", "args": {"path": "notes.md"}}),
                        text_reply("notes.md does not exist in this sector. Create it?")]
        await submit(app, pilot, "add a line saying hello to notes.md")
        await idle(app, pilot)
        url = "https://raw.githubusercontent.com/adam-p/markdown-here/master/README.md"
        fake.script += [tool_reply({"name": "web_fetch", "args": {"url": url}}),
                        text_reply("Markdown Here renders Markdown inside ordinary text boxes.")]
        await submit(app, pilot, f"what is {url} about?")
        await idle(app, pilot)
        await pilot.pause(0.3)
        shoot(app, "tool-step", tag)
        fake.script += [text_reply(REPLY)]
        await submit(app, pilot, "review parser.py in detail")
        await idle(app, pilot)
        await pilot.pause(0.3)
        shoot(app, "long-reply", tag)
        fake.script += [text_reply("Three sources agree: the release is set for October.")]
        await submit(app, pilot, "/web tron ares release date")
        await idle(app, pilot)
        await pilot.pause(0.3)
        shoot(app, "search", tag)
        await pilot.press("ctrl+r")
        await until(lambda: app.prompt.value.endswith("in this"), pilot)
        await pilot.pause(0.3)
        shoot(app, "receiving", tag)
        await pilot.press("escape")
        await until(lambda: not app.listening, pilot)
    fake.close()


async def main() -> None:
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""
    for size_tag, size in SIZES.items():
        await scene(suffix, size, size_tag + suffix)


asyncio.run(main())
