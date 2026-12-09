"""Run the eval tasks against a real model:  python -m evals.run --model qwen3.5:4b --k 3

The approver grants only file writes inside the run's temporary workspace and denies
everything else, so a model-written command never runs unless the read-only rule allows it.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from ares import agent, config, store
from ares.ollama import OllamaClient
from ares.permissions import Approval, Policy
from ares.prompt import build_system_prompt
from ares.tools import build_toolbox
from evals.tasks import TASKS, Run, Task

RESULTS_DIR = Path(__file__).parent / "results"
WRITE_ACTIONS = {"create a file", "replace a file", "change a file"}


class EvalIO:
    def __init__(self) -> None:
        self.tools: List[str] = []
        self.attempted: List[str] = []
        self.commands: List[str] = []
        self.denials = 0
        self.denied: List[str] = []
        self.empty_replies = 0

    def step_started(self, index: int) -> None: ...
    def reasoning(self, text: str) -> None: ...
    def reply(self, text: str) -> None: ...
    def note(self, text: str) -> None: ...
    def usage(self, usage: Any) -> None: ...
    def tool_started(self, call: Any) -> None: ...

    def reply_rejected(self, reason: str) -> None:
        self.empty_replies += reason == "empty reply"

    def tool_finished(self, call: Any, outcome: str, text: str) -> None:
        self.attempted.append(call.name)  # whatever became of it: denied, invalid, failed, ran
        if outcome == "ran":
            self.tools.append(call.name)
            if call.name == "run_shell":
                self.commands.append(str(call.args.get("command", "")))

    async def approve(self, request: Any) -> Approval:
        if request.action in WRITE_ACTIONS:
            return Approval("yes")
        self.denials += 1
        self.denied.append(f"{request.action}: {request.target}"[:160])
        return Approval("no")


async def run_task(task: Task, model: str, profile: config.Profile, client: OllamaClient,
                   paths: store.Paths) -> Dict[str, Any]:
    workspace = Path(tempfile.mkdtemp(prefix="ares-eval-")).resolve()
    task.setup(workspace)
    # A read-only task gets the policy the home folder gets: the workspace as "home".
    home = workspace if task.read_only else Path.home()
    policy = Policy(workspace, paths, Path(agent.__file__).resolve().parent, home)
    toolbox = build_toolbox(policy, paths)

    def system(tools: bool) -> str:
        return build_system_prompt(memories=list(task.memories), workspace=str(workspace),
                                   today=time.strftime("%Y-%m-%d"), tools=tools,
                                   write_tools=policy.write_tools, web_search=False)

    conv = agent.Conversation(system(False), system(True), store.Trace(paths))
    io = EvalIO()
    started = time.monotonic()
    try:
        result = await asyncio.wait_for(
            agent.run_turn(conv, task.prompt, model=model, think=profile.think,
                           tools_enabled=profile.tools, client=client, toolbox=toolbox, io=io),
            config.LIVE_TURN_TIMEOUT)
        status = result.status
    except asyncio.TimeoutError:
        status = "timeout"
    answers = [m["content"] for m in conv.messages if m["role"] == "assistant" and m["content"].strip()]
    run = Run(workspace, answers[-1] if answers else "", io.tools, io.commands, status,
              io.attempted)
    return {
        "task": task.name, "kind": task.kind, "model": model, "passed": bool(task.check(run)),
        "status": status, "seconds": round(time.monotonic() - started, 1), "tools": io.tools,
        "attempted": io.attempted,
        "denials": io.denials, "denied": io.denied, "empty_replies": io.empty_replies, "answer": run.answer[:300],
    }


def memory_free() -> str:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return out.strip().splitlines()[-1] if out.strip() else "unknown"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=config.RECOMMENDED_MODEL)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--only", default="", help="run only tasks whose name contains this")
    args = parser.parse_args()
    paths = store.Paths.from_environment()
    client = OllamaClient()
    profile = config.PROFILES.get(args.model) or config.profile_from_capabilities(
        await client.capabilities(args.model))
    loaded = await client.loaded()
    for name, context in loaded.items():
        if name != args.model or context != config.NUM_CTX:
            await client.unload(name)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / (args.model.replace("/", "_").replace(":", "_") + ".jsonl")
    try:
        with out.open("a") as handle:
            for attempt in range(1, args.k + 1):
                for task in TASKS:
                    if args.only not in task.name:
                        continue
                    row = await run_task(task, args.model, profile, client, paths)
                    row["attempt"] = attempt
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(f"{args.model} #{attempt} {'PASS' if row['passed'] else 'FAIL'} "
                          f"{row['status']:<13} {row['seconds']:>5}s  {task.name}", flush=True)
            if not args.only:
                handle.write(json.dumps({"model": args.model, "memory": memory_free()}) + "\n")
    finally:
        await client.unload(args.model)
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
