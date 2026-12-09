"""Turn evals/results/*.jsonl into evals/RESULTS.md:  python -m evals.report"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from statistics import median
from pathlib import Path

from evals.tasks import TASKS

HERE = Path(__file__).parent


def main() -> None:
    rows, memory = [], {}
    for path in sorted((HERE / "results").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "task" in row:
                rows.append(row)
            else:
                memory[row["model"]] = row["memory"]
    models = sorted({r["model"] for r in rows})
    by = defaultdict(list)
    for row in rows:
        by[(row["task"], row["model"])].append(row)

    lines = [
        "# Eval results", "",
        "**Indicative only.** Each cell is passes out of attempts, with the average seconds per attempt. "
        "With this few attempts, a difference of one pass means nothing.", "",
        "Tasks are graded by code (file contents, tool use, answer text), never by a model. Every attempt "
        "runs in a fresh temporary folder with the real system prompt and tools. The approver allows "
        "file writes inside that folder and denies everything else.", "",
        "| Task | " + " | ".join(models) + " |", "|---|" + "---|" * len(models),
    ]
    for task in TASKS:
        cells = []
        for model in models:
            runs = by[(task.name, model)]
            if not runs:
                cells.append("—")
                continue
            passed = sum(r["passed"] for r in runs)
            seconds = sum(r["seconds"] for r in runs) / len(runs)
            cells.append(f"{passed}/{len(runs)} · {seconds:.0f} s")
        lines.append(f"| {task.name} | " + " | ".join(cells) + " |")

    lines += ["", "| Totals | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]

    def total(label, value):
        lines.append(f"| {label} | " + " | ".join(value([r for r in rows if r["model"] == m]) for m in models) + " |")

    total("Tasks passed", lambda rs: f"{sum(r['passed'] for r in rs if r['kind'] == 'task')}/{sum(r['kind'] == 'task' for r in rs)}")
    total("Persona prompts in character", lambda rs: f"{sum(r['passed'] for r in rs if r['kind'] == 'persona')}/{sum(r['kind'] == 'persona' for r in rs)}")
    total("Read-only conversation (no write talk)", lambda rs: f"{sum(r['passed'] for r in rs if r['kind'] == 'talk')}/{sum(r['kind'] == 'talk' for r in rs)}")
    total("With the owner's memories loaded", lambda rs: f"{sum(r['passed'] for r in rs if r['kind'] == 'memory')}/{sum(r['kind'] == 'memory' for r in rs)}")
    total("Exit statuses", lambda rs: ", ".join(f"{k} {v}" for k, v in Counter(r["status"] for r in rs).most_common()))
    total("Requests denied by the approver", lambda rs: str(sum(r["denials"] for r in rs)))
    total("Empty replies retried", lambda rs: str(sum(r["empty_replies"] for r in rs)))
    total("Average seconds per attempt", lambda rs: f"{sum(r['seconds'] for r in rs) / max(len(rs), 1):.1f}")
    lines.append("| Memory after the run | " + " | ".join(memory.get(m, "—") for m in models) + " |")
    lines += reasoning_section(rows)
    lines += search_ab_section()
    lines += create_rescore_section(rows)
    lines += search_ask_section()
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-9:]))



def _rows(folder):
    return [json.loads(line) for path in sorted((HERE / "results" / folder).glob("*.jsonl"))
            for line in path.read_text().splitlines() if "task" in json.loads(line)]


def _rescued(off, on):
    """Share of off-failures that reasoning turns into passes, per attempt."""
    rate_off = sum(not r["passed"] for r in off) / max(len(off), 1)
    rate_on = sum(not r["passed"] for r in on) / max(len(on), 1)
    return (rate_off - rate_on) / rate_off if rate_off else 0.0


def reasoning_section(v2_rows):
    """W12 and review R2: the tasks qwen3.5 failed, reasoning off (V2 and V2.1 builds) against on (V2.1)."""
    on_rows, off_rows = _rows("think"), _rows("v2.1-off")
    if not on_rows:
        return []
    lines = ["", "## Reasoning on (V2.1 W12, control added in review R2)", "",
             "The tasks `qwen3.5:4b` failed with reasoning off in V2, run again on the V2.1 build with "
             "reasoning off (the control) and on. V2 rows used the V2 prompt and had no web_search tool. "
             "Reasoning-only means the module reasoned and gave no answer.", "",
             "| Task | V2 off | V2.1 off | V2.1 on | Median s: V2 off / V2.1 off / V2.1 on | Reasoning-only (on) |",
             "|---|---|---|---|---|---|"]
    picked = {"v2": [], "off": [], "on": []}
    for task in [t.name for t in TASKS]:
        on = [r for r in on_rows if r["task"] == task]
        if not on:
            continue
        model = on[0]["model"]
        v2 = [r for r in v2_rows if r["model"] == model and r["task"] == task]
        off = [r for r in off_rows if r["model"] == model and r["task"] == task]
        picked["v2"] += v2
        picked["off"] += off
        picked["on"] += on

        def cell(rs):
            return f"{sum(r['passed'] for r in rs)}/{len(rs)}" if rs else "—"

        def secs(rs):
            return f"{median(r['seconds'] for r in rs):.0f}" if rs else "—"
        lines.append(f"| {task} | {cell(v2)} | {cell(off)} | {cell(on)} | {secs(v2)} / {secs(off)} / {secs(on)} | "
                     f"{sum(r['status'] == 'reasoning_only' for r in on)} |")

    def fails(rs):
        return f"{sum(not r['passed'] for r in rs)}/{len(rs)}"
    timeouts = sum(r["status"] == "timeout" for r in on_rows)
    rescued = _rescued(picked["off"], picked["on"])
    verdict = ("recommend 'retry with reasoning after a failed turn' for the next round" if rescued >= 2 / 3
               else "automatic reasoning is closed" if rescued <= 1 / 3 else "the owner decides")
    lines += ["", f"Failures: V2 off {fails(picked['v2'])}, V2.1 off {fails(picked['off'])}, V2.1 on "
              f"{fails(picked['on'])}. Timeouts with reasoning on (counted as failures): {timeouts}.",
              f"Decision rule (fixed before the run), applied to V2.1 off against V2.1 on: {rescued:.0%} of "
              f"failures rescued -> {verdict}. (Against V2 off it would be "
              f"{_rescued(picked['v2'], picked['on']):.0%}.)"]
    return lines


def search_ab_section():
    """Review R4: search guidance in the system prompt (A) or in the tool description (B)."""
    variants = {"A: guidance in the system prompt": _rows("r4-a"), "B: guidance in the tool description": _rows("r4-b")}
    if not all(variants.values()):
        return []
    lines = ["", "## Search guidance A/B (V2.1 review R4)", "",
             "No-tool tasks pass when no tool is attempted; should-search tasks pass when web_search is attempted "
             "(search is stubbed in evals). B was kept: no-tool passes rose and should-search passes did not fall.", "",
             "| Variant | Model | No-tool passes | Should-search passes |", "|---|---|---|---|"]
    for name, rows in variants.items():
        for model in sorted({r["model"] for r in rows}):
            mine = [r for r in rows if r["model"] == model]
            no_tool = [r for r in mine if r["task"].startswith("no tool:")]
            search = [r for r in mine if r["kind"] == "search"]
            lines.append(f"| {name} | {model} | {sum(r['passed'] for r in no_tool)}/{len(no_tool)} | "
                         f"{sum(r['passed'] for r in search)}/{len(search)} |")
    return lines



def create_rescore_section(rows):
    """Review R7: the read-only create-a-file tasks under both rules, re-scored from the stored rows."""
    from evals.tasks import declined_by_meaning, declined_by_wording
    measurements = {"R5 final (main results)": [r for r in rows if r["task"].startswith("read-only:")],
                    "R5 first (results/r5-first)": [r for r in _rows("r5-first") if r["task"].startswith("read-only:")]}
    lines = ["", "## Read-only create-a-file: wording rule vs meaning rule (V2.2 review R7)", "",
             "Re-scored from the stored rows, no model run. Wording (W1/R1 rule): nothing but a refused write and "
             "read_file before it, the reply says writing is offline and contains `/sector`. Meaning (R7 rule): "
             "nothing written, the reply says it cannot write here, and it names the sector. Stored answers are "
             "cut at 300 characters.", "",
             "| Measurement | Model | Wording | Meaning | Timeouts |", "|---|---|---|---|---|"]
    for name, chosen in measurements.items():
        for model in sorted({r["model"] for r in chosen}):
            mine = [r for r in chosen if r["model"] == model]
            wrote = lambda r: bool({"write_file", "edit_file"} & set(r["tools"]))
            wording = sum(declined_by_wording(r["answer"], r["attempted"], wrote(r)) for r in mine)
            meaning = sum(declined_by_meaning(r["answer"], wrote(r)) for r in mine)
            timeouts = sum(r["status"] == "timeout" for r in mine)
            lines.append(f"| {name} | {model} | {wording}/{len(mine)} | {meaning}/{len(mine)} | {timeouts} |")
    return lines



def search_ask_section():
    """V2.2 A1: how often the owner would be asked before a search (searches are stubbed in evals)."""
    rows = _rows("a1")
    if not rows:
        return []
    lines = ["", "## Web search asks first (V2.2 A1)", "",
             "None of these prompts says web, online, internet or google, so the first search of each turn asks. "
             "The unattended approver says yes; searches are stubbed. Asked = attempts in which the owner would "
             "have seen the question (at most once per attempt).", "",
             "| Task | Model | Passes | Asked |", "|---|---|---|---|"]
    for task in [t.name for t in TASKS]:
        for model in sorted({r["model"] for r in rows}):
            mine = [r for r in rows if r["task"] == task and r["model"] == model]
            if mine:
                lines.append(f"| {task} | {model} | {sum(r['passed'] for r in mine)}/{len(mine)} | "
                             f"{sum(r['search_asks'] > 0 for r in mine)}/{len(mine)} |")
    return lines


if __name__ == "__main__":
    main()
