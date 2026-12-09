"""Turn evals/results/*.jsonl into evals/RESULTS.md:  python -m evals.report"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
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
    total("Exit statuses", lambda rs: ", ".join(f"{k} {v}" for k, v in Counter(r["status"] for r in rs).most_common()))
    total("Requests denied by the approver", lambda rs: str(sum(r["denials"] for r in rs)))
    total("Empty replies retried", lambda rs: str(sum(r["empty_replies"] for r in rs)))
    total("Average seconds per attempt", lambda rs: f"{sum(r['seconds'] for r in rs) / max(len(rs), 1):.1f}")
    lines.append("| Memory after the run | " + " | ".join(memory.get(m, "—") for m in models) + " |")
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-9:]))


if __name__ == "__main__":
    main()
