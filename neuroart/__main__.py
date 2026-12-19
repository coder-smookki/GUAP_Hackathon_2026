"""Command-line entry point: ``python -m neuroart <task> --module-dir DIR --out DIR [--final]``.

Tasks: m1 (1.1 and 1.2), m21, m22, m31, m32, dream, check, all. Validation mode
is the default and never reads test signals. ``--final`` performs the single
guarded build of the submission files for that task.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from .guard import environment, now_msk, write_json

TASKS = {"m1": "m1_av", "m21": "m21_states", "m22": "m22_forecast", "m31": "m31_archive",
         "m32": "m32_synth", "dream": "dream"}
MODULE_OF = {"m1": "m1", "m21": "m2", "m22": "m2", "m31": "m3", "m32": "m3", "dream": "m3"}


def run_task(task: str, module_dir: Path, out: Path, final: bool) -> dict:
    """Run one task in validation or final mode and store its summary."""
    mod = importlib.import_module(f"neuroart.{TASKS[task]}")
    started = now_msk()
    result = mod.final(module_dir, out) if final else mod.validate(module_dir, out)
    summary = {"task": task, "mode": "final" if final else "validation", "started": started,
               "finished": now_msk(), "module_dir": str(module_dir), "environment": environment(), "result": result}
    write_json(out / "summaries" / f"{task}_{summary['mode']}.json", summary)
    return summary


def main(argv=None) -> int:
    """Parse arguments and dispatch."""
    p = argparse.ArgumentParser(prog="neuroart")
    p.add_argument("task", choices=[*TASKS, "check", "all"])
    p.add_argument("--module-dir", type=Path, help="organizer module folder for single tasks")
    p.add_argument("--m1", type=Path, help="01_Visual_Audio folder (all, check)")
    p.add_argument("--m2", type=Path, help="02_Analytics folder (all, check)")
    p.add_argument("--m3", type=Path, help="03_Archive_Synthesis folder (all, check)")
    p.add_argument("--out", type=Path, required=True, help="output root outside the repository")
    p.add_argument("--final", action="store_true", help="single guarded build that reads test signals")
    a = p.parse_args(argv)
    out = a.out.expanduser().resolve()
    if a.task == "check":
        from .check import check_submission
        report = check_submission(out, a.m1, a.m2, a.m3)
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if a.task == "all":
        dirs = {"m1": a.m1, "m2": a.m2, "m3": a.m3}
        order = ["m21", "m22", "m31", "m32", "dream"] if a.final else ["m1", "m21", "m22", "m31", "m32", "dream"]
        for t in order:
            run_task(t, dirs[MODULE_OF[t]].expanduser().resolve(), out, a.final)
        return 0
    if a.module_dir is None:
        p.error("--module-dir is required for single tasks")
    s = run_task(a.task, a.module_dir.expanduser().resolve(), out, a.final)
    print(json.dumps(s["result"], ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
