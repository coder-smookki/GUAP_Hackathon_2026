"""Command-line entry point: ``python -m neuroart <task> --module-dir DIR --out DIR [--final]``.

Tasks: m1 (1.1 and 1.2), m21, m22, m31, m32, dream, check, all. Validation mode
is the default and never reads test signals. ``--final`` performs the single
guarded build of the submission files for that task and always uses the
submitted default methods. ``--method`` selects an experimental method in
validation mode for tasks that offer several; ``check --ready`` turns a missing
or unfilled report into an error before hand-in.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
from pathlib import Path

from .guard import environment, now_msk, write_json

TASKS = {"m1": "m1_av", "m21": "m21_states", "m22": "m22_forecast", "m31": "m31_archive",
         "m32": "m32_synth", "dream": "dream"}
MODULE_OF = {"m1": "m1", "m21": "m2", "m22": "m2", "m31": "m3", "m32": "m3", "dream": "m3"}


def run_task(task: str, module_dir: Path, out: Path, final: bool, method: str | None = None) -> dict:
    """Run one task in validation or final mode and store its summary."""
    mod = importlib.import_module(f"neuroart.{TASKS[task]}")
    started = now_msk()
    if final:
        if method is not None:
            raise ValueError("--method is available only in validation mode; final runs use the submitted methods")
        result = mod.final(module_dir, out)
    elif method is None:
        result = mod.validate(module_dir, out)
    elif "method" in inspect.signature(mod.validate).parameters:
        result = mod.validate(module_dir, out, method=method)
    else:
        raise ValueError(f"task {task} has no selectable methods")
    summary = {"task": task, "mode": "final" if final else "validation", "method": method, "started": started,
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
    p.add_argument("--method", help="experimental method for a single task in validation mode")
    p.add_argument("--ready", action="store_true", help="check: require a filled report before hand-in")
    a = p.parse_args(argv)
    if a.method is not None and (a.final or a.task in ("check", "all")):
        p.error("--method needs a single task in validation mode")
    out = a.out.expanduser().resolve()
    if a.task == "check":
        from .check import check_submission
        if a.ready and "ready" not in inspect.signature(check_submission).parameters:
            p.error("this checker has no readiness mode")
        report = check_submission(out, a.m1, a.m2, a.m3, ready=True) if a.ready else check_submission(out, a.m1, a.m2, a.m3)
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
    s = run_task(a.task, a.module_dir.expanduser().resolve(), out, a.final, a.method)
    print(json.dumps(s["result"], ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
