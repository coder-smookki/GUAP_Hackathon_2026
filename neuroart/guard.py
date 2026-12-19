"""Final-run guard, run manifests and environment records.

A final run is the only place where test signals may be read. The guard
refuses to start when any declared output already exists or the task already
has a manifest, unlocks test access for the given module folders, and on exit
writes a manifest with output hashes, the list of test signals read, code and
package versions. Every attempt, successful or not, is appended to
``test_access.jsonl`` in the output root.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

from .data import ModuleData

PACKAGES = ("numpy", "scipy", "sklearn", "matplotlib", "joblib", "PIL", "imageio_ffmpeg")


def now_msk() -> str:
    """Current time in Europe/Moscow as ISO text."""
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=3))).isoformat(timespec="seconds")


def code_version() -> str:
    """Git commit of the package source plus a dirty flag, or 'unknown'."""
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "neuroart"], capture_output=True, text=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment() -> dict:
    """Python, platform and package versions of the running process."""
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "code": code_version()}
    for name in PACKAGES:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[name] = "missing"
    return out


def sha256(path: Path) -> str:
    """SHA256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    """Write JSON with UTF-8 and indentation, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


class FinalRun:
    """Context manager for the single final build of one task."""

    def __init__(self, out_root: Path, task: str, modules: list[ModuleData], outputs: list[Path], seed=None):
        self.out_root = Path(out_root).resolve()
        self.task = task
        self.modules = modules
        self.outputs = [Path(p).resolve() for p in outputs]
        self.seed = seed
        self.manifest = self.out_root / "manifests" / f"{task}.json"
        self.started = None

    def __enter__(self):
        existing = [str(p) for p in self.outputs if p.exists()]
        if self.manifest.exists() or existing:
            raise FileExistsError(f"final run of {self.task} already done or outputs exist: {existing or self.manifest}")
        for p in self.outputs:
            p.parent.mkdir(parents=True, exist_ok=True)
        self.started = now_msk()
        for m in self.modules:
            m.unlock_test()
        return self

    def __exit__(self, exc_type, exc, tb):
        for m in self.modules:
            m.lock_test()
        reads = sorted({r for m in self.modules for r in m.test_reads})
        record = {"task": self.task, "started": self.started, "finished": now_msk(), "ok": exc_type is None,
                  "error": repr(exc) if exc else None, "test_signals_read": len(reads), "seed": self.seed,
                  "environment": environment()}
        self.out_root.mkdir(parents=True, exist_ok=True)
        with open(self.out_root / "test_access.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if exc_type is None:
            missing = [str(p) for p in self.outputs if not p.exists()]
            if missing:
                raise FileNotFoundError(f"declared outputs not written: {missing}")
            record["test_signal_ids"] = reads
            record["outputs"] = {str(p): sha256(p) for p in self.outputs}
            write_json(self.manifest, record)
        return False
