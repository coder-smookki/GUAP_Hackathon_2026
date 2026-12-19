"""The final-run guard locks test access again when it exits."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuroart.data import SCHEME_1020, ModuleData, TestLockedError
from neuroart.guard import FinalRun


def _module(root: Path) -> ModuleData:
    """Create a one-window artificial archive module with a test row."""
    (root / "data").mkdir(parents=True)
    key = "0" * 11 + "1"
    with open(root / "archive.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "role", "subject", "condition"])
        w.writerow([key, "test", "gallery", "s1", ""])
    np.savez(root / "data" / f"{key}.npz", x=np.zeros((10, 250), "f"), fs=np.int64(125), units=np.array("uV"),
             channels=np.array(SCHEME_1020))
    return ModuleData(root)


class RelockTest(unittest.TestCase):
    """Test signals are readable only inside the guarded block."""

    def test_relock_after_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = _module(Path(tmp) / "m")
            out = Path(tmp) / "out"
            target = out / "answer.txt"
            with FinalRun(out, "t", [md], [target]):
                md.load("archive", "0" * 11 + "1")
                target.write_text("x", encoding="utf-8")
            with self.assertRaises(TestLockedError):
                md.load("archive", "0" * 11 + "1")
            with self.assertRaises(TestLockedError):
                md.split_rows("archive", "test")

    def test_relock_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = _module(Path(tmp) / "m")
            out = Path(tmp) / "out"
            with self.assertRaises(RuntimeError):
                with FinalRun(out, "t", [md], [out / "answer.txt"]):
                    raise RuntimeError("stop")
            with self.assertRaises(TestLockedError):
                md.load("archive", "0" * 11 + "1")


if __name__ == "__main__":
    unittest.main()
