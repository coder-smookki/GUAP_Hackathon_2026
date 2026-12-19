"""Loading of the organizer module folders with split and channel-scheme guards.

Every module folder (01_Visual_Audio, 02_Analytics, 03_Archive_Synthesis) is
opened through :class:`ModuleData`. Test rows can be read only after
:meth:`ModuleData.unlock_test` has been called by the final-run guard, so the
default validation mode can never touch test signals.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

FS = 125
SCHEME_1020 = ("Fz", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Oz")
SCHEME_HBN = ("E11", "E24", "E124", "E36", "E104", "E52", "E92", "E70", "E83", "E75")
TABLE_SCHEME = {"art": SCHEME_1020, "history": SCHEME_1020, "archive": SCHEME_1020, "states": SCHEME_HBN}
TABLE_KEY = {"art": "record_id", "history": "query_id", "archive": "id", "states": "window_id"}


class TestLockedError(RuntimeError):
    """Raised when a test signal is requested outside an unlocked final run."""


class ModuleData:
    """Read-only access to one organizer module folder."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        if not (self.root / "data").is_dir():
            raise FileNotFoundError(f"no data folder in {self.root}")
        self._test_unlocked = False
        self.test_reads: list[str] = []
        self._test_cache: dict[str, set[str]] = {}

    def unlock_test(self) -> None:
        """Allow reading test signals; called only by the final-run guard."""
        self._test_unlocked = True

    def lock_test(self) -> None:
        """Forbid reading test signals again; called by the final-run guard on exit."""
        self._test_unlocked = False

    def rows(self, table: str) -> list[dict]:
        """Return all rows of ``<table>.csv`` as dictionaries."""
        with open(self.root / f"{table}.csv", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def split_rows(self, table: str, split: str) -> list[dict]:
        """Return rows of one split; test rows require an unlocked final run."""
        if split == "test" and not self._test_unlocked:
            raise TestLockedError(f"{table}: test split requested in validation mode")
        return [r for r in self.rows(table) if r["split"] == split]

    def test_ids(self, table: str) -> set[str]:
        """Return the identifiers of test rows (metadata only, no signal access)."""
        if table not in self._test_cache:
            self._test_cache[table] = {r[TABLE_KEY[table]] for r in self.rows(table) if r["split"] == "test"}
        return self._test_cache[table]

    def load(self, table: str, key: str) -> np.ndarray:
        """Load one signal ``x`` (channels x samples, float32) and verify its scheme."""
        if len(key) != 12 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError(f"bad key {key!r}")
        if key in self.test_ids(table):
            if not self._test_unlocked:
                raise TestLockedError(f"{table}/{key} is a test signal")
            self.test_reads.append(f"{table}/{key}")
        with np.load(self.root / "data" / f"{key}.npz", allow_pickle=False) as d:
            x = d["x"]
            ok = (int(d["fs"]) == FS and str(d["units"]) == "uV" and x.dtype == np.float32
                  and tuple(d["channels"].tolist()) == TABLE_SCHEME[table] and np.isfinite(x).all())
            if not ok:
                raise ValueError(f"{table}/{key}: unexpected fs, units, dtype, channels or non-finite values")
            return x

    def load_many(self, table: str, keys) -> np.ndarray:
        """Stack several signals of equal shape."""
        return np.stack([self.load(table, k) for k in keys])

    def channels(self, table: str) -> tuple[str, ...]:
        """Return the channel order of a table."""
        return TABLE_SCHEME[table]

    def sha256(self, name: str) -> str:
        """Return the SHA256 of a file inside the module folder."""
        return hashlib.sha256((self.root / name).read_bytes()).hexdigest()
