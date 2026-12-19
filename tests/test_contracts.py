"""Contract tests on artificial inputs: data guard, final-run guard and submission checker.

Run with ``python -m unittest discover -s tests`` from the repository root. No
organizer data is needed; every input is generated in a temporary folder.
"""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuroart.check import Report, check_21, check_22, check_31, check_32
from neuroart.data import SCHEME_1020, SCHEME_HBN, ModuleData, TestLockedError
from neuroart.guard import FinalRun


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    """Write a CSV file with a header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _key(i: int) -> str:
    """Deterministic 12-hex identifier."""
    return f"{i:012x}"


def _npz(folder: Path, key: str, channels, n: int, rng) -> None:
    """Write one organizer-style signal file."""
    np.savez(folder / "data" / f"{key}.npz", x=rng.standard_normal((10, n)).astype("f"), fs=np.int64(125),
             units=np.array("uV"), channels=np.array(channels))


class FakeModules:
    """Builds minimal module 2 and module 3 folders with templates."""

    def __init__(self, root: Path):
        rng = np.random.default_rng(0)
        self.m2 = root / "02"
        self.m3 = root / "03"
        for m in (self.m2, self.m3):
            (m / "data").mkdir(parents=True)
            (m / "templates").mkdir()
        st = [[_key(i), "train" if i < 6 else "test", ["rest", "focus", "movie"][i % 3] if i < 6 else "", "a" if i < 6 else ""] for i in range(66)]
        for r in st:
            _npz(self.m2, r[0], SCHEME_HBN, 250, rng)
        _write_csv(self.m2 / "states.csv", ["window_id", "split", "state", "group"], st)
        self.test_states = [r[0] for r in st if r[1] == "test"]
        _write_csv(self.m2 / "templates" / "states.csv", ["window_id", "predicted_state"], [[k, ""] for k in self.test_states])
        hist = [[_key(1000 + i), "test", h, ""] for i in range(7) for h in (5, 10)]
        for i in range(7):
            _npz(self.m2, _key(1000 + i), SCHEME_1020, 2500, rng)
        _write_csv(self.m2 / "history.csv", ["query_id", "split", "horizon_s", "target"], hist)
        _write_csv(self.m2 / "templates" / "forecast.csv", ["query_id", "horizon_s", "predicted_index"], [[r[0], r[2], ""] for r in hist])
        arc = []
        for s in range(12):
            for j in range(10):
                arc.append([_key(2000 + 12 * s + j), "test", "gallery", f"subj{s:02d}", ""])
            for j in range(2):
                arc.append([_key(3000 + 2 * s + j), "test", "query", "", ""])
        arc += [[_key(4000 + j), "train", "gallery", "trainsubj", "open"] for j in range(10)]
        for r in arc:
            _npz(self.m3, r[0], SCHEME_1020, 250, rng)
        _write_csv(self.m3 / "archive.csv", ["id", "split", "role", "subject", "condition"], arc)
        self.queries = [r[0] for r in arc if r[2] == "query"]
        self.gallery = {r[0]: r[3] for r in arc if r[2] == "gallery" and r[1] == "test"}
        self.train_gallery = [r[0] for r in arc if r[1] == "train"]
        _write_csv(self.m3 / "templates" / "identity.csv", ["query_id", "predicted_subject"], [[q, ""] for q in self.queries])
        _write_csv(self.m3 / "templates" / "retrieval.csv", ["query_id", "rank", "archive_id", "similarity"],
                   [[q, k, "", ""] for q in self.queries for k in range(1, 11)])
        _write_csv(self.m3 / "templates" / "synthetic.csv", ["id", "state", "seed"], [])
        _npz(self.m3, _key(9999), SCHEME_HBN, 250, rng)
        _write_csv(self.m3 / "states.csv", ["window_id", "split", "state", "group"], [[_key(9999), "train", "rest", "a"]])


class DataGuardTest(unittest.TestCase):
    """ModuleData refuses test signals until unlocked."""

    def test_lock(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            md = ModuleData(fm.m2)
            with self.assertRaises(TestLockedError):
                md.load("states", fm.test_states[0])
            with self.assertRaises(TestLockedError):
                md.split_rows("states", "test")
            self.assertEqual(md.load("states", _key(0)).shape, (10, 250))
            md.unlock_test()
            md.load("states", fm.test_states[0])
            self.assertEqual(md.test_reads, [f"states/{fm.test_states[0]}"])

    def test_scheme_mismatch(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            with self.assertRaises(ValueError):
                ModuleData(fm.m2).load("history", _key(0))


class FinalRunTest(unittest.TestCase):
    """FinalRun writes a manifest once and refuses a second run."""

    def test_single_run(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            out = Path(t) / "out"
            target = out / "submission" / "x.txt"
            md = ModuleData(fm.m2)
            with FinalRun(out, "demo", [md], [target]):
                md.load("states", fm.test_states[0])
                target.write_text("ok")
            rec = json.loads((out / "manifests" / "demo.json").read_text())
            self.assertEqual(rec["test_signals_read"], 1)
            with self.assertRaises(FileExistsError):
                with FinalRun(out, "demo", [ModuleData(fm.m2)], [target]):
                    pass
            self.assertEqual(len((out / "test_access.jsonl").read_text().splitlines()), 1)

    def test_existing_output_blocks_run(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            out = Path(t) / "out"
            target = out / "submission" / "x.txt"
            target.parent.mkdir(parents=True)
            target.write_text("left from an earlier run")
            md = ModuleData(fm.m2)
            with self.assertRaises(FileExistsError):
                with FinalRun(out, "demo", [md], [target]):
                    pass
            with self.assertRaises(TestLockedError):
                md.load("states", fm.test_states[0])
            self.assertFalse((out / "manifests" / "demo.json").exists())
            self.assertEqual(target.read_text(), "left from an earlier run")

    def test_failed_run_is_logged_without_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            out = Path(t) / "out"
            target = out / "submission" / "x.txt"
            with self.assertRaises(RuntimeError):
                with FinalRun(out, "demo", [ModuleData(fm.m2)], [target]):
                    raise RuntimeError("artificial failure")
            rec = json.loads((out / "test_access.jsonl").read_text().splitlines()[0])
            self.assertFalse(rec["ok"])
            self.assertIn("artificial failure", rec["error"])
            self.assertFalse((out / "manifests" / "demo.json").exists())

    def test_missing_declared_output(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            out = Path(t) / "out"
            with self.assertRaises(FileNotFoundError):
                with FinalRun(out, "demo", [ModuleData(fm.m2)], [out / "submission" / "never.txt"]):
                    pass
            self.assertFalse((out / "manifests" / "demo.json").exists())


class LockTest(unittest.TestCase):
    """Every path to test signals is closed outside a final run and leaves no read record."""

    def test_all_access_paths_locked(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            md = ModuleData(fm.m2)
            with self.assertRaises(TestLockedError):
                md.load_many("states", [_key(0), fm.test_states[0]])
            with self.assertRaises(TestLockedError):
                md.load("history", _key(1000))
            with self.assertRaises(TestLockedError):
                md.split_rows("history", "test")
            self.assertEqual(md.test_reads, [])
            self.assertEqual(len(md.split_rows("states", "train")), 6)
            self.assertEqual(md.test_ids("states"), set(fm.test_states))

    def test_bad_key_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            for key in ("../" + _key(10)[3:], _key(10).upper(), _key(10)[:-1]):
                with self.assertRaises(ValueError):
                    ModuleData(fm.m2).load("states", key)


class CheckerTest(unittest.TestCase):
    """Checker accepts valid files and reports broken ones."""

    def _good(self, fm: FakeModules, sub: Path, models: Path):
        """Write a valid set of submission files and model folders."""
        _write_csv(sub / "states.csv", ["window_id", "predicted_state"], [[k, "rest"] for k in fm.test_states])
        with open(fm.m2 / "templates" / "forecast.csv", encoding="utf-8") as f:
            rows = [[r["query_id"], r["horizon_s"], 0.5] for r in csv.DictReader(f)]
        _write_csv(sub / "forecast.csv", ["query_id", "horizon_s", "predicted_index"], rows)
        subjects = sorted(set(fm.gallery.values()))
        _write_csv(sub / "identity.csv", ["query_id", "predicted_subject"], [[q, subjects[0]] for q in fm.queries])
        gids = sorted(fm.gallery)
        _write_csv(sub / "retrieval.csv", ["query_id", "rank", "archive_id", "similarity"],
                   [[q, k, gids[k], 1 - k / 20] for q in fm.queries for k in range(1, 11)])
        x = np.random.default_rng(1).standard_normal((3, 2, 55, 10, 250)).astype("f")
        np.savez(sub / "synthetic.npz", x=x, states=np.array(["rest", "focus"]), fs=np.int64(125),
                 channels=np.array(SCHEME_HBN), seed=np.int64(1))
        for t in ("m21", "m22", "m31", "m32"):
            (models / t).mkdir(parents=True, exist_ok=True)
            (models / t / "params.json").write_text("{}")

    def test_valid_and_broken(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            sub, models = Path(t) / "sub", Path(t) / "models"
            sub.mkdir()
            self._good(fm, sub, models)
            rep = Report()
            check_21(rep, sub, models, fm.m2)
            check_22(rep, sub, models, fm.m2)
            check_31(rep, sub, models, fm.m3)
            check_32(rep, sub, models, fm.m3)
            d = rep.as_dict()["tasks"]
            for task in ("2.1", "2.2", "3.1"):
                self.assertTrue(d[task]["ok"], d[task])
            self.assertEqual(d["3.2"]["problems"], [f"missing {sub / 'dream.mp4'}"])
            _write_csv(sub / "forecast.csv", ["query_id", "horizon_s", "predicted_index"], [[fm.queries[0], 5, 1.5]])
            _write_csv(sub / "states.csv", ["window_id", "predicted_state"], [[k, "sleep"] for k in fm.test_states])
            rep = Report()
            check_21(rep, sub, models, fm.m2)
            check_22(rep, sub, models, fm.m2)
            d = rep.as_dict()["tasks"]
            self.assertFalse(d["2.1"]["ok"])
            self.assertFalse(d["2.2"]["ok"])

    def _problems(self, fm: FakeModules, sub: Path, models: Path, check) -> list[str]:
        """Problems reported by one task check."""
        rep = Report()
        check(rep, sub, models, fm.m2 if check in (check_21, check_22) else fm.m3)
        return [p for task in rep.as_dict()["tasks"].values() for p in task["problems"]]

    def _retrieval(self, sub: Path, rows: list[list]) -> None:
        """Rewrite retrieval.csv."""
        _write_csv(sub / "retrieval.csv", ["query_id", "rank", "archive_id", "similarity"], rows)

    def test_retrieval_rank_and_split_rules(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            sub, models = Path(t) / "sub", Path(t) / "models"
            sub.mkdir()
            self._good(fm, sub, models)
            gids = sorted(fm.gallery)
            good = [[q, k, gids[k], 1 - k / 20] for q in fm.queries for k in range(1, 11)]
            self.assertEqual(self._problems(fm, sub, models, check_31), [])
            dup = [r[:] for r in good]
            dup[1][2] = dup[0][2]
            self._retrieval(sub, dup)
            self.assertEqual(self._problems(fm, sub, models, check_31), [f"{fm.queries[0]}: ids not 10 distinct test gallery windows"])
            train = [r[:] for r in good]
            train[0][2] = fm.train_gallery[0]
            self._retrieval(sub, train)
            self.assertEqual(self._problems(fm, sub, models, check_31), [f"{fm.queries[0]}: ids not 10 distinct test gallery windows"])
            query_as_answer = [r[:] for r in good]
            query_as_answer[0][2] = fm.queries[1]
            self._retrieval(sub, query_as_answer)
            self.assertEqual(len(self._problems(fm, sub, models, check_31)), 1)
            rising = [r[:] for r in good]
            rising[0][3], rising[1][3] = 0.1, 0.9
            self._retrieval(sub, rising)
            self.assertEqual(self._problems(fm, sub, models, check_31), [f"{fm.queries[0]}: similarity not finite non-increasing"])
            nan = [r[:] for r in good]
            nan[5][3] = "nan"
            self._retrieval(sub, nan)
            self.assertEqual(len(self._problems(fm, sub, models, check_31)), 1)
            swapped = [r[:] for r in good]
            swapped[0][1], swapped[1][1] = 2, 1
            self._retrieval(sub, swapped)
            self.assertIn("retrieval.csv query/rank order differs", self._problems(fm, sub, models, check_31))
            self._retrieval(sub, good[:-1])
            self.assertIn("retrieval.csv query/rank order differs", self._problems(fm, sub, models, check_31))

    def test_identity_subject_must_be_in_test_gallery(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            sub, models = Path(t) / "sub", Path(t) / "models"
            sub.mkdir()
            self._good(fm, sub, models)
            _write_csv(sub / "identity.csv", ["query_id", "predicted_subject"], [[q, "trainsubj"] for q in fm.queries])
            self.assertEqual(self._problems(fm, sub, models, check_31), ["identity.csv subject outside test gallery"])
            _write_csv(sub / "identity.csv", ["query_id", "predicted_subject"], [[q, "subj00"] for q in reversed(fm.queries)])
            self.assertEqual(self._problems(fm, sub, models, check_31), ["identity.csv query order differs"])

    def test_states_split_and_header(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            sub, models = Path(t) / "sub", Path(t) / "models"
            sub.mkdir()
            self._good(fm, sub, models)
            ids = [_key(0)] + fm.test_states[1:]
            _write_csv(sub / "states.csv", ["window_id", "predicted_state"], [[k, "rest"] for k in ids])
            self.assertEqual(self._problems(fm, sub, models, check_21), ["states.csv window_id order or set differs"])
            _write_csv(sub / "states.csv", ["window_id", "state"], [[k, "rest"] for k in fm.test_states])
            with self.assertRaises(KeyError):
                self._problems(fm, sub, models, check_21)
            _write_csv(sub / "states.csv", ["window_id", "predicted_state"], [[k, "rest"] for k in fm.test_states[:-1]])
            found = self._problems(fm, sub, models, check_21)
            self.assertIn("states.csv window_id order or set differs", found)
            self.assertIn("states.csv ids not unique", found)

    def test_forecast_keys_and_range(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            sub, models = Path(t) / "sub", Path(t) / "models"
            sub.mkdir()
            self._good(fm, sub, models)
            with open(sub / "forecast.csv", encoding="utf-8") as f:
                rows = [[r["query_id"], r["horizon_s"], r["predicted_index"]] for r in csv.DictReader(f)]
            nan = [r[:] for r in rows]
            nan[3][2] = "nan"
            _write_csv(sub / "forecast.csv", ["query_id", "horizon_s", "predicted_index"], nan)
            self.assertEqual(self._problems(fm, sub, models, check_22), ["predicted_index outside [0,1]"])
            swapped = [r[:] for r in rows]
            swapped[0][1], swapped[1][1] = swapped[1][1], swapped[0][1]
            _write_csv(sub / "forecast.csv", ["query_id", "horizon_s", "predicted_index"], swapped)
            self.assertEqual(self._problems(fm, sub, models, check_22), ["forecast.csv keys differ from template"])
            (models / "m22" / "params.json").write_text("{broken")
            _write_csv(sub / "forecast.csv", ["query_id", "horizon_s", "predicted_index"], rows)
            found = self._problems(fm, sub, models, check_22)
            self.assertEqual(len(found), 1)
            self.assertIn("params.json does not load", found[0])

    def test_synthetic_layout(self):
        with tempfile.TemporaryDirectory() as t:
            fm = FakeModules(Path(t))
            sub, models = Path(t) / "sub", Path(t) / "models"
            sub.mkdir()
            self._good(fm, sub, models)
            x = np.random.default_rng(2).standard_normal((3, 2, 55, 10, 250)).astype("f")
            cases = {
                "states order": dict(x=x, states=np.array(["focus", "rest"]), fs=np.int64(125), channels=np.array(SCHEME_HBN)),
                "channels differ from states scheme": dict(x=x, states=np.array(["rest", "focus"]), fs=np.int64(125), channels=np.array(SCHEME_1020)),
                "fs": dict(x=x, states=np.array(["rest", "focus"]), fs=np.int64(250), channels=np.array(SCHEME_HBN)),
                "x float64 (3, 2, 55, 10, 250)": dict(x=x.astype("d"), states=np.array(["rest", "focus"]), fs=np.int64(125), channels=np.array(SCHEME_HBN)),
            }
            dup = x.copy()
            dup[2, 1, 54] = dup[0, 0, 0]
            cases["duplicate synthetic windows"] = dict(x=dup, states=np.array(["rest", "focus"]), fs=np.int64(125), channels=np.array(SCHEME_HBN))
            for expected, arrays in cases.items():
                np.savez(sub / "synthetic.npz", seed=np.int64(1), **arrays)
                found = [p for p in self._problems(fm, sub, models, check_32) if not p.startswith("missing")]
                self.assertEqual(found, [expected], expected)


if __name__ == "__main__":
    unittest.main()
