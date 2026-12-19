"""Tests of the 3.1 archive search methods on artificial signals only.

No organizer data is read. Small synthetic people differ by a random channel
mixing matrix (identity) and carry a 10 Hz occipital rhythm whose strength
depends on the eye condition and on a person-level factor.
"""
from __future__ import annotations

import csv
import inspect
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from neuroart import m31_archive as m
from neuroart.data import SCHEME_1020, ModuleData, TestLockedError


def make_people(n_people: int, seed: int = 0, n_gal: int = 10, n_q: int = 2) -> dict:
    """Synthetic gallery (5+5 per person) and queries (1+1 per person) as arrays sorted like :func:`m.load_split`."""
    rng = np.random.default_rng(seed)
    t = np.arange(250) / 125
    gal, qry = [], []
    for p in range(n_people):
        mix = np.eye(10) + 0.6 * rng.standard_normal((10, 10))
        level = rng.uniform(0.8, 2.5)
        for w in range(n_gal + n_q):
            closed = w % 2 == 0
            x = np.einsum("ij,jk->ik", mix, rng.standard_normal((10, 250)))
            amp = level * (2.5 if closed else 0.6)
            x[7:] += amp * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))
            row = {"id": f"{p:04x}{w:08x}", "subject": f"code{p:02d}", "condition": "eyesclosed" if closed else "eyesopen", "x": x}
            (gal if w < n_gal else qry).append(row)
    gal.sort(key=lambda r: r["id"])
    qry.sort(key=lambda r: r["id"])
    rows = gal + qry
    return {"x": np.stack([r["x"] for r in rows]), "ids": np.array([r["id"] for r in rows]),
            "codes": np.array([r["subject"] for r in rows]), "cond": np.array([r["condition"] for r in rows]),
            "gallery": np.array([i < len(gal) for i in range(len(rows))])}


def write_module(root: Path, train: dict, val: dict, test: dict, val_beta: float = 0.0) -> Path:
    """Write an organizer-style 03 module folder with train, validation and unlabeled test rows; ``val_beta`` adds a 20 Hz rhythm to validation."""
    (root / "data").mkdir(parents=True)
    rows = []
    for split, d in (("train", train), ("validation", val), ("test", test)):
        for i in range(len(d["ids"])):
            role = "gallery" if d["gallery"][i] else "query"
            subject = d["codes"][i] if (split != "test" or role == "gallery") else ""
            condition = d["cond"][i] if split != "test" else ""
            rows.append([d["ids"][i], split, role, subject, condition])
            x = d["x"][i] + (val_beta * np.sin(2 * np.pi * 20 * np.arange(250) / 125) if split == "validation" else 0.0)
            np.savez(root / "data" / f"{d['ids'][i]}.npz", x=x.astype(np.float32), fs=np.int64(125),
                     units=np.array("uV"), channels=np.array(SCHEME_1020))
    with open(root / "archive.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "role", "subject", "condition"])
        w.writerows(rows)
    return root


def relabel(d: dict, offset: int) -> dict:
    """Copy of a synthetic set with ids and codes renamed so that several sets can share one module."""
    out = dict(d)
    out["ids"] = np.array([f"{int(i, 16) + offset:012x}" for i in d["ids"]])
    out["codes"] = np.array([f"{c}_{offset}" for c in d["codes"]])
    return out


class RankingTest(unittest.TestCase):
    """Ranking by the product of centred scores."""

    def test_rank_correctness(self):
        codes = np.array(["a"] * 4 + ["b"] * 4 + ["c"] * 4)
        ids = np.array([f"{i:012x}" for i in range(12)])
        g = np.array([3.0, 2.0, -1.0, -2.0, 1.0, 0.5, -0.5, -1.5, 4.0, -3.0, 0.2, -0.2])
        order, sim = m.rank_by_product(g, 1.0, "c", codes, ids, k=8)
        self.assertEqual(order.tolist(), [0, 1, 4, 5, 6, 2, 7, 3])
        self.assertTrue(np.all(np.diff(sim) <= 0))
        self.assertFalse(set(order.tolist()) & {8, 9, 10, 11})
        order, _ = m.rank_by_product(g, -2.0, "a", codes, ids, k=8)
        self.assertEqual(order[:2].tolist(), [9, 7])

    def test_ties_by_id(self):
        codes = np.array(["a"] * 6 + ["b"] * 6)
        ids = np.array([f"{i:012x}" for i in (9, 3, 7, 1, 5, 11, 4, 0, 8, 2, 10, 6)])
        order, sim = m.rank_by_product(np.zeros(12), 1.0, "x", codes, ids, k=10)
        self.assertEqual(ids[order].tolist(), sorted(ids.tolist())[:10])
        self.assertTrue(np.all(sim == 0))

    def test_too_few_candidates(self):
        codes = np.array(["a"] * 10 + ["b"] * 5)
        ids = np.array([f"{i:012x}" for i in range(15)])
        with self.assertRaises(ValueError):
            m.rank_by_product(np.ones(15), 1.0, "a", codes, ids, k=10)


class AssignmentTest(unittest.TestCase):
    """Code assignment of queries."""

    def test_two_per_code(self):
        dist = np.array([[0.1, 5, 5], [0.2, 5, 5], [0.3, 0.4, 5], [5, 0.1, 5], [5, 5, 0.1], [0.05, 5, 0.2]])
        nearest, used = m.assign_codes(dist, "nearest")
        self.assertEqual(used, "nearest")
        self.assertEqual(np.bincount(nearest, minlength=3).tolist(), [4, 1, 1])
        joint, used = m.assign_codes(dist, "auto")
        self.assertEqual(used, "joint")
        self.assertEqual(np.bincount(joint, minlength=3).tolist(), [2, 2, 2])
        best = min(dist[np.arange(6), list(p)].sum() for p in itertools.permutations([0, 0, 1, 1, 2, 2]))
        self.assertAlmostEqual(float(dist[np.arange(6), joint].sum()), float(best), places=12)
        self.assertEqual(joint[:2].tolist(), [0, 0])

    def test_incomplete_batch(self):
        dist = np.random.default_rng(1).random((5, 3))
        idx, used = m.assign_codes(dist, "auto")
        self.assertEqual(used, "nearest")
        self.assertEqual(idx.tolist(), dist.argmin(1).tolist())
        with self.assertRaises(ValueError):
            m.assign_codes(dist, "joint")
        with self.assertRaises(ValueError):
            m.assign_codes(dist, "pairs")

    def test_no_true_query_codes(self):
        for fn in (m.search, m.run_split_v2, m.assign_codes, m.code_distances):
            params = set(inspect.signature(fn).parameters)
            self.assertFalse({"q_codes", "query_codes", "q_cond"} & params, fn.__name__)
        d = make_people(4, seed=3)
        g, q = d["gallery"], ~d["gallery"]
        model = m.fit(d["x"], d["cond"], "v2")
        base = m.search(model, d["x"][g], d["ids"][g], d["codes"][g], d["x"][q], d["ids"][q])
        perm = np.random.default_rng(5).permutation(int(q.sum()))
        moved = m.search(model, d["x"][g], d["ids"][g], d["codes"][g], d["x"][q][perm], d["ids"][q][perm])
        self.assertEqual(moved["pred"].tolist(), base["pred"][perm].tolist())
        for a, b in zip(moved["ranked"], [base["ranked"][i] for i in perm]):
            self.assertEqual(a[0].tolist(), b[0].tolist())


class CentringTest(unittest.TestCase):
    """Median centring inside gallery codes and predicted pairs."""

    def test_median_and_mean(self):
        s = np.array([1.0, 2.0, 30.0, 5.0, 7.0])
        groups = np.array(["a", "a", "a", "b", "b"])
        self.assertEqual(m.centre_scores(s, groups, "median").tolist(), [-1.0, 0.0, 28.0, -1.0, 1.0])
        self.assertEqual(m.centre_scores(s, groups, "mean").tolist(), [-10.0, -9.0, 19.0, -1.0, 1.0])
        self.assertEqual(m.centre_scores(s, groups, "none").tolist(), s.tolist())
        with self.assertRaises(ValueError):
            m.centre_scores(s, groups, "mode")

    def test_lone_query_uses_gallery_median(self):
        s_gal = np.array([1.0, 3.0, 10.0, -4.0, -2.0, 0.0])
        gal_codes = np.array(["a", "a", "a", "b", "b", "b"])
        out = m.centre_queries(np.array([5.0, 0.5, -0.5]), np.array(["a", "b", "b"]), s_gal, gal_codes)
        self.assertEqual(out.tolist(), [2.0, 0.5, -0.5])


class SearchTest(unittest.TestCase):
    """End-to-end search on synthetic people."""

    @classmethod
    def setUpClass(cls):
        """Synthetic train and validation people shared by the search tests."""
        cls.train = make_people(6, seed=11)
        cls.val = make_people(3, seed=12)

    def _search(self, model, d, sl=slice(None)):
        """Search the gallery of ``d`` with a slice of its queries."""
        g, q = d["gallery"], ~d["gallery"]
        return m.search(model, d["x"][g], d["ids"][g], d["codes"][g], d["x"][q][sl], d["ids"][q][sl])

    def test_full_batch_and_determinism(self):
        model = m.fit(self.train["x"], self.train["cond"], "v2")
        a, b = self._search(model, self.val), self._search(model, self.val)
        self.assertEqual(a["assignment"], "joint")
        self.assertEqual(sorted(np.unique(a["pred"], return_counts=True)[1].tolist()), [2, 2, 2])
        self.assertEqual(a["pred"].tolist(), b["pred"].tolist())
        for (oa, sa), (ob, sb) in zip(a["ranked"], b["ranked"]):
            self.assertEqual(oa.tolist(), ob.tolist())
            self.assertTrue(np.array_equal(sa, sb))
            self.assertEqual(len(set(oa.tolist())), 10)
        for i, (order, _) in enumerate(a["ranked"]):
            self.assertFalse(np.any(self.val["codes"][self.val["gallery"]][order] == a["pred"][i]))

    def test_single_query(self):
        model = m.fit(self.train["x"], self.train["cond"], "v2")
        one = self._search(model, self.val, slice(0, 1))
        self.assertEqual(one["assignment"], "nearest")
        self.assertEqual(len(one["pred"]), 1)
        g = self.val["gallery"]
        expect = one["q_raw"][0] - np.median(m.eye_scores(model, self.val["x"][g])[self.val["codes"][g] == one["pred"][0]])
        self.assertAlmostEqual(float(one["q_score"][0]), float(expect), places=10)
        with self.assertRaises(ValueError):
            g, q = self.val["gallery"], ~self.val["gallery"]
            m.search(model, self.val["x"][g], self.val["ids"][g], self.val["codes"][g], self.val["x"][q][:1], self.val["ids"][q][:1], assignment="joint")

    def test_v1_still_default(self):
        self.assertEqual(m.check_method(None), "v1")
        self.assertIsNone(inspect.signature(m.validate).parameters["method"].default)
        self.assertEqual(list(inspect.signature(m.final).parameters), ["module_dir", "out"])
        model = m.fit(self.train["x"], self.train["cond"])
        self.assertEqual(model["method"], "v1")
        res = self._search(model, self.val)
        self.assertEqual(len(res["ranked"]), 6)
        with self.assertRaises(ValueError):
            m.check_method("v3")

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            for method in m.METHODS:
                model = m.fit(self.train["x"], self.train["cond"], method)
                path = m.save_model(model, Path(tmp) / f"{method}.joblib")
                again = m.load_model(path)
                self.assertEqual(again["method"], method)
                a, b = self._search(model, self.val), self._search(again, self.val)
                self.assertEqual(a["pred"].tolist(), b["pred"].tolist())
                for (oa, sa), (ob, sb) in zip(a["ranked"], b["ranked"]):
                    self.assertEqual(oa.tolist(), ob.tolist())
                    self.assertTrue(np.array_equal(sa, sb))
            joblib.dump({"method": "v2"}, Path(tmp) / "bad.joblib")
            with self.assertRaises(ValueError):
                m.load_model(Path(tmp) / "bad.joblib")


class DegenerateInputTest(unittest.TestCase):
    """Clear errors or documented fallbacks for bad inputs."""

    def setUp(self):
        """Three synthetic people with random eye scores."""
        self.d = make_people(3, seed=21)
        self.g, self.q = self.d["gallery"], ~self.d["gallery"]
        self.s = np.random.default_rng(0).standard_normal(len(self.d["ids"]))

    def _run(self, x, **kw):
        """Run v2 on the synthetic split with replaced signals."""
        d, g, q = self.d, self.g, self.q
        return m.run_split_v2(x[g], x[q], d["ids"][g], d["codes"][g], d["ids"][q], self.s[g], self.s[q], **kw)

    def test_missing_channel(self):
        with self.assertRaises(ValueError):
            self._run(self.d["x"][:, :9])
        with self.assertRaises(ValueError):
            m.eyes_features(self.d["x"][:, :, :100])

    def test_zero_variance_channel(self):
        x = self.d["x"].copy()
        x[:, 4] = 0.0
        with self.assertRaises(ValueError):
            self._run(x)

    def test_degenerate_covariance_is_finite(self):
        x = self.d["x"].copy()
        x[self.q, 3] = x[self.q, 2]
        x[np.flatnonzero(self.q)[0], 5] = 0.0
        res = self._run(x)
        self.assertTrue(np.isfinite(res["distances"]).all())
        block = m.logcov(np.ones((1, 10, 250)))
        self.assertTrue(np.allclose(block, np.log(1e-5) * np.eye(10).ravel()))

    def test_non_finite(self):
        x = self.d["x"].copy()
        x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self._run(x)

    def test_incomplete_groups(self):
        d, g, q = self.d, self.g, self.q
        gi = np.flatnonzero(g)
        keep = np.r_[gi[d["codes"][gi] != "code00"], gi[d["codes"][gi] == "code00"][:1]]
        with self.assertRaises(ValueError):
            m.run_split_v2(d["x"][keep], d["x"][q], d["ids"][keep], d["codes"][keep], d["ids"][q], self.s[keep], self.s[q])
        with self.assertRaises(ValueError):
            m.run_split_v2(d["x"][g], d["x"][q][:5], d["ids"][g], d["codes"][g], d["ids"][q][:5], self.s[g], self.s[q][:5], assignment="joint")
        res = m.run_split_v2(d["x"][g], d["x"][q][:5], d["ids"][g], d["codes"][g], d["ids"][q][:5], self.s[g], self.s[q][:5])
        self.assertEqual(res["assignment"], "nearest")

    def test_bad_ids_and_labels(self):
        d, g, q = self.d, self.g, self.q
        ids = d["ids"].copy()
        ids[np.flatnonzero(q)[0]] = ids[0]
        with self.assertRaises(ValueError):
            m.run_split_v2(d["x"][g], d["x"][q], ids[g], d["codes"][g], ids[q], self.s[g], self.s[q])
        with self.assertRaises(ValueError):
            m.fit(d["x"], np.array(["eyesclosed"] * len(d["ids"])), "v2")
        with self.assertRaises(ValueError):
            m.fit(d["x"], d["cond"], "v2", centring="mode")


class TrainingIsolationTest(unittest.TestCase):
    """Validation and held-out rows never enter training; test rows are never read."""

    def test_validation_rows_never_train(self):
        train, val, test = make_people(5, seed=31), relabel(make_people(3, seed=32), 1 << 40), relabel(make_people(2, seed=33), 1 << 41)
        with tempfile.TemporaryDirectory() as tmp:
            models = []
            for k, beta in enumerate((0.0, 3.0)):
                md = ModuleData(write_module(Path(tmp) / f"m{k}", train, val, test, val_beta=beta))
                tr, va = m.load_split(md, "train"), m.load_split(md, "validation")
                vb = m.validation_block(tr, va)
                self.assertFalse(set(vb["models"]["v2"]["train_ids"]) & set(va["ids"].tolist()))
                self.assertEqual(vb["models"]["v2"]["n_train"], len(tr["ids"]))
                models.append(vb["models"])
                self.assertEqual(md.test_reads, [])
                with self.assertRaises(ValueError):
                    m.load_split(md, "test")
                with self.assertRaises(TestLockedError):
                    md.split_rows("archive", "test")
            for method, key in (("v1", "condition_model"), ("v2", "eyes_model")):
                a, b = models[0][method][key][-1], models[1][method][key][-1]
                self.assertTrue(np.array_equal(a.coef_, b.coef_) and np.array_equal(a.intercept_, b.intercept_))

    def test_held_out_labels_never_train(self):
        d = make_people(6, seed=41)
        d["bp"] = m.band_powers(d["x"])
        cf, ef = m.condition_features(d["bp"]), m.eyes_features(d["x"])
        held = ("code01", "code04")
        _, p1, s2 = m.group_scores(d, cf, ef, held)
        flipped = dict(d)
        mask = np.isin(d["codes"], held)
        flipped["cond"] = np.where(mask, np.where(d["cond"] == "eyesclosed", "eyesopen", "eyesclosed"), d["cond"])
        _, p1b, s2b = m.group_scores(flipped, cf, ef, held)
        self.assertTrue(np.array_equal(p1, p1b) and np.array_equal(s2, s2b))

    def test_research_end_to_end(self):
        train, val, test = make_people(5, seed=51), relabel(make_people(3, seed=52), 1 << 40), relabel(make_people(2, seed=53), 1 << 41)
        with tempfile.TemporaryDirectory() as tmp:
            root = write_module(Path(tmp) / "module", train, val, test)
            rep = m.research(root, Path(tmp) / "out", Path(tmp) / "stand" / "archive.json", sizes=(2,))
            self.assertEqual(rep["data"]["test_signals_read"], 0)
            self.assertTrue(rep["model"]["round_trip_identical"])
            self.assertEqual(rep["sweep"][0]["splits"], 10)
            saved = json.loads((Path(tmp) / "out" / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["criterion"], m.CRITERION)
            stand = json.loads((Path(tmp) / "stand" / "archive.json").read_text(encoding="utf-8"))
            self.assertEqual([x["id"] for x in stand["methods"]], ["v1", "v2"])
            self.assertEqual(len(stand["freq"]), 79)
            self.assertEqual(len(stand["windows"]), 36)
            self.assertEqual(len(stand["queries"]), 6)
            for qr in stand["queries"]:
                for meth in ("v1", "v2"):
                    nb = qr["by_method"][meth]["neighbours"]
                    self.assertEqual([n["rank"] for n in nb], list(range(1, 11)))
                    self.assertEqual(sum(n["hit"] for n in nb), qr["by_method"][meth]["hits"])
                    for n in nb:
                        self.assertEqual(n["hit"], n["eyes"] == qr["eyes"] and n["code"] != qr["code"])
            self.assertEqual(set(stand["explain"]), {q["id"] for q in stand["queries"]})
            for w in stand["windows"].values():
                self.assertEqual(set(w), {"code", "eyes", "role", "psd_db"})
                self.assertEqual(len(w["psd_db"]), 79)


if __name__ == "__main__":
    unittest.main()
