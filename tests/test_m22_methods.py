"""Tests of the task 2.2 forecasting methods on artificial data only.

Signals and module folders are generated in temporary directories; no
organizer data is read. Run with ``python -m unittest discover -s tests``.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuroart import m22_forecast as m
from neuroart.data import SCHEME_1020

LO, HI = 0.1, 3.3
OLD_SUMMARY_KEYS = {"loso_mae", "loso_rmse", "validation_mae", "validation_rmse", "persistence_loso_mae",
                    "ridge_loso_mae", "metrics"}
OLD_METHOD_KEYS = {"persistence", "median_last5_main", "ridge"}


def _signal(rng, n: int = 2500) -> np.ndarray:
    """Ten-channel signal whose 10 Hz amplitude changes every 2 s, so the index varies between windows."""
    t = np.arange(n) / 125
    amp = np.repeat(rng.uniform(0.3, 3.0, size=n // 250 + 1), 250)[:n]
    return (rng.standard_normal((10, n)) + amp * np.sin(2 * np.pi * 10 * t)).astype(np.float32)


def _targets(v: np.ndarray, rng) -> list[float]:
    """Artificial +5 s and +10 s targets loosely tied to the visible series."""
    t5 = np.median(v[-5:]) + rng.normal(0, 0.1)
    t10 = 0.5 * v.mean() + 0.3 * v[-1] + rng.normal(0, 0.1)
    return [float(np.clip(t5, 0, 1)), float(np.clip(t10, 0, 1))]


def _key(i: int) -> str:
    """Deterministic 12-hex identifier."""
    return f"{i:012x}"


def _module(root: Path, n_train: int = 9, n_val: int = 3, n_test: int = 2, extra: int = 0, seed: int = 0) -> Path:
    """Organizer-style module 2 folder with history.csv, scale.json, signals and a template.

    ``extra`` appends that many samples after 20 s to every signal; test
    rows carry no target and must never be loaded in validation mode.
    """
    rng = np.random.default_rng(seed)
    tail = np.random.default_rng(seed + 100)
    root.mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir()
    (root / "templates").mkdir()
    (root / "scale.json").write_text(json.dumps([LO, HI]))
    rows = []
    for i in range(n_train + n_val + n_test):
        k = _key(500 + i)
        x = _signal(rng)
        if extra:
            x = np.concatenate([x, (50 * tail.standard_normal((10, extra))).astype(np.float32)], axis=1)
        np.savez(root / "data" / f"{k}.npz", x=x, fs=np.int64(125), units=np.array("uV"), channels=np.array(SCHEME_1020))
        split = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
        tg = _targets(m.series(x, LO, HI), rng) if split != "test" else ["", ""]
        rows += [[k, split, 5, tg[0]], [k, split, 10, tg[1]]]
    order = np.random.default_rng(seed + 1).permutation(len(rows))
    with open(root / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "split", "horizon_s", "target"])
        w.writerows([rows[i] for i in order])
    with open(root / "templates" / "forecast.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "horizon_s", "predicted_index"])
        w.writerows([[r[0], r[2], ""] for r in rows if r[1] == "test"])
    return root


def _series_data(n: int = 14, seed: int = 3):
    """Random series in [0, 1] with targets for horizons 5 and 10 s."""
    rng = np.random.default_rng(seed)
    V = np.clip(rng.uniform(0, 1, (n, 1)) + rng.normal(0, 0.15, (n, 10)), 0, 1)
    T = np.array([_targets(v, rng) for v in V])
    return V, T


class SeriesTest(unittest.TestCase):
    """Window series use only the first 2500 samples."""

    def test_future_samples_do_not_change_series_or_predictions(self):
        rng = np.random.default_rng(7)
        sig = {_key(i): _signal(rng) for i in range(12)}
        T = np.array([_targets(m.series(x, LO, HI), rng) for x in sig.values()])
        tr = dict(list(sig.items())[:9])
        va = dict(list(sig.items())[9:])
        res = m.leak_test(tr, T[:9], va, LO, HI)
        self.assertTrue(res["passed"])
        self.assertEqual(res["max_change"], 0.0)
        self.assertEqual(set(res["methods"]), set(m.METHODS))
        x = sig[_key(0)]
        longer = np.concatenate([x, rng.normal(0, 80, (10, 3000)).astype(np.float32)], axis=1)
        changed = longer.copy()
        changed[:, 2500:] = 150
        np.testing.assert_array_equal(m.series(x, LO, HI), m.series(longer, LO, HI))
        np.testing.assert_array_equal(m.series(x, LO, HI), m.series(changed, LO, HI))
        changed[:, 2499] += 1
        self.assertFalse(np.array_equal(m.series(x, LO, HI), m.series(changed, LO, HI)))

    def test_short_signal_refused(self):
        with self.assertRaises(ValueError):
            m.series(np.zeros((10, 2499), dtype=np.float32), LO, HI)

    def test_module_with_longer_records_gives_same_validation(self):
        with tempfile.TemporaryDirectory() as t:
            a = m.validate(_module(Path(t) / "a"), Path(t) / "oa")
            b = m.validate(_module(Path(t) / "b", extra=1250), Path(t) / "ob")
            ja = json.loads(Path(a["metrics"]).read_text())
            jb = json.loads(Path(b["metrics"]).read_text())
            for d in (ja, jb):
                d.pop("figures")
            self.assertEqual(ja, jb)

    def test_stats_slope_matches_polyfit(self):
        V, _ = _series_data()
        S = m.stats(V)
        self.assertEqual(S.shape, (len(V), len(m.STATS)))
        np.testing.assert_allclose(S[:, -1], [np.polyfit(np.arange(10), v, 1)[0] for v in V], atol=1e-12)
        np.testing.assert_array_equal(S[:, m.STATS.index("median_last5")], np.median(V[:, -5:], axis=1))


class ForecasterTest(unittest.TestCase):
    """Selectable methods: clipping, fold isolation, determinism and persistence."""

    def test_predictions_clipped_to_unit_interval(self):
        V, _ = _series_data(seed=11)
        T = np.column_stack([8 * V.mean(1) - 3, 6 * V[:, -1] - 2])
        raw_outside = False
        for method in m.METHODS:
            f = m.Forecaster(method).fit(V, T)
            P = f.predict(np.vstack([V, np.zeros((1, 10)), np.ones((1, 10))]))
            self.assertTrue(np.all((P >= 0) & (P <= 1)), method)
            for model in f.models.values():
                r = m.predict_linear(model, np.vstack([V, np.ones((1, 10))]))
                raw_outside |= bool(np.any((r < 0) | (r > 1)))
        self.assertTrue(raw_outside)

    def test_loso_prediction_ignores_own_target(self):
        V, T = _series_data()
        groups = [_key(i) for i in range(len(V))]
        for method in m.METHODS:
            base = m.loso_predict(method, V, T, groups)
            for i in (0, 5, len(V) - 1):
                T2 = T.copy()
                T2[i] = [1.0, 0.0] if T[i, 0] < 0.5 else [0.0, 1.0]
                other = m.loso_predict(method, V, T2, groups)
                np.testing.assert_array_equal(other[i], base[i], err_msg=method)
                if m.Forecaster(method).trainable:
                    self.assertFalse(np.array_equal(np.delete(other, i, 0), np.delete(base, i, 0)), method)

    def test_loso_groups_hold_out_whole_person(self):
        V, T = _series_data(n=12)
        groups = [f"p{i // 2}" for i in range(len(V))]
        for method in ("median_huber", "ridge"):
            base = m.loso_predict(method, V, T, groups)
            T2 = T.copy()
            T2[1] = 1 - T2[1]
            np.testing.assert_array_equal(m.loso_predict(method, V, T2, groups)[:2], base[:2])

    def test_validation_data_never_used_in_fit(self):
        V, T = _series_data(n=16)
        Vtr, Ttr, Vva, Tva = V[:12], T[:12], V[12:], T[12:]
        ids_tr = [_key(i) for i in range(12)]
        ids_va = [_key(i) for i in range(12, 16)]
        a = m.compare_methods(Vtr, Ttr, ids_tr, Vva, Tva, ids_va)
        b = m.compare_methods(Vtr, Ttr, ids_tr, Vva, 1 - Tva, ids_va)
        c = m.compare_methods(Vtr, Ttr, ids_tr, Vva[::-1], Tva[::-1], ids_va[::-1])
        for method in m.METHODS:
            np.testing.assert_array_equal(a["validation"][method]["pred"], b["validation"][method]["pred"])
            np.testing.assert_array_equal(a["validation"][method]["pred"], c["validation"][method]["pred"][::-1])
            np.testing.assert_array_equal(a["loso"][method]["pred"], b["loso"][method]["pred"])
            f = m.Forecaster(method).fit(Vtr, Ttr)
            for j in range(len(Vva)):
                np.testing.assert_allclose(f.predict(Vva[j:j + 1])[0], a["validation"][method]["pred"][j], atol=1e-12)
            for model in f.models.values():
                self.assertEqual(model["n_train"], len(Vtr))

    def test_deterministic(self):
        V, T = _series_data()
        ids = [_key(i) for i in range(len(V))]
        a = m.compare_methods(V[:10], T[:10], ids[:10], V[10:], T[10:], ids[10:])
        b = m.compare_methods(V[:10], T[:10], ids[:10], V[10:], T[10:], ids[10:])
        for split in ("loso", "validation"):
            for method in m.METHODS:
                np.testing.assert_array_equal(a[split][method]["pred"], b[split][method]["pred"])
                self.assertEqual(a[split][method]["scores"], b[split][method]["scores"])
        self.assertEqual(m.Forecaster("median_huber").fit(V, T).to_dict(), m.Forecaster("median_huber").fit(V, T).to_dict())

    def test_save_load_round_trip(self):
        V, T = _series_data()
        with tempfile.TemporaryDirectory() as t:
            for method in m.METHODS:
                f = m.Forecaster(method).fit(V[:10], T[:10])
                path = Path(t) / f"{method}.json"
                m.save_forecaster(path, f)
                g = m.load_forecaster(path)
                self.assertEqual(g.method, method)
                self.assertEqual(g.to_dict(), f.to_dict())
                np.testing.assert_array_equal(g.predict(V[10:]), f.predict(V[10:]))
            d = json.loads((Path(t) / "median_huber.json").read_text())
            d["models"] = {}
            with self.assertRaises(ValueError):
                m.Forecaster.from_dict(d)

    def test_stored_parameters_match_sklearn_pipeline(self):
        from sklearn.linear_model import HuberRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        V, T = _series_data()
        f = m.Forecaster("median_huber").fit(V[:10], T[:10])
        ref = make_pipeline(StandardScaler(), HuberRegressor(alpha=10, max_iter=500)).fit(m.stats(V[:10]), T[:10, 1])
        np.testing.assert_allclose(f.predict(V[10:])[:, 1], np.clip(ref.predict(m.stats(V[10:])), 0, 1), atol=1e-12)

    def test_unknown_method_and_missing_fit(self):
        with self.assertRaises(ValueError):
            m.Forecaster("arima")
        V, _ = _series_data()
        with self.assertRaises(RuntimeError):
            m.Forecaster("median_huber").predict(V)
        np.testing.assert_array_equal(m.Forecaster("median").predict(V), m.Forecaster("median").fit(V, np.zeros((len(V), 2))).predict(V))


class DefaultMethodTest(unittest.TestCase):
    """The default method reproduces the submitted forecaster and validate() outputs."""

    def test_median_equals_submitted_rule(self):
        V, T = _series_data()
        P = m.Forecaster().predict(V)
        self.assertEqual(m.Forecaster().method, "median")
        for i, v in enumerate(V):
            np.testing.assert_array_equal(P[i], m.predict_simple("median_last", v))
            np.testing.assert_array_equal(P[i], np.clip([np.median(v[-5:])] * 2, 0, 1))

    def test_ridge_method_equals_existing_ridge(self):
        V, T = _series_data()
        keys = [_key(i) for i in range(len(V))]
        old = m.ridge_fit_predict(dict(zip(keys[:10], V[:10])), {k: {5: t[0], 10: t[1]} for k, t in zip(keys, T)},
                                  dict(zip(keys[10:], V[10:])))
        new = m.Forecaster("ridge").fit(V[:10], T[:10]).predict(V[10:])
        np.testing.assert_allclose(new, np.array([old[k] for k in keys[10:]]), atol=1e-12)

    def test_validate_default_and_cli_keep_old_output(self):
        from neuroart.__main__ import main
        with tempfile.TemporaryDirectory() as t:
            mod = _module(Path(t) / "mod")
            res = m.validate(mod, Path(t) / "o1")
            self.assertEqual(set(res), OLD_SUMMARY_KEYS)
            met = json.loads(Path(res["metrics"]).read_text())
            self.assertEqual(set(met["methods"]), OLD_METHOD_KEYS)
            self.assertNotIn("models", json.loads((Path(t) / "o1" / "models" / "m22" / "params.json").read_text()))
            V = met["visible_indices_validation"]
            for k, p in met["methods"]["median_last5_main"]["validation_predictions"].items():
                x = np.load(mod / "data" / f"{k}.npz")["x"]
                v = m.series(x, LO, HI)
                np.testing.assert_allclose(V[k], v.round(4))
                self.assertEqual(p, [round(float(np.median(v[-5:])), 5)] * 2)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["m22", "--module-dir", str(mod), "--out", str(Path(t) / "o2")]), 0)
            met2 = json.loads((Path(t) / "o2" / "validation" / "m22" / "metrics.json").read_text())
            for d in (met, met2):
                d.pop("figures")
            self.assertEqual(met, met2)
            res3 = m.validate(mod, Path(t) / "o3", method="median_huber")
            met3 = json.loads(Path(res3["metrics"]).read_text())
            self.assertEqual(set(met3["methods"]), OLD_METHOD_KEYS | {"median_huber"})
            for k in OLD_METHOD_KEYS:
                self.assertEqual(met3["methods"][k], met["methods"][k])
            self.assertEqual({k: res3[k] for k in OLD_SUMMARY_KEYS - {"metrics"}}, {k: res[k] for k in OLD_SUMMARY_KEYS - {"metrics"}})
            self.assertEqual(m.load_forecaster(res3["median_huber_params"]).method, "median_huber")
            with self.assertRaises(ValueError):
                m.validate(mod, Path(t) / "o4", method="arima")


class ResearchExportTest(unittest.TestCase):
    """research() writes results and a stand export with the agreed schema."""

    def test_research_outputs(self):
        with tempfile.TemporaryDirectory() as t:
            mod = _module(Path(t) / "mod", n_train=10, n_val=4)
            out = m.research(mod, Path(t) / "r", Path(t) / "stand" / "forecast.json", registered={"written": "x"})
            res = json.loads(Path(out["results"]).read_text())
            st = json.loads(Path(out["stand"]).read_text())
            self.assertEqual(res["n"]["train_people"], 10)
            self.assertEqual(res["n"]["validation_people"], 4)
            self.assertEqual(res["criterion_registered"], {"written": "x"})
            self.assertIn("criterion", res)
            self.assertEqual(set(res["decision"]["checks"]), set(m.CRITERION["accept_if_all"]))
            for key in ("generated", "code", "scale", "methods", "loso", "validation", "largest_errors", "jump", "leak_test"):
                self.assertIn(key, st)
            self.assertEqual([x["id"] for x in st["methods"]], list(m.METHODS))
            self.assertEqual([x["id"] for x in st["methods"] if x["selected"]], ["median"])
            self.assertEqual([x["id"] for x in st["methods"] if not x["experimental"]], ["median"])
            self.assertEqual(st["loso"]["people"], 10)
            for split in ("loso", "validation"):
                for method in m.METHODS:
                    agg = st[split]["by_method"][method]
                    for key in ("mae", "rmse", "mae_h5", "mae_h10", "rmse_h5", "rmse_h10", "per_person"):
                        self.assertIn(key, agg)
                    self.assertEqual({p["n"] for p in agg["per_person"]}, {2})
            q = st["validation"]["queries"][0]
            self.assertEqual(q["t"], list(m.WINDOW_CENTRES_S))
            self.assertEqual(len(q["series"]), 10)
            self.assertEqual(set(q["truth"]), {"h5", "h10"})
            self.assertEqual(set(q["pred"]), set(m.METHODS))
            self.assertTrue(st["leak_test"]["passed"])
            self.assertEqual(st["leak_test"]["max_change"], 0.0)
            self.assertTrue(st["jump"]["note"].startswith("гипотеза"))
            self.assertTrue(st["jump"]["note_en"].startswith("hypothesis"))
            for key in ("truth_h5", "pred_h5", "visible_max", "share_of_abs_error_h5"):
                self.assertIsInstance(st["jump"][key], float)
            self.assertEqual((st["boundary_s"], st["window_s"]), (20, 2))
            self.assertEqual(st["target_windows_s"], {str(h): list(w) for h, w in m.TARGET_WINDOWS.items()})
            self.assertTrue(all(0 <= r["pred"] <= 1 for r in st["largest_errors"]))
            text = Path(out["stand"]).read_text(encoding="utf-8")
            for ch in ("\u2014", "\u2013", "\u2192"):
                self.assertNotIn(ch, text)


if __name__ == "__main__":
    unittest.main()
