"""Task 2.1 research models on artificial windows: blend alignment, batch-only quotas, fold fitting, determinism, storage, default model.

Run with ``python -m unittest discover -s tests`` from the repository root. No
organizer data is needed; every window is synthesised from sinusoids and noise.
"""
from __future__ import annotations

import inspect
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.special import softmax

from neuroart import m21_states as m
from neuroart.numerics import call_checked, fit_checked


def _windows(n_people: int = 4, per_class: int = 3, seed: int = 0):
    """Artificial (n, 10, 250) windows with a class-specific rhythm and a person-specific gain."""
    rng = np.random.default_rng(seed)
    t = np.arange(250) / 125
    rhythm = {"rest": 10.0, "focus": 20.0, "movie": 6.0}
    X, y, g = [], [], []
    for p in range(n_people):
        gain = 1.0 + 0.3 * p
        for c in m.CLASSES:
            for _ in range(per_class):
                phase = rng.uniform(0, 2 * np.pi, (10, 1))
                x = 5.0 * rng.standard_normal((10, 250)) + 8.0 * np.sin(2 * np.pi * rhythm[c] * t + phase)
                X.append(gain * x)
                y.append(c)
                g.append(f"p{p}")
    return np.asarray(X), np.asarray(y), np.asarray(g)


class _ReversedSVM:
    """Stand-in SVM member whose classes and decision columns come in reversed order."""

    def __init__(self, inner):
        self.inner = inner
        self.classes_ = np.asarray(inner.classes_)[::-1]

    def decision_function(self, X):
        """Decision scores of the wrapped SVM with reversed columns."""
        return self.inner.decision_function(X)[:, ::-1]

    def predict(self, X):
        """Labels of the wrapped SVM."""
        return self.inner.predict(X)


class BlendTest(unittest.TestCase):
    """The blend sums aligned scores and does not depend on member class order."""

    @classmethod
    def setUpClass(cls):
        """Fit one blend on the artificial windows."""
        cls.X, cls.y, cls.g = _windows()
        cls.blend = m.ScoreBlend().fit(cls.X, cls.y)

    def test_align_columns(self):
        order = m.align_columns(["focus", "movie", "rest"], m.CLASSES)
        self.assertEqual(order.tolist(), [2, 0, 1])
        self.assertEqual(np.array(["focus", "movie", "rest"])[order].tolist(), list(m.CLASSES))
        with self.assertRaises(ValueError):
            m.align_columns(["rest", "focus"], m.CLASSES)
        with self.assertRaises(ValueError):
            m.align_columns(["rest", "rest", "movie"], m.CLASSES)

    def test_blend_matches_manual_sum(self):
        p = call_checked(self.blend.lr_.predict_proba, self.X)
        s = softmax(call_checked(self.blend.svm_.decision_function, self.X), axis=1)
        np.testing.assert_array_equal(self.blend.lr_.classes_, self.blend.svm_.classes_)
        np.testing.assert_allclose(self.blend.blend_scores(self.X), 0.5 * p + 0.5 * s, rtol=0, atol=1e-12)
        self.assertEqual(self.blend.predict(self.X).tolist(), self.blend.classes_[(p + s).argmax(1)].tolist())

    def test_reversed_member_order_gives_same_scores(self):
        ref = self.blend.blend_scores(self.X)
        other = m.ScoreBlend()
        other.lr_ = self.blend.lr_
        other.svm_ = _ReversedSVM(self.blend.svm_)
        other.align()
        self.assertEqual(other.svm_order_.tolist(), [2, 1, 0])
        np.testing.assert_allclose(other.blend_scores(self.X), ref, rtol=0, atol=1e-12)
        unaligned = 0.5 * call_checked(self.blend.lr_.predict_proba, self.X) + 0.5 * softmax(call_checked(other.svm_.decision_function, self.X), axis=1)
        self.assertFalse(np.allclose(unaligned, ref))

    def test_weight_extremes(self):
        p, s = self.blend.component_scores(self.X)
        np.testing.assert_allclose(self.blend.blend_scores(self.X, 0.0), p)
        np.testing.assert_allclose(self.blend.blend_scores(self.X, 1.0), s)

    def test_choose_weight_tie_break(self):
        y = np.array([0, 1, 2])
        p = np.eye(3)
        w, f1s = m.choose_weight(y, p, p, grid=(0.0, 0.25, 0.5, 0.75, 1.0))
        self.assertEqual(w, 0.5)
        self.assertEqual(len(f1s), 5)
        w, _ = m.choose_weight(y, p, p, grid=(0.0, 0.25, 0.75, 1.0))
        self.assertEqual(w, 0.25)


class QuotaTest(unittest.TestCase):
    """Quotas act only on declared balanced batches, never on single windows."""

    def test_quota_refuses_single_window_and_unbalanced_sizes(self):
        for n in (1, 2, 4, 5):
            with self.assertRaises(m.BatchOnlyError):
                m.batch_quota(np.full((n, 3), 1 / 3))

    def test_quota_equal_shares_and_optimum(self):
        rng = np.random.default_rng(3)
        s = rng.dirichlet(np.ones(3), size=6)
        q = m.batch_quota(s)
        self.assertEqual(np.bincount(q, minlength=3).tolist(), [2, 2, 2])
        best = max(sum(s[i, a[i]] for i in range(6))
                   for a in itertools.product(range(3), repeat=6) if np.bincount(a, minlength=3).tolist() == [2, 2, 2])
        self.assertAlmostEqual(float(s[np.arange(6), q].sum()), best, places=12)

    def test_quota_model_refuses_independent_windows(self):
        X, y, _ = _windows(n_people=3, per_class=2)
        model = fit_checked(m.make_model("quota"), X, y)
        with self.assertRaises(m.BatchOnlyError):
            model.predict(X[:1])
        with self.assertRaises(m.BatchOnlyError):
            m.predict_windows(model, X[:1])
        with self.assertRaises(m.BatchOnlyError):
            model.predict_batch(X[:6])
        with self.assertRaises(m.BatchOnlyError):
            model.predict_batch(X[:1], declared_balanced=True)
        lab = model.predict_batch(X[:6], declared_balanced=True)
        self.assertEqual(sorted(np.unique(lab, return_counts=True)[1].tolist()), [2, 2, 2])
        self.assertTrue(m.MODEL_INFO["quota"]["batch_only"] and m.MODEL_INFO["spectrum_quota"]["batch_only"])

    def test_threshold_counts_exact_ties(self):
        y = np.repeat([0, 1, 2], 20)
        pred = y.copy()
        wrong = np.r_[0:9, 20:29, 40:49]
        pred[wrong] = (pred[wrong] + 1) % 3
        f1 = m.macro_f1(y, pred)
        self.assertAlmostEqual(f1, 33 / 60, places=12)
        self.assertTrue(m.reaches([f1])[0])
        self.assertEqual(m.reaches([0.55 - 1e-15, 0.5499, 0.6]).tolist(), [True, False, True])

    def test_quota_per_batch(self):
        rng = np.random.default_rng(4)
        s = rng.dirichlet(np.ones(3), size=9)
        q = m.quota_by_batch(s, np.repeat([0, 1, 2], 3))
        for b in range(3):
            self.assertEqual(sorted(q[3 * b:3 * b + 3].tolist()), [0, 1, 2])


class FoldTest(unittest.TestCase):
    """Fold fitting uses training windows only and is deterministic."""

    @classmethod
    def setUpClass(cls):
        """Build the artificial windows once."""
        cls.X, cls.y, cls.g = _windows()

    def test_feature_shapes(self):
        self.assertEqual(m.LogBandPowers().fit_transform(self.X).shape, (len(self.X), 40))
        self.assertEqual(m.MeanLogSpectrum().fit_transform(self.X).shape, (len(self.X), 79))
        self.assertEqual(m.spectrum_freqs()[[0, -1]].tolist(), [1.0, 40.0])
        cols = sum(len(m.feature_group_columns(k, 10)) for k in m.FEATURE_GROUPS)
        full = call_checked(fit_checked(m.StateFeatures(), self.X, None).transform, self.X)
        self.assertEqual(cols, full.shape[1])
        self.assertEqual(m.FeatureGroupDrop("tan_alpha").transform(full).shape[1], full.shape[1] - 55)

    def test_held_out_windows_do_not_change_other_predictions(self):
        tr = ~np.isin(self.g, ["p2", "p3"])
        te = np.flatnonzero(~tr)
        a = m.fold_components(self.X[tr], self.y[tr], self.X[te])
        X2 = self.X.copy()
        X2[self.g == "p3"] *= 7.0
        b = m.fold_components(X2[tr], self.y[tr], X2[te])
        keep = self.g[te] == "p2"
        for k in ("lr", "svm", "svm_pred", "spectrum"):
            np.testing.assert_array_equal(a[k][keep], b[k][keep])

    def test_training_windows_change_the_fit(self):
        tr = self.g != "p3"
        te = np.flatnonzero(~tr)
        a = m.fold_components(self.X[tr], self.y[tr], self.X[te], spectrum=False)
        X2 = self.X.copy()
        X2[self.g == "p0"] *= 3.0
        b = m.fold_components(X2[tr], self.y[tr], X2[te], spectrum=False)
        self.assertFalse(np.array_equal(a["lr"], b["lr"]))

    def test_determinism(self):
        tr = self.g != "p1"
        te = np.flatnonzero(~tr)
        a = m.fold_components(self.X[tr], self.y[tr], self.X[te])
        b = m.fold_components(self.X[tr], self.y[tr], self.X[te])
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_components_match_model_ids(self):
        tr = self.g != "p0"
        te = np.flatnonzero(~tr)
        comp = m.fold_components(self.X[tr], self.y[tr], self.X[te])
        pred = m.derive_predictions(comp, np.zeros(len(te), dtype=int))
        for k in ("lr_current", "svm_rbf", "blend", "spectrum"):
            model = fit_checked(m.make_model(k), self.X[tr], self.y[tr])
            self.assertEqual(m.class_index(m.predict_windows(model, self.X[te])).tolist(), pred[k].tolist(), k)
        quota = fit_checked(m.make_model("quota"), self.X[tr], self.y[tr])
        self.assertEqual(m.class_index(quota.predict_batch(self.X[te], declared_balanced=True)).tolist(), pred["quota"].tolist())


class StorageTest(unittest.TestCase):
    """Saved models load back with identical outputs and a verified hash."""

    def test_round_trip_and_tamper_check(self):
        X, y, _ = _windows(n_people=3, per_class=2)
        with tempfile.TemporaryDirectory() as d:
            for k in ("lr_current", "blend", "spectrum_quota"):
                model = fit_checked(m.make_model(k), X, y)
                params = m.save_model(model, k, Path(d) / k)
                loaded, p2 = m.load_model(Path(d) / k)
                self.assertEqual(params, p2)
                c1, s1, _ = m.class_scores(model, X)
                c2, s2, _ = m.class_scores(loaded, X)
                np.testing.assert_array_equal(c1, c2)
                np.testing.assert_array_equal(s1, s2)
                self.assertEqual(p2["batch_only"], m.MODEL_INFO[k]["batch_only"])
            with open(Path(d) / "blend" / "model.joblib", "ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                m.load_model(Path(d) / "blend")


class DefaultModelTest(unittest.TestCase):
    """The competition model stays the default everywhere."""

    def test_default_ids_and_parameters(self):
        self.assertEqual(m.DEFAULT_MODEL, "lr_current")
        self.assertEqual(inspect.signature(m.validate).parameters["method"].default, "lr_current")
        self.assertNotIn("method", inspect.signature(m.final).parameters)
        params = m.make_model().get_params()
        self.assertEqual(params["features__kind"], "rel_fbtan")
        self.assertEqual(params["features__shrink"], 0.05)
        self.assertIsNone(params["features__drop_channel"])
        self.assertEqual(params["clf__C"], 0.1)
        self.assertEqual(params["clf__max_iter"], 5000)
        self.assertEqual([s for s, _ in m.make_model().steps], ["features", "scale", "clf"])
        self.assertFalse(m.MODEL_INFO["lr_current"]["experimental"])
        self.assertTrue(all(m.MODEL_INFO[k]["experimental"] for k in m.MODEL_IDS if k != "lr_current"))

    def test_default_predictions_equal_main_pipeline(self):
        X, y, _ = _windows(n_people=3, per_class=2)
        a = fit_checked(m.make_model(), X, y)
        b = fit_checked(m.main_pipeline(), X, y)
        np.testing.assert_array_equal(call_checked(a.predict_proba, X), call_checked(b.predict_proba, X))
        with self.assertRaises(ValueError):
            m.make_model("unknown")


if __name__ == "__main__":
    unittest.main()
