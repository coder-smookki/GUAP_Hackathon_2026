"""Task 3.2 generators, study and dashboard export on artificial data only.

Run with ``python -m unittest discover -s tests`` from the repository root. No
organizer data is read: windows, labels, people and the stand-in ``common.py``
are generated in memory or in a temporary folder.
"""
from __future__ import annotations

import csv
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuroart import SEED
from neuroart import m32_synth as m
from neuroart.data import SCHEME_HBN, ModuleData

FAKE_COMMON = '''"""Artificial stand-in for the organizer common.py used only by tests."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(x):
    """Log power per channel in 8-13 Hz and 13-30 Hz from the FFT of 250-sample windows."""
    f = np.fft.rfftfreq(x.shape[-1], 1 / 125)
    p = np.abs(np.fft.rfft(x)) ** 2
    return np.log(1e-8 + np.hstack([p[..., (f >= a) & (f < b)].sum(-1) for a, b in ((8, 13), (13, 30.1))]))


def model():
    """Standardisation and logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
'''


def fake_windows(n_people: int = 4, per_class: int = 6, seed: int = 0):
    """Windows with a person- and state-specific rhythm and a non-zero mean, for every class of every person."""
    rng = np.random.default_rng(seed)
    t = np.arange(m.N_SAMPLES) / 125
    xs, ys, gs = [], [], []
    for p in range(n_people):
        for si, s in enumerate(m.CLASSES):
            for _ in range(per_class):
                wave = np.sin(2 * np.pi * (6 + 3 * si + p) * t + rng.uniform(0, 2 * np.pi))
                gain = rng.uniform(0.5, 1.5, (10, 1))
                xs.append(rng.standard_normal((10, m.N_SAMPLES)) + 3 * gain * wave + 0.5 * (si + 1))
                ys.append(s)
                gs.append(f"p{p}")
    return np.stack(xs).astype(np.float32), np.array(ys), np.array(gs)


def reference_submitted(x: np.ndarray, y: np.ndarray, seed: int, n: int = m.N_PER_STATE) -> np.ndarray:
    """Independent re-implementation of the submitted generator as of commit e407bb9, used as an oracle."""
    out = []
    for k in np.random.SeedSequence(seed).spawn(3):
        row = []
        for s, r in zip(("rest", "focus"), k.spawn(2)):
            spec = np.fft.rfft(x[y == s])
            rng = np.random.default_rng(r)
            idx = np.concatenate([rng.permutation(len(spec)) for _ in range(-(-n // len(spec)))])[:n]
            ph = np.exp(2j * np.pi * rng.random((n, 1, spec.shape[-1])))
            ph[..., [0, -1]] = 1
            row.append(np.fft.irfft(spec[idx] * ph, n=m.N_SAMPLES).astype(np.float32))
        out.append(row)
    return np.array(out, dtype=np.float32)


def _rest_focus(x, y, g):
    """Rest and focus rows only."""
    k = np.isin(y, m.STATES)
    return x[k], y[k], g[k]


class GeneratorShapeTest(unittest.TestCase):
    """Every generator returns three float32 batches in the order rest, focus with donors of the right state."""

    def test_shape_dtype_order(self):
        x, y, g = _rest_focus(*fake_windows())
        self.assertEqual(m.STATES, ("rest", "focus"))
        for gen in m.GENERATORS:
            b, d = m.make_batches(gen, x, y, g, 3)
            self.assertEqual(b.shape, (3, 2, m.N_PER_STATE, 10, m.N_SAMPLES), gen)
            self.assertEqual(b.dtype, np.float32, gen)
            self.assertTrue(np.isfinite(b).all(), gen)
            for si, s in enumerate(m.STATES):
                self.assertTrue(np.all(y[d[:, si]] == s), gen)

    def test_three_batches_differ(self):
        x, y, g = _rest_focus(*fake_windows())
        for gen in m.GENERATORS:
            b, _ = m.make_batches(gen, x, y, g, 5)
            self.assertFalse(np.array_equal(b[0], b[1]), gen)
            self.assertFalse(np.array_equal(b[1], b[2]), gen)


class EdgeBinTest(unittest.TestCase):
    """DC and Nyquist bins keep their real donor values; phase factors there are exactly 1."""

    def test_phase_factors(self):
        ph = m.random_phases(np.random.default_rng(0), (4, 3, 1, 126))
        self.assertTrue(np.all(ph[..., 0] == 1) and np.all(ph[..., -1] == 1))
        self.assertTrue(np.allclose(np.abs(ph), 1))
        self.assertGreater(np.abs(np.angle(ph[..., 1:-1])).mean(), 0.5)

    def test_phase_surrogate_keeps_edges_amplitudes_and_cross_spectrum(self):
        x, y, g = _rest_focus(*fake_windows())
        b, d = m.make_batches("phase_surrogate", x, y, g, 1)
        out = np.fft.rfft(b.reshape(-1, 10, m.N_SAMPLES).astype(float))
        src = np.fft.rfft(x[d.reshape(-1)].astype(float))
        tol = 1e-3 * np.abs(src).max()
        self.assertTrue(np.allclose(out[..., 0], src[..., 0], atol=tol))
        self.assertTrue(np.allclose(out[..., -1], src[..., -1], atol=tol))
        self.assertTrue(np.allclose(np.abs(out), np.abs(src), atol=tol))
        cross_out = out[:, 0] * out[:, 5].conj()
        cross_src = src[:, 0] * src[:, 5].conj()
        self.assertTrue(np.allclose(cross_out, cross_src, atol=tol * np.abs(src).max()))

    def test_mixes_keep_weighted_edges(self):
        x, y, g = _rest_focus(*fake_windows())
        spec = np.fft.rfft(x.astype(float))
        tol = 1e-3 * np.abs(spec).max()
        for gen in ("mix3_people", "mix2_people", "mix_bk"):
            b, d = m.make_batches(gen, x, y, g, 2)
            out = np.fft.rfft(b.reshape(-1, 10, m.N_SAMPLES).astype(float))
            dd = d.reshape(-1, d.shape[-1])
            if gen == "mix_bk":
                amp = np.sqrt(np.array(m.BK_WEIGHTS))
            else:
                amp = np.full(dd.shape[1], 1 / np.sqrt(dd.shape[1]))
            for edge in (0, -1):
                want = (amp[None, :, None] * spec[dd][..., edge]).sum(1)
                self.assertTrue(np.allclose(out[..., edge], want, atol=tol), f"{gen} bin {edge}")
                self.assertTrue(np.allclose(out[..., edge].imag, 0, atol=tol), f"{gen} bin {edge}")


class DonorTest(unittest.TestCase):
    """Donors come only from the training rows of a fold and from the state being generated."""

    def test_fold_donors(self):
        x, y, g = fake_windows(n_people=5)
        held = g == "p2"
        train = ~held
        train[np.flatnonzero(train)[::7]] = False
        for gen in m.GENERATORS:
            b, d = m.fold_batches(gen, x, y, g, train, 11)
            self.assertEqual(b.shape, (3, 2, m.N_PER_STATE, 10, m.N_SAMPLES))
            self.assertTrue(np.all(train[d]), gen)
            self.assertFalse(np.any(held[d]), gen)
            for si, s in enumerate(m.STATES):
                self.assertTrue(np.all(y[d[:, si]] == s), gen)

    def test_people_mixes_use_different_people(self):
        x, y, g = _rest_focus(*fake_windows(n_people=4))
        for gen, k in (("mix3_people", 3), ("mix2_people", 2)):
            _, d = m.make_batches(gen, x, y, g, 4)
            people = g[d.reshape(-1, k)]
            self.assertTrue(all(len(set(r)) == k for r in people), gen)

    def test_neighbours(self):
        x, y, _ = fake_windows(n_people=4)
        pool = x[y == "rest"]
        gen = m.NeighbourMix(pool, np.zeros(len(pool)))
        s = m.spectral_signature(np.fft.rfft(pool))
        self.assertEqual(s.shape, (len(pool), 10 * len(m.SIGNATURE_BANDS)))
        z = (s - s.mean(0)) / (s.std(0) + 1e-9)
        dist = np.sqrt(((z[:, None] - z[None]) ** 2).sum(-1))
        self.assertEqual(gen.near.shape, (len(pool), m.N_NEAR))
        for i, row in enumerate(gen.near):
            self.assertNotIn(i, row)
            others = np.setdiff1d(np.delete(np.arange(len(pool)), i), row)
            self.assertLessEqual(dist[i, row].max(), dist[i, others].min() + 1e-9)
        _, donors = gen.sample(np.random.default_rng(0), 40)
        for main, a, b in donors:
            self.assertIn(a, gen.near[main])
            self.assertIn(b, gen.near[main])
            self.assertNotEqual(a, b)
        self.assertEqual(sorted(donors[: len(pool), 0]), list(range(len(pool))))

    def test_too_few_donors(self):
        x, y, _ = fake_windows(n_people=1, per_class=2)
        with self.assertRaises(ValueError):
            m.NeighbourMix(x[y == "rest"], np.zeros(2))


class PairMixTest(unittest.TestCase):
    """mix2_094 and its ablations: format, donors, edge bins, weights and the 150 uV clip."""

    def test_shape_dtype_and_fold_donors(self):
        x, y, g = fake_windows(n_people=5)
        held = g == "p1"
        for gen in ("mix2_094", "mix2_094_noclip", "mix2_094_single"):
            b, d = m.fold_batches(gen, x, y, g, ~held, 7)
            self.assertEqual(b.shape, (3, 2, m.N_PER_STATE, 10, m.N_SAMPLES), gen)
            self.assertEqual(b.dtype, np.float32, gen)
            self.assertEqual(d.shape, (3, 2, m.N_PER_STATE, 2), gen)
            self.assertFalse(np.any(held[d]), gen)
            for si, s in enumerate(m.STATES):
                self.assertTrue(np.all(y[d[:, si]] == s), gen)
            self.assertTrue(np.all(g[d[..., 0]] != g[d[..., 1]]), gen)
            pool = np.flatnonzero(~held & (y == "rest"))
            self.assertEqual(sorted(d[0, 0, : len(pool), 0]), sorted(pool), gen)

    def test_edges_weights_and_shared_stream(self):
        x, y, g = _rest_focus(*fake_windows())
        b, d = m.make_batches("mix2_094", x, y, g, 2)
        b1, d1 = m.make_batches("mix2_094_single", x, y, g, 2)
        self.assertTrue(np.array_equal(d, d1))
        self.assertLess(np.abs(b).max(), m.CLIP_UV)
        centred = x.astype(float) - x.astype(float).mean(-1, keepdims=True)
        spec = np.fft.rfft(centred)
        dd = d.reshape(-1, 2)
        out = np.fft.rfft(b.reshape(-1, 10, m.N_SAMPLES).astype(float))
        tol = 1e-3 * np.abs(spec).max()
        amp = np.sqrt(np.array(m.PAIR_WEIGHTS))
        self.assertTrue(np.allclose(out[..., 0], 0, atol=tol))
        want = (amp[None, :, None] * spec[dd][..., -1]).sum(1)
        self.assertTrue(np.allclose(out[..., -1], want, atol=tol))
        self.assertTrue(np.allclose(out[..., -1].imag, 0, atol=tol))
        one = np.fft.rfft(b1.reshape(-1, 10, m.N_SAMPLES).astype(float))
        self.assertTrue(np.allclose(np.abs(one), np.abs(spec[dd[:, 0]]), atol=tol))
        p = np.abs(out[..., 1:-1]) ** 2
        self.assertGreater(np.median(np.abs(p - np.abs(one[..., 1:-1]) ** 2) / (p + 1e-9)), 0.01)

    def test_clip(self):
        x, y, g = _rest_focus(*fake_windows())
        x = x * 60
        a, _ = m.make_batches("mix2_094", x, y, g, 4)
        c, _ = m.make_batches("mix2_094_noclip", x, y, g, 4)
        self.assertLessEqual(np.abs(a).max(), m.CLIP_UV)
        self.assertGreater(np.abs(c).max(), m.CLIP_UV)
        inside = np.abs(c) < m.CLIP_UV
        self.assertTrue(np.array_equal(a[inside], c[inside]))
        self.assertTrue(np.all(a[~inside] == np.sign(c[~inside]) * np.float32(m.CLIP_UV)))

    def test_too_few_donors(self):
        with self.assertRaises(ValueError):
            m.WeightedPairMix(np.zeros((1, 10, m.N_SAMPLES)), np.zeros(1))


class SeedTest(unittest.TestCase):
    """Generation is a function of the seed."""

    def test_determinism(self):
        x, y, g = _rest_focus(*fake_windows())
        for gen in m.GENERATORS:
            a, da = m.make_batches(gen, x, y, g, 42)
            b, db = m.make_batches(gen, x, y, g, 42)
            c, _ = m.make_batches(gen, x, y, g, 43)
            self.assertTrue(np.array_equal(a, b) and np.array_equal(da, db), gen)
            self.assertFalse(np.array_equal(a, c), gen)


class DefaultTest(unittest.TestCase):
    """The submitted generator, its seed and the default validation path are unchanged."""

    def test_default_generator_matches_oracle(self):
        x, y, g = _rest_focus(*fake_windows())
        self.assertEqual(m.DEFAULT_GENERATOR, "phase_surrogate")
        self.assertEqual(SEED, 20261219)
        self.assertEqual(m.METHODS["submitted"], m.DEFAULT_GENERATOR)
        for seed in (SEED, 0):
            b, _ = m.make_batches(m.DEFAULT_GENERATOR, x, y, g, seed)
            self.assertTrue(np.array_equal(b, reference_submitted(x, y, seed)))

    def test_validate_default(self):
        p = inspect.signature(m.validate).parameters
        self.assertIn("method", p)
        self.assertIsNone(p["method"].default)
        self.assertEqual(m.LEGACY_COMPARED, ("phase_surrogate", "mix3_people"))
        self.assertIn("make_batches(DEFAULT_GENERATOR", inspect.getsource(m.final))

    def test_method_names(self):
        self.assertEqual(m.resolve_method("mix_bk"), "mix_bk")
        self.assertEqual(m.resolve_method("two_donor"), "mix2_people")
        self.assertEqual(m.method_id("phase_surrogate"), "submitted")
        for name in ("mix2_094", "mix2_094_noclip", "mix2_094_single"):
            self.assertEqual(m.resolve_method(name), name)
            self.assertEqual(m.method_id(name), name)
            self.assertIn(name, m.METHOD_NAMES)
        self.assertNotIn("mix2_094_noclip", m.STUDY_METHODS)
        with self.assertRaises(ValueError):
            m.resolve_method("unknown")


def _fake_module(root: Path) -> Path:
    """Module-3-like folder: 3 train people and 2 validation people, 5 windows per class each."""
    folder = root / "03"
    (folder / "data").mkdir(parents=True)
    (folder / "common.py").write_text(FAKE_COMMON, encoding="utf-8")
    x, y, g = fake_windows(n_people=5, per_class=5, seed=1)
    rows = []
    for i, (w, s, p) in enumerate(zip(x, y, g)):
        key = f"{i:012x}"
        np.savez(folder / "data" / f"{key}.npz", x=w, fs=np.int64(125), units=np.array("uV"), channels=np.array(SCHEME_HBN))
        rows.append([key, "validation" if p in ("p3", "p4") else "train", s, p])
    with open(folder / "states.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["window_id", "split", "state", "group"])
        wr.writerows(rows)
    return folder


class StudyExportTest(unittest.TestCase):
    """The study runs end to end on artificial data and the dashboard export follows the contract."""

    def test_study_and_stand_schema(self):
        with tempfile.TemporaryDirectory() as t:
            md = ModuleData(_fake_module(Path(t)))
            res = m.study(md, seeds=(0, 1), fixed_seed=SEED, n_jobs=1)
            self.assertEqual(res["methods"], list(m.STUDY_METHODS))
            self.assertEqual(res["data"]["train_people"], 3)
            self.assertEqual(res["data"]["validation_people"], 2)
            m.write_study(res, Path(t) / "results.json", Path(t) / "synth.json")
            s = json.loads((Path(t) / "synth.json").read_text(encoding="utf-8"))
            json.dumps(s, allow_nan=False)
            json.loads((Path(t) / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(s["jury_protocol"], "неизвестен")
        self.assertEqual(s["criterion"], m.CRITERION)
        ids = [x["id"] for x in s["methods"]]
        self.assertEqual(ids, ["submitted", "mix3", "two_donor", "mix_bk", "mix2_094"])
        self.assertEqual([x["selected"] for x in s["methods"]], [True, False, False, False, False])
        self.assertEqual(s["methods"][3]["name"], "Смесь трёх доноров (2 из 9 ближайших)")
        self.assertEqual(s["methods"][-1]["name"], m.METHOD_NAMES["mix2_094"])
        self.assertTrue(s["methods"][-1]["experimental"])
        for i in ids:
            self.assertEqual(s["fixed"][i]["seed"], SEED)
            self.assertTrue({"jsd", "acc", "ba", "df1", "movie_delta"} <= set(s["fixed"][i]))
            self.assertEqual([r["seed"] for r in s["seeds"][i]], [0, 1])
            self.assertTrue({"jsd_mean", "acc_mean", "df1_median", "df1_mean", "df1_sd", "pos", "of", "accepted"} <= set(s["summary"][i]))
            self.assertEqual(s["summary"][i]["of"], 2)
            self.assertIsInstance(s["summary"][i]["accepted"], bool)
            self.assertEqual(len(s["spectra"][i]["rest"]), 79)
            self.assertEqual(np.array(s["coupling"][i]["focus"]).shape, (10, 10))
            self.assertTrue({"max_circ_corr_median", "max_circ_corr_max", "duplicates"} <= set(s["closeness"][i]))
            self.assertEqual(s["closeness"][i]["duplicates"], 0)
            self.assertTrue(s["closeness"][i]["donors_same_state_train_only"])
        self.assertFalse(s["summary"]["submitted"]["accepted"])
        self.assertEqual(s["states"], ["rest", "focus"])
        self.assertEqual(s["channels"], list(SCHEME_HBN))
        self.assertEqual(s["thresholds"], {"jsd": 0.02, "acc": 0.55})
        self.assertEqual(s["freq"], s["spectra"]["freq"])
        for x in s["methods"]:
            self.assertIsInstance(x["verdict"], str)
            self.assertEqual(x["verdict"], s["summary"][x["id"]]["verdict"])
            self.assertTrue(x["verdict"].startswith(("Сданный", "Принят", "Не принят")))
        self.assertEqual(len(s["spectra"]["freq"]), 79)
        self.assertEqual((s["spectra"]["freq"][0], s["spectra"]["freq"][-1]), (1.0, 40.0))
        self.assertEqual(s["coupling"]["channels"], list(SCHEME_HBN))
        self.assertEqual(np.array(s["coupling"]["real"]["rest"]).shape, (10, 10))


if __name__ == "__main__":
    unittest.main()
