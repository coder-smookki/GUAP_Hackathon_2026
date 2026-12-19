"""Task 3.2: synthetic rest and focus EEG windows and their evaluation.

The main generator is a multivariate phase surrogate fitted on train windows
only: every synthetic window takes the Fourier amplitudes and the inter-channel
phase differences of one train donor of the same state, and one fresh random
phase per frequency, shared by the donor's ten channels; the DC and Nyquist
bins are left unchanged. Each batch uses every donor once in a new random
order. The comparison generator sums three donors of the same state from three
different people, each with its own random phases, divided by sqrt(3).

Experimental generators, selectable by name and never used by ``final``:
``mix2_people`` is the same mix with two donors from two people divided by
sqrt(2); ``mix_bk`` takes every donor once per batch as the main donor and adds
two of its nine nearest donors of the same state, picked at random. Nearness
is the Euclidean distance between per-channel log band powers (1-4, 4-8, 8-13,
13-20, 20-30 and 30-40 Hz from the Fourier amplitudes) z-scored over the
donor pool. The complex spectra are summed with amplitude weights sqrt(0.75),
sqrt(0.15) and sqrt(0.10), each donor with its own random phases shared by its
channels. ``mix2_094`` mean-centres every donor per channel, takes the main
donor from a fresh permutation as the submitted generator does and a second
donor of the same state from another person, gives each its own random phases
shared by its channels, sums the spectra with amplitude weights sqrt(0.94) and
sqrt(0.06) and clips the result to +-150 uV; ``mix2_094_noclip`` (no clip) and
``mix2_094_single`` (weights 1 and 0) are its one-factor ablations with the
same random stream. In every generator the phase factors of the DC and Nyquist
bins are 1, so these bins stay real.

Evaluation follows README of module 3: JSD (base 2, 79 bins 1..40 Hz) between
normalised mean PSDs, a real-versus-synthetic discriminator (common.model on
20 log band powers and 45 channel correlations), and the change of three-class
F1-macro after adding batch 1 with common.features and common.model. Protocols:
train to validation (pilot), leave-one-person-out over the 11 train people with
the generator refitted inside each split, and a discriminator trained on
control people only. Copy checks measure closeness of synthetic windows to the
train windows.

``study`` runs the pre-registered comparison of all generators over seeds
0-29 and the fixed seed on identical data: the audit protocol on the three
validation people (Acc on 30 real and 30 synthetic windows, balanced accuracy
on 30 real and 110 synthetic) and leave-one-person-out over the train people.
``stand_export`` turns its result into the dashboard data file.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.signal import welch
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import confusion_matrix, f1_score

from . import SEED
from .data import FS, SCHEME_HBN, ModuleData
from .guard import FinalRun, code_version, environment, now_msk, write_json
from .numerics import assert_finite, call_checked, fit_checked
from .organizer import common_digest, load_common

STATES = ("rest", "focus")
CLASSES = ("rest", "focus", "movie")
N_PER_STATE = 55
N_SAMPLES = 250
VALIDATION_SEEDS = tuple(range(10))
STUDY_SEEDS = tuple(range(30))
IU = np.triu_indices(10, 1)
DEFAULT_GENERATOR = "phase_surrogate"
LEGACY_COMPARED = ("phase_surrogate", "mix3_people")
BK_WEIGHTS = (0.75, 0.15, 0.10)
PAIR_WEIGHTS = (0.94, 0.06)
CLIP_UV = 150.0
N_NEAR = 9
SIGNATURE_BANDS = ((1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 40))
JURY_PROTOCOL = "неизвестен"
CRITERION = ("A generator is accepted as an improvement over the submitted one (phase_surrogate) only if all hold "
             "under the fixed protocol, seeds 0-29 on identical data: (1) median over seeds of dF1 on the 3 validation "
             "people is strictly higher than the submitted generator's median; (2) median over seeds of pooled dF1 in "
             "leave-one-person-out over the 11 train people (generator refitted without the held-out person) is strictly "
             "higher than the submitted generator's median; (3) mean JSD over seeds <= 0.02; (4) mean Acc 30+30 over "
             "seeds <= 0.55; (5) 0 exact duplicates among the 330 windows and against train at seed 20261219. "
             "Seed 20261219 is reported but not used for the decision. The submitted generator stays the default for "
             "reproducing the hand-in whatever the outcome. Written before the first run of the new generators.")
JSD_MAX = 0.02
ACC_MAX = 0.55


def random_phases(rng: np.random.Generator, shape) -> np.ndarray:
    """Phase factors exp(2*pi*i*u), u uniform on [0, 1), last axis = frequency; DC and Nyquist factors are 1.

    N_SAMPLES is even, so the last rfft bin is the Nyquist bin and both edge
    bins of a real window are real; a factor of 1 keeps them real.
    """
    ph = np.exp(2j * np.pi * rng.random(shape))
    ph[..., [0, -1]] = 1
    return ph


class PhaseSurrogate:
    """Multivariate phase surrogate of train donors of one state."""

    name = "phase_surrogate"

    def __init__(self, pool: np.ndarray, groups: np.ndarray):
        self.spec = np.fft.rfft(np.asarray(pool))
        self.groups = np.asarray(groups)

    def sample(self, rng: np.random.Generator, n: int):
        """Return n windows and the donor index of each (one row per donor in the list)."""
        size = len(self.spec)
        idx = np.concatenate([rng.permutation(size) for _ in range(-(-n // size))])[:n]
        ph = random_phases(rng, (n, 1, self.spec.shape[-1]))
        x = np.fft.irfft(self.spec[idx] * ph, n=N_SAMPLES).astype(np.float32)
        return x, idx[:, None]


class ThreePersonMix:
    """Sum of three donors of one state from three different people with independent phases."""

    name = "mix3_people"

    def __init__(self, pool: np.ndarray, groups: np.ndarray, k: int = 3):
        self.spec = np.fft.rfft(np.asarray(pool))
        self.groups = np.asarray(groups)
        self.k = k

    def sample(self, rng: np.random.Generator, n: int):
        """Return n windows and the k donor indices of each."""
        people = np.unique(self.groups)
        out = np.zeros((n, 10, self.spec.shape[-1]), complex)
        donors = np.zeros((n, self.k), int)
        for i in range(n):
            chosen = rng.choice(people, size=min(self.k, len(people)), replace=False)
            for j, g in enumerate(chosen):
                d = rng.choice(np.flatnonzero(self.groups == g))
                donors[i, j] = d
                ph = random_phases(rng, (1, self.spec.shape[-1]))
                out[i] += self.spec[d] * ph / np.sqrt(len(chosen))
        return np.fft.irfft(out, n=N_SAMPLES).astype(np.float32), donors


class TwoPersonMix(ThreePersonMix):
    """Sum of two donors of one state from two different people with independent phases, divided by sqrt(2)."""

    name = "mix2_people"

    def __init__(self, pool: np.ndarray, groups: np.ndarray, k: int = 2):
        super().__init__(pool, groups, k)


def spectral_signature(spec: np.ndarray) -> np.ndarray:
    """Per-channel log band powers (SIGNATURE_BANDS) from rfft coefficients of 250-sample windows, one row per window."""
    f = np.fft.rfftfreq(N_SAMPLES, 1 / FS)
    p = np.abs(spec) ** 2
    bands = np.stack([p[..., (f >= a) & (f < b)].sum(-1) for a, b in SIGNATURE_BANDS], -1)
    return np.log(bands + 1e-12).reshape(len(spec), -1)


def nearest_donors(spec: np.ndarray, k: int) -> np.ndarray:
    """For each window, the k nearest other windows by Euclidean distance of z-scored spectral signatures."""
    s = spectral_signature(spec)
    z = (s - s.mean(0)) / (s.std(0) + 1e-9)
    d = ((z[:, None] - z[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


class NeighbourMix:
    """Main donor plus two of its nine spectrally nearest donors of the same state, power weights 0.75, 0.15, 0.10."""

    name = "mix_bk"

    def __init__(self, pool: np.ndarray, groups: np.ndarray, k_near: int = N_NEAR, weights=BK_WEIGHTS):
        self.spec = np.fft.rfft(np.asarray(pool))
        self.groups = np.asarray(groups)
        if len(self.spec) < 3:
            raise ValueError("mix_bk needs at least three donors of a state")
        self.near = nearest_donors(self.spec, min(k_near, len(self.spec) - 1))
        self.amp = np.sqrt(np.asarray(weights, dtype=float))

    def sample(self, rng: np.random.Generator, n: int):
        """Return n windows and the three donor indices of each (main donor first, then weights 0.15 and 0.10)."""
        size = len(self.spec)
        idx = np.concatenate([rng.permutation(size) for _ in range(-(-n // size))])[:n]
        pick = np.stack([rng.choice(self.near.shape[1], size=2, replace=False) for _ in range(n)])
        donors = np.c_[idx, self.near[idx[:, None], pick]]
        ph = random_phases(rng, (n, len(self.amp), 1, self.spec.shape[-1]))
        mix = (self.amp[None, :, None, None] * self.spec[donors] * ph).sum(1)
        return np.fft.irfft(mix, n=N_SAMPLES).astype(np.float32), donors


class WeightedPairMix:
    """Two mean-centred donors of one state with independent phases, power weights 0.94 and 0.06, clipped to +-150 uV.

    The main donor comes from a fresh permutation of the pool, as in the
    submitted generator; the second donor is drawn from windows of another
    person (any other window if the pool has one person only).
    """

    name = "mix2_094"
    weights = PAIR_WEIGHTS
    clip = CLIP_UV

    def __init__(self, pool: np.ndarray, groups: np.ndarray):
        a = np.asarray(pool, dtype=float)
        self.spec = np.fft.rfft(a - a.mean(-1, keepdims=True))
        self.groups = np.asarray(groups)
        if len(self.spec) < 2:
            raise ValueError(f"{self.name} needs at least two donors of a state")
        self.amp = np.sqrt(np.asarray(self.weights, dtype=float))

    def second_donor(self, rng: np.random.Generator, main: int) -> int:
        """A donor of another person than ``main``, or any other donor when the pool holds one person."""
        other = np.flatnonzero(self.groups != self.groups[main])
        if len(other) == 0:
            other = np.delete(np.arange(len(self.spec)), main)
        return int(rng.choice(other))

    def sample(self, rng: np.random.Generator, n: int):
        """Return n windows and the two donor indices of each (main donor first)."""
        size = len(self.spec)
        idx = np.concatenate([rng.permutation(size) for _ in range(-(-n // size))])[:n]
        donors = np.c_[idx, [self.second_donor(rng, d) for d in idx]]
        ph = random_phases(rng, (n, 2, 1, self.spec.shape[-1]))
        x = np.fft.irfft((self.amp[None, :, None, None] * self.spec[donors] * ph).sum(1), n=N_SAMPLES)
        if self.clip is not None:
            x = np.clip(x, -self.clip, self.clip)
        return x.astype(np.float32), donors


class WeightedPairMixNoClip(WeightedPairMix):
    """Ablation of mix2_094 without the +-150 uV clip; same random stream."""

    name = "mix2_094_noclip"
    clip = None


class WeightedPairMixSingle(WeightedPairMix):
    """Ablation of mix2_094 with amplitude weights 1 and 0: one centred donor, clipped; same random stream."""

    name = "mix2_094_single"
    weights = (1.0, 0.0)


GENERATORS = {"phase_surrogate": PhaseSurrogate, "mix3_people": ThreePersonMix,
              "mix2_people": TwoPersonMix, "mix_bk": NeighbourMix, "mix2_094": WeightedPairMix,
              "mix2_094_noclip": WeightedPairMixNoClip, "mix2_094_single": WeightedPairMixSingle}
METHODS = {"submitted": "phase_surrogate", "mix3": "mix3_people", "two_donor": "mix2_people", "mix_bk": "mix_bk",
           "mix2_094": "mix2_094", "mix2_094_noclip": "mix2_094_noclip", "mix2_094_single": "mix2_094_single"}
STUDY_METHODS = ("submitted", "mix3", "two_donor", "mix_bk", "mix2_094")
METHOD_NAMES = {"submitted": "Сданный генератор (seed 20261219)",
                "mix3": "Смесь трёх доноров от трёх людей",
                "two_donor": "Смесь двух доноров от двух людей",
                "mix_bk": "Смесь трёх доноров (2 из 9 ближайших)",
                "mix2_094": "Смесь двух доноров с весами 0,94 и 0,06, ограничение 150 мкВ",
                "mix2_094_noclip": "Абляция: смесь 0,94 и 0,06 без ограничения 150 мкВ",
                "mix2_094_single": "Абляция: один донор (веса 1 и 0), центрирование и ограничение 150 мкВ"}


def resolve_method(method: str) -> str:
    """Generator name for a method id (METHODS) or a generator name."""
    if method in METHODS:
        return METHODS[method]
    if method in GENERATORS:
        return method
    raise ValueError(f"unknown synthesis method {method!r}; choose from {sorted({*METHODS, *GENERATORS})}")


def method_id(method: str) -> str:
    """Method id (METHODS key) for a method id or a generator name."""
    gen = resolve_method(method)
    return next(k for k, v in METHODS.items() if v == gen)


def make_batches(gen_name: str, x: np.ndarray, y: np.ndarray, g: np.ndarray, seed: int, n: int = N_PER_STATE):
    """Three independent batches x two states x n windows; donor indices refer to rows of x."""
    batches, donors = [], []
    for k in np.random.SeedSequence(seed).spawn(3):
        row, drow = [], []
        for s, r in zip(STATES, k.spawn(2)):
            m = np.flatnonzero(y == s)
            gen = GENERATORS[gen_name](x[m], g[m])
            xs, d = gen.sample(np.random.default_rng(r), n)
            row.append(xs)
            drow.append(m[d])
        batches.append(row)
        donors.append(drow)
    b = np.array(batches, dtype=np.float32)
    assert_finite(b, name="synthetic")
    return b, np.array(donors)


def fold_batches(gen_name: str, x: np.ndarray, y: np.ndarray, g: np.ndarray, train, seed: int, n: int = N_PER_STATE):
    """Batches whose donors are the rest and focus rows of the training part only; donor indices refer to rows of x."""
    rows = np.flatnonzero(np.asarray(train, dtype=bool) & np.isin(y, STATES))
    b, d = make_batches(gen_name, x[rows], y[rows], g[rows], seed, n)
    return b, rows[d]


@lru_cache(maxsize=4)
def _common(module_dir: str):
    """Organizer common.py of module 3, cached per process."""
    return load_common(module_dir)


def disc_features(common, a: np.ndarray) -> np.ndarray:
    """20 log band powers (common.features) and 45 channel correlations."""
    return np.c_[common.features(a), np.stack([np.corrcoef(t)[IU] for t in a])]


def mean_psd(a: np.ndarray) -> np.ndarray:
    """Mean Welch PSD over windows and channels, 1.0..40.0 Hz in 0.5 Hz steps (79 bins)."""
    return welch(a, FS, nperseg=250)[1].mean((0, 1))[2:81]


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence with base-2 logarithm of two normalised spectra."""
    return float(jensenshannon(p, q, base=2) ** 2)


def circ_max_corr(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """For each window of a, the maximum over references and circular shifts of the multichannel normalised correlation."""
    a0 = a - a.mean(-1, keepdims=True)
    r0 = ref - ref.mean(-1, keepdims=True)
    fa, fr = np.fft.rfft(a0), np.fft.rfft(r0)
    nr = np.sqrt((r0 ** 2).sum((1, 2)))
    out = np.empty(len(a))
    for i in range(len(a)):
        cc = np.fft.irfft(np.einsum("cf,ncf->nf", fa[i], fr.conj()), n=a.shape[-1])
        out[i] = (cc.max(-1) / (np.sqrt((a0[i] ** 2).sum()) * nr)).max()
    return out


def copy_checks(common, synth: np.ndarray, train_rf: np.ndarray, real_other: np.ndarray) -> dict:
    """Closeness of synthetic windows to train: exact copies, raw circular correlation, feature-space distances."""
    flat_s = synth.reshape(len(synth), -1)
    flat_t = train_rf.reshape(len(train_rf), -1)
    exact = int(sum(np.any(np.all(np.isclose(fs, flat_t, atol=1e-6), axis=1)) for fs in flat_s))
    raw_syn = circ_max_corr(synth, train_rf)
    raw_real = circ_max_corr(real_other, train_rf)
    ftr = disc_features(common, train_rf)
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-9
    zt = (ftr - mu) / sd
    zs = (disc_features(common, synth) - mu) / sd
    zr = (disc_features(common, real_other) - mu) / sd
    nn_s = np.sqrt(((zs[:, None] - zt[None]) ** 2).sum(-1)).min(1)
    nn_r = np.sqrt(((zr[:, None] - zt[None]) ** 2).sum(-1)).min(1)
    return {"exact_copies": exact, "raw_circular_corr_median_synthetic": float(np.median(raw_syn)),
            "raw_circular_corr_max_synthetic": float(raw_syn.max()),
            "raw_circular_corr_median_real_other_people": float(np.median(raw_real)),
            "feature_nn_distance_ratio": float(np.median(nn_s) / np.median(nn_r)),
            "share_closer_than_any_real": float(np.mean(nn_s < nn_r.min()))}


def evaluate(module_dir: str, gen_name: str, xtr, ytr, gtr, xte, yte, seed: int) -> dict:
    """One split and one seed: generate batches and compute all metrics on that split."""
    common = _common(module_dir)
    rf = ytr != "movie"
    b, _ = make_batches(gen_name, xtr[rf], ytr[rf], gtr[rf], seed)
    a1 = b[0].reshape(-1, 10, N_SAMPLES)
    lab = np.repeat(STATES, N_PER_STATE)
    base = fit_checked(common.model(), common.features(xtr), ytr)
    aug = fit_checked(common.model(), common.features(np.vstack([xtr, a1])), np.r_[ytr, lab])
    pb = call_checked(base.predict, common.features(xte))
    pa = call_checked(aug.predict, common.features(xte))
    real_rf = xtr[rf]
    dclf = fit_checked(common.model(), disc_features(common, np.vstack([real_rf, b[1].reshape(-1, 10, N_SAMPLES)])),
                       np.repeat([0, 1], [len(real_rf), 2 * N_PER_STATE]))
    te_rf = xte[yte != "movie"]
    nrest = int((yte[yte != "movie"] == "rest").sum())
    syn_te = np.vstack([b[2, 0, :nrest], b[2, 1, : len(te_rf) - nrest]])
    dpred = call_checked(dclf.predict, disc_features(common, np.vstack([te_rf, syn_te])))
    dtrue = np.repeat([0, 1], [len(te_rf), len(syn_te)])
    return {"gen": gen_name, "seed": seed, "yte": yte.tolist(), "pb": pb.tolist(), "pa": pa.tolist(),
            "dpred": np.asarray(dpred).tolist(), "dtrue": dtrue.tolist(),
            "psd_real": {s: mean_psd(xte[yte == s]).tolist() for s in STATES},
            "psd_syn": {s: mean_psd(b[2, i]).tolist() for i, s in enumerate(STATES)}}


def summarise(results: list[dict]) -> dict:
    """Pool predictions over held-out people per seed, then mean, sd, min and max over seeds."""
    by_seed: dict = {}
    for r in results:
        by_seed.setdefault(r["seed"], []).append(r)
    per_seed = []
    for seed, rs in sorted(by_seed.items()):
        yte = sum((r["yte"] for r in rs), [])
        pb = sum((r["pb"] for r in rs), [])
        pa = sum((r["pa"] for r in rs), [])
        fb = f1_score(yte, pb, labels=list(CLASSES), average=None)
        fa = f1_score(yte, pa, labels=list(CLASSES), average=None)
        cb = confusion_matrix(yte, pb, labels=list(CLASSES))
        ca = confusion_matrix(yte, pa, labels=list(CLASSES))
        dp = np.array(sum((r["dpred"] for r in rs), []))
        dt = np.array(sum((r["dtrue"] for r in rs), []))
        real = {s: np.mean([r["psd_real"][s] for r in rs], 0) for s in STATES}
        syn = {s: np.mean([r["psd_syn"][s] for r in rs], 0) for s in STATES}
        per_person = [f1_score(r["yte"], r["pa"], labels=list(CLASSES), average="macro")
                      - f1_score(r["yte"], r["pb"], labels=list(CLASSES), average="macro") for r in rs]
        per_seed.append({"seed": seed, "F1_base": float(fb.mean()), "F1_aug": float(fa.mean()), "dF1": float(fa.mean() - fb.mean()),
                         **{f"dF1_{c}": float(fa[i] - fb[i]) for i, c in enumerate(CLASSES)},
                         "movie_recall_base": float(cb[2, 2] / cb[2].sum()), "movie_recall_aug": float(ca[2, 2] / ca[2].sum()),
                         "movie_to_focus_base": int(cb[2, 1]), "movie_to_focus_aug": int(ca[2, 1]),
                         "disc_acc": float(np.mean(dp == dt)), "JSD": float(np.mean([jsd(real[s], syn[s]) for s in STATES])),
                         "dF1_person_sd": float(np.std(per_person)) if len(rs) > 1 else None})
    keys = [k for k in per_seed[0] if k != "seed" and per_seed[0][k] is not None]
    agg = {k: {"mean": float(np.mean([p[k] for p in per_seed])), "sd": float(np.std([p[k] for p in per_seed])),
               "min": float(np.min([p[k] for p in per_seed])), "max": float(np.max([p[k] for p in per_seed]))} for k in keys}
    return {"seeds": [p["seed"] for p in per_seed], "aggregate": agg, "per_seed": per_seed}


def control_protocol(common, b: np.ndarray, xv: np.ndarray, gv: np.ndarray) -> float:
    """Discriminator trained and tested on control people only, leave-one-person-out; returns pooled accuracy."""
    hits = []
    for p in np.unique(gv):
        tr_real, te_real = xv[gv != p], xv[gv == p]
        n = len(tr_real)
        syn_tr = np.vstack([b[1, 0, : n // 2], b[1, 1, : n - n // 2]])
        syn_te = np.vstack([b[2, 0, : len(te_real) // 2], b[2, 1, : len(te_real) - len(te_real) // 2]])
        c = fit_checked(common.model(), disc_features(common, np.vstack([tr_real, syn_tr])), np.repeat([0, 1], [n, n]))
        pr = call_checked(c.predict, disc_features(common, np.vstack([te_real, syn_te])))
        hits.extend(pr == np.repeat([0, 1], [len(te_real), len(syn_te)]))
    return float(np.mean(hits))


def load_states(md: ModuleData, split: str):
    """Windows, labels and groups of one states split."""
    rs = md.split_rows("states", split)
    return (md.load_many("states", [r["window_id"] for r in rs]), np.array([r["state"] for r in rs]),
            np.array([r["group"] for r in rs]), [r["window_id"] for r in rs])


def figures(out: Path, x, y, v, w, b, gen_name: str) -> list[str]:
    """PSD, correlation-matrix and waveform comparisons of real and synthetic windows on common axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    f = np.arange(2, 81) * 0.5
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for i, s in enumerate(STATES):
        for arr, lab, st in ((x[y == s], "real train", "-"), (v[w == s], "real validation", "--"), (b[2, i], "synthetic, batch 3", ":")):
            p = mean_psd(arr)
            ax[i].semilogy(f, p / p.sum(), st, label=lab)
        ax[i].set_title(f"{s}: normalised mean PSD")
        ax[i].set_xlabel("Hz")
    ax[0].set_ylabel("share of 1-40 Hz power")
    ax[0].legend()
    fig.tight_layout()
    p1 = out / f"psd_{gen_name}.png"
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(9, 8))
    for i, s in enumerate(STATES):
        for j, (arr, lab) in enumerate(((x[y == s], "real train"), (b[2, i], "synthetic"))):
            c = np.mean([np.corrcoef(t) for t in arr], 0)
            im = ax[i, j].imshow(c, vmin=-1, vmax=1, cmap="RdBu_r")
            ax[i, j].set_title(f"{s}, {lab}: mean channel correlation")
            ax[i, j].set_xticks(range(10), SCHEME_HBN, rotation=90, fontsize=7)
            ax[i, j].set_yticks(range(10), SCHEME_HBN, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.6)
    p2 = out / f"correlation_{gen_name}.png"
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
    t = np.arange(N_SAMPLES) / FS
    for k, (arr, lab) in enumerate(((x[y == "rest"][0], "real train rest window"), (b[2, 0, 0], "synthetic rest window"))):
        for c in range(10):
            ax[k].plot(t, arr[c] + 40 * c, lw=0.6)
        ax[k].set_title(lab)
        ax[k].set_yticks(np.arange(10) * 40, SCHEME_HBN, fontsize=7)
    ax[1].set_xlabel("s")
    fig.tight_layout()
    p3 = out / f"waveforms_{gen_name}.png"
    fig.savefig(p3, dpi=120)
    plt.close(fig)
    return [str(p1), str(p2), str(p3)]


def validate(module_dir: Path, out: Path, method: str | None = None) -> dict:
    """Validation mode on train and validation only.

    Without ``method`` the submitted comparison of phase_surrogate and
    mix3_people runs unchanged. With a method id or generator name the
    pre-registered study compares it with the submitted generator; ``all``
    compares the generators of STUDY_METHODS (ablations only by name). Study files go to validation/m32/study_<method>.
    """
    md = ModuleData(module_dir)
    if method is None:
        return _compare_legacy(md, out)
    methods = list(STUDY_METHODS) if method == "all" else list(dict.fromkeys(["submitted", method_id(method)]))
    res = study(md, methods)
    folder = out / "validation" / "m32" / f"study_{method}"
    write_study(res, folder / "results.json", folder / "synth.json")
    return {"results": str(folder / "results.json"), "stand": str(folder / "synth.json"), "criterion": res["criterion"],
            "summary": {m: {k: s[k] for k in ("jsd_mean", "acc_mean", "df1_median", "df1_median_loso", "pos", "accepted")}
                        for m, s in res["summary"].items()}}


def _compare_legacy(md: ModuleData, out: Path) -> dict:
    """Compare the submitted pair of generators under all protocols (the original validation output)."""
    mdir = str(md.root)
    common = _common(mdir)
    x, y, g, _ = load_states(md, "train")
    v, w, gv, _ = load_states(md, "validation")
    vo = out / "validation" / "m32"
    vo.mkdir(parents=True, exist_ok=True)
    people = np.unique(g)
    jobs = []
    for gen in LEGACY_COMPARED:
        for seed in VALIDATION_SEEDS:
            for p in people:
                m = g != p
                jobs.append(("loso", gen, x[m], y[m], g[m], x[~m], y[~m], seed))
            jobs.append(("pilot", gen, x, y, g, v, w, seed))
    res = Parallel(n_jobs=4)(delayed(evaluate)(mdir, gen, *rest) for _, gen, *rest in jobs)
    out_sum: dict = {"common_py_sha256": common_digest(mdir), "seeds": list(VALIDATION_SEEDS), "generators": {}}
    rf, vrf = y != "movie", w != "movie"
    for gen in LEGACY_COMPARED:
        entry = {}
        for proto in ("loso", "pilot"):
            sel = [r for (pr, gn, *_), r in zip(jobs, res) if pr == proto and gn == gen]
            entry[proto] = summarise(sel)
        ctrl, copies = [], []
        for seed in VALIDATION_SEEDS:
            b, _ = make_batches(gen, x[rf], y[rf], g[rf], seed)
            ctrl.append(control_protocol(common, b, v[vrf], gv[vrf]))
            copies.append(copy_checks(common, b[2].reshape(-1, 10, N_SAMPLES), x[rf], v[vrf]))
        entry["control_people_discriminator_acc"] = {"per_seed": ctrl, "mean": float(np.mean(ctrl)), "sd": float(np.std(ctrl))}
        entry["copy_checks_batch3"] = {k: {"mean": float(np.mean([c[k] for c in copies])), "sd": float(np.std([c[k] for c in copies]))}
                                       for k in copies[0]}
        b0, _ = make_batches(gen, x[rf], y[rf], g[rf], 0)
        entry["figures"] = figures(vo, x, y, v, w, b0, gen)
        out_sum["generators"][gen] = entry
    out_sum["real_vs_real_jsd_train_validation"] = float(np.mean([jsd(mean_psd(x[y == s]), mean_psd(v[w == s])) for s in STATES]))
    review = Path.home() / "NeuroArt-review" / "notes" / "32_results.md"
    out_sum["review_reference"] = {"source": str(review), "phase_m0_loso": {"JSD": 0.0026, "disc_acc": 0.538, "dF1": 0.038},
                                   "phase_m0_pilot": {"JSD": 0.0123, "disc_acc": 0.512, "dF1": 0.011},
                                   "mix3_loso": {"JSD": 0.0026, "disc_acc": 0.580, "dF1": 0.030},
                                   "mix3_pilot": {"JSD": 0.0119, "disc_acc": 0.665, "dF1": 0.004}}
    write_json(vo / "results.json", out_sum)
    short = {gen: {"loso": {k: round(e["loso"]["aggregate"][k]["mean"], 4) for k in ("JSD", "disc_acc", "dF1", "movie_recall_aug")},
                   "pilot": {k: round(e["pilot"]["aggregate"][k]["mean"], 4) for k in ("JSD", "disc_acc", "dF1", "movie_recall_aug")},
                   "control_acc": round(e["control_people_discriminator_acc"]["mean"], 3),
                   "nn_ratio": round(e["copy_checks_batch3"]["feature_nn_distance_ratio"]["mean"], 3)}
             for gen, e in out_sum["generators"].items()}
    return {"results": str(vo / "results.json"), "summary": short}


def final(module_dir: Path, out: Path) -> dict:
    """Generate the submitted synthetic.npz with the fixed seed; reads train windows only."""
    md = ModuleData(module_dir)
    mdir = str(md.root)
    common = _common(mdir)
    x, y, g, ids = load_states(md, "train")
    v, w, gv, _ = load_states(md, "validation")
    sub, mod = out / "submission", out / "models" / "m32"
    outputs = [sub / "synthetic.npz", sub / "synthetic.csv", mod / "generator.json", mod / "donors.csv", mod / "final_checks.json"]
    with FinalRun(out, "m32", [], outputs, seed=SEED):
        rf = y != "movie"
        xr, yr, gr = x[rf], y[rf], g[rf]
        idr = np.array(ids)[rf]
        b, donors = make_batches(DEFAULT_GENERATOR, xr, yr, gr, SEED)
        assert b.shape == (3, 2, N_PER_STATE, 10, N_SAMPLES) and b.dtype == np.float32
        np.savez(sub / "synthetic.npz", x=b, states=np.array(STATES), fs=np.int64(FS),
                 channels=np.array(SCHEME_HBN), seed=np.int64(SEED))
        with open(sub / "synthetic.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["id", "state", "seed"])
            for bi in range(3):
                for si, s in enumerate(STATES):
                    for i in range(N_PER_STATE):
                        wr.writerow([f"b{bi + 1}_{s}_{i + 1:02d}", s, SEED])
        with open(mod / "donors.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["id", "batch", "state", "donor_window_id", "donor_group"])
            for bi in range(3):
                for si, s in enumerate(STATES):
                    for i in range(N_PER_STATE):
                        d = donors[bi, si, i, 0]
                        wr.writerow([f"b{bi + 1}_{s}_{i + 1:02d}", bi + 1, s, idr[d], gr[d]])
        write_json(mod / "generator.json", {
            "method": "multivariate phase surrogate, one random phase per frequency and window shared by the donor's channels, DC and Nyquist unchanged",
            "donor_pool": "train windows of the same state only", "seed": SEED,
            "streams": "SeedSequence(seed).spawn(3) for batches 1-3 (augmentation, discriminator training, check), each spawn(2) for rest and focus",
            "batch_order": list(STATES), "n_per_state": N_PER_STATE, "donor_ids": {s: idr[yr == s].tolist() for s in STATES},
            "common_py_sha256": common_digest(mdir)})
        res = evaluate(mdir, DEFAULT_GENERATOR, x, y, g, v, w, SEED)
        summ = summarise([res])["per_seed"][0]
        loaded = np.load(sub / "synthetic.npz", allow_pickle=False)
        assert loaded["x"].dtype == np.float32 and loaded["x"].shape == (3, 2, N_PER_STATE, 10, N_SAMPLES)
        usage = np.bincount(donors[..., 0].ravel(), minlength=len(xr))
        checks = {"pilot_protocol_seed_SEED": summ,
                  "copy_checks_by_batch": [copy_checks(common, b[i].reshape(-1, 10, N_SAMPLES), xr, v[w != "movie"]) for i in range(3)],
                  "donor_uses_per_train_window": {"min": int(usage.min()), "max": int(usage.max())},
                  "rest_vs_focus_relative_theta_d": float(_rel_theta_d(b[2, 0], b[2, 1]))}
        write_json(mod / "final_checks.json", checks)
    return {"synthetic": str(sub / "synthetic.npz"), "pilot_protocol": {k: summ[k] for k in ("JSD", "disc_acc", "dF1")},
            "copy_checks_batch3": checks["copy_checks_by_batch"][2]}


def _rel_theta_d(rest: np.ndarray, focus: np.ndarray) -> float:
    """Cohen's d of log relative 4-8 Hz power between rest and focus windows."""
    def rt(a):
        """Mean over channels of log relative theta power per window."""
        f, p = welch(a, FS, nperseg=250)
        return np.log(p[..., (f >= 4) & (f < 8)].sum(-1) / p[..., (f >= 1) & (f < 40)].sum(-1)).mean(1)
    r, fo = rt(rest), rt(focus)
    return (r.mean() - fo.mean()) / np.sqrt((r.var() + fo.var()) / 2)


def _predict(common, xa: np.ndarray, ya: np.ndarray, xt: np.ndarray) -> np.ndarray:
    """Fit common.model on common.features of (xa, ya) and predict the windows xt."""
    z = fit_checked(common.model(), common.features(xa), ya)
    return np.asarray(call_checked(z.predict, common.features(xt)))


def _f1(t, p) -> float:
    """Three-class F1-macro with the fixed label order rest, focus, movie."""
    return float(f1_score(t, p, labels=list(CLASSES), average="macro", zero_division=0))


def db_spectrum(a: np.ndarray) -> np.ndarray:
    """Mean Welch PSD of mean_psd (1..40 Hz, 0.5 Hz steps) in dB re 1 uV^2/Hz."""
    return 10 * np.log10(mean_psd(a))


def mean_coupling(a: np.ndarray) -> np.ndarray:
    """Mean 10 x 10 inter-channel correlation matrix over windows."""
    return np.mean([np.corrcoef(t) for t in a], 0)


def pair_circ_corr(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Maximum over circular shifts of the multichannel normalised correlation of a[i] with ref[i]."""
    a0 = a - a.mean(-1, keepdims=True)
    r0 = ref - ref.mean(-1, keepdims=True)
    cc = np.fft.irfft((np.fft.rfft(a0) * np.fft.rfft(r0).conj()).sum(1), n=a.shape[-1])
    return cc.max(-1) / np.sqrt((a0 ** 2).sum((1, 2)) * (r0 ** 2).sum((1, 2)))


def score_batches(common, b: np.ndarray, x, y, v, w, gv, base_pred=None) -> dict:
    """Audit protocol for one array of batches on held-out people (the rows of v).

    Batch 1 augments common.model trained on all rows of x, batch 2 trains the
    discriminator against the real rest and focus rows of x, batch 3 is scored
    against the real rest and focus rows of v. Acc uses as many synthetic
    windows per state as there are real ones (the first ones), balanced
    accuracy uses all synthetic windows of batch 3. JSD is averaged over states.
    """
    n = b.shape[2]
    if base_pred is None:
        base_pred = _predict(common, x, y, v)
    aug_pred = _predict(common, np.vstack([x, b[0].reshape(-1, 10, N_SAMPLES)]), np.r_[y, np.repeat(STATES, n)], v)
    real = x[np.isin(y, STATES)]
    disc = fit_checked(common.model(), disc_features(common, np.vstack([real, b[1].reshape(-1, 10, N_SAMPLES)])),
                       np.repeat([0, 1], [len(real), 2 * n]))
    vr = v[np.isin(w, STATES)]
    yh = np.asarray(call_checked(disc.predict, disc_features(common, np.vstack([vr, b[2].reshape(-1, 10, N_SAMPLES)]))))
    acc_real = float(np.mean(yh[: len(vr)] == 0))
    hit = (yh[len(vr):] == 1).reshape(2, n)
    k = [int((w == s).sum()) for s in STATES]
    acc_syn = float(np.r_[hit[0, : k[0]], hit[1, : k[1]]].mean())
    jsds = [jsd(mean_psd(v[w == s]), mean_psd(b[2, i])) for i, s in enumerate(STATES)]
    f1b, f1a = _f1(w, base_pred), _f1(w, aug_pred)
    mv = w == "movie"
    mb, ma = int((base_pred[mv] == "movie").sum()), int((aug_pred[mv] == "movie").sum())
    people = {str(p): _f1(w[gv == p], aug_pred[gv == p]) - _f1(w[gv == p], base_pred[gv == p]) for p in np.unique(gv)}
    return {"jsd": float(np.mean(jsds)), "jsd_rest": jsds[0], "jsd_focus": jsds[1],
            "acc": (acc_real + acc_syn) / 2, "ba": (acc_real + float(hit.mean())) / 2,
            "acc_real": acc_real, "acc_syn": acc_syn, "acc_syn_all": float(hit.mean()),
            "f1_base": f1b, "f1_aug": f1a, "df1": f1a - f1b,
            "movie_base": mb, "movie_aug": ma, "movie_delta": ma - mb, "movie_of": int(mv.sum()),
            "per_person": people, "pred_aug": "".join(str(p)[0] for p in aug_pred),
            "disc_pred": "".join(str(int(p)) for p in yh),
            "psd_db": {s: db_spectrum(b[2, i]).tolist() for i, s in enumerate(STATES)},
            "n_unique": int(len(np.unique(b.reshape(-1, 10 * N_SAMPLES), axis=0)))}


def _seed_run(mdir: str, gen: str, seed: int, x, y, g, v, w, gv) -> dict:
    """One generator and one seed: audit protocol on the validation people and leave-one-person-out over train people."""
    common = _common(mdir)
    b, _ = fold_batches(gen, x, y, g, np.ones(len(x), dtype=bool), seed)
    val = score_batches(common, b, x, y, v, w, gv)
    people = np.unique(g)
    folds = [evaluate(mdir, gen, x[g != p], y[g != p], g[g != p], x[g == p], y[g == p], seed) for p in people]
    s = summarise(folds)["per_seed"][0]
    loso = {"df1": s["dF1"], "f1_base": s["F1_base"], "f1_aug": s["F1_aug"], "acc": s["disc_acc"], "jsd": s["JSD"],
            "movie_recall_delta": s["movie_recall_aug"] - s["movie_recall_base"],
            "per_person": {str(p): _f1(r["yte"], r["pa"]) - _f1(r["yte"], r["pb"]) for p, r in zip(people, folds)},
            "pred_base": "".join(str(c)[0] for r in folds for c in r["pb"]),
            "pred_aug": "".join(str(c)[0] for r in folds for c in r["pa"])}
    return {"seed": int(seed), "val": val, "loso": loso}


def closeness(common, b: np.ndarray, donors: np.ndarray, x, y, g, v, w) -> dict:
    """Copies, duplicates and closeness of all 330 windows to train and to their own donors (donors index rows of x)."""
    flat = b.reshape(-1, 10, N_SAMPLES)
    rf = np.isin(y, STATES)
    cc = copy_checks(common, flat, x[rf], v[np.isin(w, STATES)])
    d = donors.reshape(len(flat), -1)
    own = np.max([pair_circ_corr(flat, x[d[:, j]]) for j in range(d.shape[1])], 0)
    within = len(flat) - len(np.unique(flat.reshape(len(flat), -1), axis=0))
    state_ok = all(bool(np.all(y[donors[:, i]] == s)) for i, s in enumerate(STATES))
    usage = np.bincount(d[:, 0], minlength=len(x))[rf]
    return {"max_circ_corr_median": cc["raw_circular_corr_median_synthetic"], "max_circ_corr_max": cc["raw_circular_corr_max_synthetic"],
            "real_other_circ_corr_median": cc["raw_circular_corr_median_real_other_people"],
            "donor_circ_corr_median": float(np.median(own)), "donor_circ_corr_max": float(own.max()),
            "nn_distance_ratio": cc["feature_nn_distance_ratio"], "share_closer_than_any_real": cc["share_closer_than_any_real"],
            "exact_copies_of_train": cc["exact_copies"], "duplicates_within": int(within),
            "duplicates": int(cc["exact_copies"] + within), "donors_same_state_train_only": bool(state_ok and rf[d].all()),
            "donor_windows": int(len(np.unique(d))), "donor_people": int(len(np.unique(g[d]))),
            "main_donor_uses": {"min": int(usage.min()), "max": int(usage.max())},
            "max_abs_uV": float(np.abs(flat).max()), "share_windows_above_150uV": float(np.mean(np.abs(flat).max((1, 2)) > 150)),
            "rest_vs_focus_relative_theta_d": float(_rel_theta_d(b[2, 0], b[2, 1]))}


def score_file(common, path: Path, x, y, v, w, gv, base_pred=None) -> dict:
    """Audit protocol for a stored synthetic.npz (loaded without pickles) plus format and copy checks."""
    with np.load(path, allow_pickle=False) as z:
        arr = z["x"]
        meta = {"states": [str(s) for s in z["states"]], "channels": [str(c) for c in z["channels"]],
                "fs": int(z["fs"]), "seed": int(z["seed"]), "dtype": str(arr.dtype), "shape": list(arr.shape)}
    ok = (arr.shape == (3, 2, N_PER_STATE, 10, N_SAMPLES) and meta["states"] == list(STATES) and arr.dtype == np.float32
          and tuple(meta["channels"]) == SCHEME_HBN and meta["fs"] == FS and bool(np.isfinite(arr).all()))
    if not ok:
        return {"path": str(path), "format_ok": False, **meta}
    cc = copy_checks(common, arr.reshape(-1, 10, N_SAMPLES), x[np.isin(y, STATES)], v[np.isin(w, STATES)])
    return {"path": str(path), "format_ok": True, **meta, **score_batches(common, arr, x, y, v, w, gv, base_pred),
            "copy_checks": cc, "max_abs_uV": float(np.abs(arr).max())}


def summarise_study(runs: dict, fixed: dict) -> dict:
    """Per-method aggregates over seeds and the pre-registered acceptance decision against the submitted generator."""
    out = {}
    for m, rows in runs.items():
        val = {k: np.array([r["val"][k] for r in rows], dtype=float) for k in ("jsd", "acc", "ba", "df1", "movie_delta")}
        lo = {k: np.array([r["loso"][k] for r in rows], dtype=float) for k in ("df1", "acc", "jsd")}
        out[m] = {"jsd_mean": float(val["jsd"].mean()), "jsd_sd": float(val["jsd"].std()),
                  "acc_mean": float(val["acc"].mean()), "acc_sd": float(val["acc"].std()), "ba_mean": float(val["ba"].mean()),
                  "df1_median": float(np.median(val["df1"])), "df1_mean": float(val["df1"].mean()), "df1_sd": float(val["df1"].std()),
                  "df1_min": float(val["df1"].min()), "df1_max": float(val["df1"].max()),
                  "pos": int((val["df1"] > 0).sum()), "top": int((val["df1"] >= 0.05).sum()), "of": len(rows),
                  "movie_delta_mean": float(val["movie_delta"].mean()), "movie_delta_neg": int((val["movie_delta"] < 0).sum()),
                  "df1_median_loso": float(np.median(lo["df1"])), "df1_mean_loso": float(lo["df1"].mean()),
                  "df1_sd_loso": float(lo["df1"].std()), "pos_loso": int((lo["df1"] > 0).sum()),
                  "acc_mean_loso": float(lo["acc"].mean()), "jsd_mean_loso": float(lo["jsd"].mean())}
    ref = out["submitted"]
    for m, s in out.items():
        cond = {"df1_median_above_submitted": s["df1_median"] > ref["df1_median"],
                "df1_median_loso_above_submitted": s["df1_median_loso"] > ref["df1_median_loso"],
                "jsd_mean_le_0_02": s["jsd_mean"] <= JSD_MAX, "acc_mean_le_0_55": s["acc_mean"] <= ACC_MAX,
                "no_duplicates": fixed[m]["closeness"]["duplicates"] == 0}
        s["conditions"] = {k: bool(v) for k, v in cond.items()}
        s["baseline"] = m == "submitted"
        s["accepted"] = bool(m != "submitted" and all(cond.values()))
    return out


def _person_table(runs: list, key: str, label: str, order: list) -> list:
    """Per-person dF1 over seeds: mean, median, positive runs."""
    rows = []
    for i, p in enumerate(order):
        d = np.array([r[key]["per_person"][p] for r in runs])
        rows.append({"person": f"{label}{i + 1}", "df1_mean": float(d.mean()), "df1_median": float(np.median(d)),
                     "pos": int((d > 0).sum()), "neg": int((d < 0).sum()), "of": len(d)})
    return rows


def study(md: ModuleData, methods=STUDY_METHODS, seeds=STUDY_SEEDS, fixed_seed: int = SEED, n_jobs: int = 2,
          external: dict | None = None) -> dict:
    """Pre-registered comparison (CRITERION) of generators on train and validation only.

    Every method runs on the same windows and the same seeds; the submitted
    generator is always included as the reference. ``external`` maps a name
    to a stored synthetic.npz that is scored with the same protocol.
    """
    mdir = str(md.root)
    common = _common(mdir)
    x, y, g, ids = load_states(md, "train")
    v, w, gv, vids = load_states(md, "validation")
    methods = list(dict.fromkeys(["submitted", *[method_id(m) for m in methods]]))
    seeds = [int(s) for s in seeds]
    tasks = [(m, s) for m in methods for s in seeds]
    done = Parallel(n_jobs=n_jobs)(delayed(_seed_run)(mdir, METHODS[m], s, x, y, g, v, w, gv) for m, s in tasks)
    runs = {m: [r for (mm, _), r in zip(tasks, done) if mm == m] for m in methods}
    base_pred = _predict(common, x, y, v)
    rf, vrf = np.isin(y, STATES), np.isin(w, STATES)
    fixed, batches = {}, {}
    for m in methods:
        b, donors = fold_batches(METHODS[m], x, y, g, np.ones(len(x), dtype=bool), fixed_seed)
        batches[m] = b
        fixed[m] = {"seed": int(fixed_seed), **score_batches(common, b, x, y, v, w, gv, base_pred),
                    "closeness": closeness(common, b, donors, x, y, g, v, w)}
    outer = {}
    for name, path in (external or {}).items():
        sc = score_file(common, Path(path), x, y, v, w, gv, base_pred)
        if sc.get("format_ok"):
            with np.load(path, allow_pickle=False) as z:
                sc["identical_to"] = [m for m in methods if int(z["seed"]) == fixed_seed and np.array_equal(z["x"], batches[m])]
        outer[name] = sc
    freq = (np.arange(2, 81) * 0.5).tolist()
    pct = {m: {s: np.percentile([r["val"]["psd_db"][s] for r in runs[m]], [10, 50, 90], axis=0) for s in STATES} for m in methods}
    real_c = {s: mean_coupling(v[w == s]) for s in STATES}
    train_c = {s: mean_coupling(x[y == s]) for s in STATES}
    syn_c = {m: {s: mean_coupling(batches[m][2, i]) for i, s in enumerate(STATES)} for m in methods}
    vp, tp = sorted({str(p) for p in gv}), sorted({str(p) for p in g})
    return {"generated": now_msk(), "code": code_version(), "environment": environment(), "common_py_sha256": common_digest(mdir),
            "criterion": CRITERION, "jury_protocol": JURY_PROTOCOL, "thresholds": {"jsd_max": JSD_MAX, "acc_max": ACC_MAX},
            "protocol": {"validation": "generator on 110 train rest/focus windows of 11 people; dF1 of common.model on 45 validation windows "
                                       "(3 people) after adding batch 1; discriminator on 110 real train + 110 batch-2 windows; Acc on 30 "
                                       "validation rest/focus + first 15 per state of batch 3; BA on 30 real + 110 batch 3; JSD validation vs batch 3",
                         "loso": "11 folds over train people; generator and classifiers refitted without the held-out person; "
                                 "dF1 on the pooled 165 held-out predictions per seed",
                         "seeds": seeds, "fixed_seed": int(fixed_seed), "batches": "1 augments train, 2 trains the discriminator, 3 is the control"},
            "data": {"train_windows": len(x), "train_people": len(tp), "validation_windows": len(v), "validation_people": len(vp),
                     "train_ids": list(ids), "train_labels": y.tolist(), "train_groups": g.tolist(),
                     "validation_ids": list(vids), "validation_labels": w.tolist(), "validation_groups": gv.tolist(),
                     "validation_people_order": vp, "train_people_order": tp},
            "methods": methods, "generators": {m: METHODS[m] for m in methods},
            "base_pred_validation": "".join(str(p)[0] for p in base_pred),
            "runs": runs, "fixed": fixed, "summary": summarise_study(runs, fixed), "external": outer,
            "persons": {m: {"validation": _person_table(runs[m], "val", "V", vp), "loso": _person_table(runs[m], "loso", "T", tp)}
                        for m in methods},
            "spectra": {"freq": freq, "real": {s: db_spectrum(v[w == s]).tolist() for s in STATES},
                        "real_train": {s: db_spectrum(x[y == s]).tolist() for s in STATES},
                        "synthetic": {m: {s: fixed[m]["psd_db"][s] for s in STATES} for m in methods},
                        "spread": {m: {s: {"p10": pct[m][s][0].tolist(), "p50": pct[m][s][1].tolist(), "p90": pct[m][s][2].tolist()}
                                       for s in STATES} for m in methods}},
            "coupling": {"channels": list(SCHEME_HBN), "real": {s: real_c[s].tolist() for s in STATES},
                         "real_train": {s: train_c[s].tolist() for s in STATES},
                         "synthetic": {m: {s: syn_c[m][s].tolist() for s in STATES} for m in methods},
                         "mae_vs_validation": {m: {s: float(np.abs(syn_c[m][s] - real_c[s])[IU].mean()) for s in STATES} for m in methods},
                         "mae_vs_train": {m: {s: float(np.abs(syn_c[m][s] - train_c[s])[IU].mean()) for s in STATES} for m in methods},
                         "mae_train_vs_validation": {s: float(np.abs(train_c[s] - real_c[s])[IU].mean()) for s in STATES}},
            "waveforms": {"fs": FS, "real": {s: v[w == s][0].tolist() for s in STATES},
                          "synthetic": {m: {s: batches[m][2, i, 0].tolist() for i, s in enumerate(STATES)} for m in methods}}}


def _plain(obj, digits: int | None = None):
    """Convert NumPy scalars and arrays to JSON types, optionally rounding floats."""
    if isinstance(obj, dict):
        return {str(k): _plain(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_plain(v, digits) for v in (obj.tolist() if isinstance(obj, np.ndarray) else obj)]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), digits) if digits is not None else float(obj)
    return obj


def _num(v: float, sign: bool = False) -> str:
    """Number with a decimal comma for Russian UI text."""
    return (f"{v:+.4f}" if sign else f"{v:.4f}").replace(".", ",")


def verdict(s: dict, ref: dict) -> str:
    """Short Russian verdict for one method computed from its summary and the submitted generator's summary."""
    if s["baseline"]:
        return (f"Сданный генератор, используется по умолчанию. Медиана ΔF1 {_num(s['df1_median'], True)} "
                f"(LOSO {_num(s['df1_median_loso'], True)}), JSD {_num(s['jsd_mean'])}, Acc {_num(s['acc_mean'])}")
    c, fails = s["conditions"], []
    if not c["df1_median_above_submitted"]:
        fails.append(f"медиана ΔF1 на validation {_num(s['df1_median'], True)} не выше {_num(ref['df1_median'], True)}")
    if not c["df1_median_loso_above_submitted"]:
        fails.append(f"медиана ΔF1 в LOSO {_num(s['df1_median_loso'], True)} не выше {_num(ref['df1_median_loso'], True)}")
    if not c["jsd_mean_le_0_02"]:
        fails.append(f"JSD {_num(s['jsd_mean'])} больше {_num(JSD_MAX)}")
    if not c["acc_mean_le_0_55"]:
        fails.append(f"Acc {_num(s['acc_mean'])} больше {_num(ACC_MAX)}")
    if not c["no_duplicates"]:
        fails.append("есть повторы окон")
    if not fails:
        return (f"Принят как экспериментальный: медиана ΔF1 {_num(s['df1_median'], True)} против "
                f"{_num(ref['df1_median'], True)}, LOSO {_num(s['df1_median_loso'], True)} против "
                f"{_num(ref['df1_median_loso'], True)}, JSD {_num(s['jsd_mean'])}, Acc {_num(s['acc_mean'])}")
    return "Не принят: " + "; ".join(fails)


def stand_export(res: dict) -> dict:
    """Dashboard data contract (R/stand/synth.json) from a study result; every number comes from ``res``."""
    ms = res["methods"]
    sp, cp, fx = res["spectra"], res["coupling"], res["fixed"]
    keys = ("jsd", "acc", "ba", "df1", "movie_delta")
    summ = {m: {**res["summary"][m], "verdict": verdict(res["summary"][m], res["summary"]["submitted"])} for m in ms}
    return _plain({
        "generated": res["generated"], "code": res["code"], "criterion": res["criterion"], "jury_protocol": res["jury_protocol"],
        "freq": sp["freq"], "states": list(STATES), "channels": cp["channels"],
        "thresholds": {"jsd": JSD_MAX, "acc": ACC_MAX},
        "methods": [{"id": m, "name": METHOD_NAMES[m], "generator": METHODS[m], "selected": m == "submitted",
                     "experimental": m != "submitted", "accepted": summ[m]["accepted"], "verdict": summ[m]["verdict"]}
                    for m in ms],
        "fixed": {m: {"seed": fx[m]["seed"], **{k: fx[m][k] for k in (*keys, "movie_base", "movie_aug", "movie_of", "f1_base", "f1_aug")}}
                  for m in ms},
        "seeds": {m: [{"seed": r["seed"], **{k: r["val"][k] for k in keys}, "df1_loso": r["loso"]["df1"], "acc_loso": r["loso"]["acc"]}
                      for r in res["runs"][m]] for m in ms},
        "summary": summ,
        "spectra": {"freq": sp["freq"], "real": sp["real"], **{m: sp["synthetic"][m] for m in ms}},
        "spread": sp["spread"],
        "coupling": {"channels": cp["channels"], "real": cp["real"], **{m: cp["synthetic"][m] for m in ms}},
        "coupling_mae": {m: cp["mae_vs_validation"][m] for m in ms},
        "closeness": {m: fx[m]["closeness"] for m in ms},
        "persons": res["persons"],
        "waveforms": {"fs": res["waveforms"]["fs"], "real": _plain(res["waveforms"]["real"], 1),
                      **_plain(res["waveforms"]["synthetic"], 1)},
        "n": {"train_windows": res["data"]["train_windows"], "train_people": res["data"]["train_people"],
              "validation_windows": res["data"]["validation_windows"], "validation_people": res["data"]["validation_people"],
              "synthetic_per_state": N_PER_STATE, "seeds": len(res["protocol"]["seeds"]), "fixed_seed": res["protocol"]["fixed_seed"]},
        "notes": {"spectra": "Средний спектр Уэлча, окно 250 отсчётов, 1-40 Гц с шагом 0,5 Гц, дБ относительно 1 мкВ²/Гц. "
                             "Реальные - окна validation (3 человека), синтетические - партия 3 при seed 20261219, "
                             "разброс - 10-й и 90-й процентили по seed 0-29",
                  "coupling": "Средняя корреляция между 10 каналами по окнам; реальные - validation, синтетические - партия 3",
                  "acc": "Acc 30+30: 30 реальных окон validation и по 15 первых окон партии 3 на состояние; BA 30+110: все 110 окон партии 3",
                  "df1": "Изменение F1-macro модели common.py на 45 окнах validation после добавления партии 1; "
                         "df1_loso - то же при исключении каждого из 11 человек train",
                  "movie": "movie_delta - изменение числа верно распознанных окон фильма из 15",
                  "persons": "V1-V3 - люди validation, T1-T11 - люди train в порядке кодов; показан ΔF1 по seed 0-29"},
    }, 6)


def write_study(res: dict, results_path: Path, stand_path: Path) -> None:
    """Write the full study result and its dashboard export as JSON."""
    write_json(Path(results_path), _plain(res))
    _write_compact(Path(stand_path), stand_export(res))


def _write_compact(path: Path, obj) -> None:
    """Write JSON without indentation (the dashboard export), creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def export_from_results(results_path: Path, stand_path: Path) -> dict:
    """Rebuild the dashboard export from a stored study results.json without recomputing anything."""
    res = json.loads(Path(results_path).read_text(encoding="utf-8"))
    out = stand_export(res)
    _write_compact(Path(stand_path), out)
    return out
