"""Task 3.2: synthetic rest and focus EEG windows and their evaluation.

The main generator is a multivariate phase surrogate fitted on train windows
only: every synthetic window takes the Fourier amplitudes and the inter-channel
phase differences of one train donor of the same state, and one fresh random
phase per frequency, shared by the donor's ten channels; the DC and Nyquist
bins are left unchanged. Each batch uses every donor once in a new random
order. The comparison generator sums three donors of the same state from three
different people, each with its own random phases, divided by sqrt(3).

Evaluation follows README of module 3: JSD (base 2, 79 bins 1..40 Hz) between
normalised mean PSDs, a real-versus-synthetic discriminator (common.model on
20 log band powers and 45 channel correlations), and the change of three-class
F1-macro after adding batch 1 with common.features and common.model. Protocols:
train to validation (pilot), leave-one-person-out over the 11 train people with
the generator refitted inside each split, and a discriminator trained on
control people only. Copy checks measure closeness of synthetic windows to the
train windows.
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
from .guard import FinalRun, write_json
from .numerics import assert_finite, call_checked, fit_checked
from .organizer import common_digest, load_common

STATES = ("rest", "focus")
CLASSES = ("rest", "focus", "movie")
N_PER_STATE = 55
N_SAMPLES = 250
VALIDATION_SEEDS = tuple(range(10))
IU = np.triu_indices(10, 1)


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
        ph = np.exp(2j * np.pi * rng.random((n, 1, self.spec.shape[-1])))
        ph[..., [0, -1]] = 1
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
                ph = np.exp(2j * np.pi * rng.random((1, self.spec.shape[-1])))
                ph[..., [0, -1]] = 1
                out[i] += self.spec[d] * ph / np.sqrt(len(chosen))
        return np.fft.irfft(out, n=N_SAMPLES).astype(np.float32), donors


GENERATORS = {"phase_surrogate": PhaseSurrogate, "mix3_people": ThreePersonMix}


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


def validate(module_dir: Path, out: Path) -> dict:
    """Compare generators under all protocols on train and validation only."""
    md = ModuleData(module_dir)
    mdir = str(md.root)
    common = _common(mdir)
    x, y, g, _ = load_states(md, "train")
    v, w, gv, _ = load_states(md, "validation")
    vo = out / "validation" / "m32"
    vo.mkdir(parents=True, exist_ok=True)
    people = np.unique(g)
    jobs = []
    for gen in GENERATORS:
        for seed in VALIDATION_SEEDS:
            for p in people:
                m = g != p
                jobs.append(("loso", gen, x[m], y[m], g[m], x[~m], y[~m], seed))
            jobs.append(("pilot", gen, x, y, g, v, w, seed))
    res = Parallel(n_jobs=4)(delayed(evaluate)(mdir, gen, *rest) for _, gen, *rest in jobs)
    out_sum: dict = {"common_py_sha256": common_digest(mdir), "seeds": list(VALIDATION_SEEDS), "generators": {}}
    rf, vrf = y != "movie", w != "movie"
    for gen in GENERATORS:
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
        b, donors = make_batches("phase_surrogate", xr, yr, gr, SEED)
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
        res = evaluate(mdir, "phase_surrogate", x, y, g, v, w, SEED)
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
