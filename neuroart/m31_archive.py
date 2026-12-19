"""Task 3.1: person code identification and same-condition retrieval in the EEG archive.

Two methods are selectable; ``v1`` is the default and the only method used by
:func:`final`, so the submitted answers stay reproducible.

``v1`` (submitted). Identity and eye condition are separated. Identity uses the
cosine similarity of a query's standardised log band-power profile (10
channels x 7 bands) to the centroid of each gallery code; the scaler is fitted
on the gallery of the same split without labels. Eye condition uses a logistic
model trained on train windows only (occipital relative alpha, alpha/beta ratio
per channel, relative band powers). Inside each gallery code the five windows
with the highest eyes-closed probability are labelled eyes closed and the other
five eyes open (published 5+5 structure); the ranking key is occipital relative
alpha, chosen on validation over the classifier probability. Retrieval excludes
the predicted code of the query and ranks the remaining gallery windows by
agreement between the query's eyes-closed probability and the candidate's
assigned condition, then by agreement of the two probabilities, then by
archive_id. A cosine feature-similarity tie-break was measured and dropped: it
favoured windows of the query's own person and lowered train Precision@10 from
0.833 to 0.783.

``v2`` (post-final prototype, experimental). Every channel is divided by its
standard deviation over the gallery windows and time of the same split, each
window is centred in time, and the 10 x 10 covariance is mapped by the matrix
logarithm with an eigenvalue floor of 1e-5. A query is compared with the mean
log-covariance of every gallery code by the squared Frobenius distance. For a
full batch (two queries per gallery code, the published 1+1 structure) the
Hungarian algorithm assigns exactly two queries to every code; otherwise, and
always for a single query, the nearest code is used. True query codes are never
an input. Eye condition is the decision value of a logistic model (C = 0.1) on
30 spectral features per window (log 8-13 Hz power and its differences to the
log 2-6.5 Hz and 13-30 Hz powers on 10 channels), fitted on training windows
only. Scores are centred by their median inside every gallery code and inside
every predicted query pair; a query alone in its predicted code is centred by
the median of that code's gallery windows. Retrieval excludes the predicted
code and ranks the other gallery windows by the product of centred scores,
ties broken by archive_id.

:func:`research` compares both methods and the single-factor ablations on
identical splits (validation, the 12-code train diagnostic and every group of
3, 6 and 9 held-out train people) and writes the stand export
(:func:`stand_export`). It reads only the train and validation splits.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FS, ModuleData
from .guard import FinalRun, environment, now_msk, write_json
from .numerics import assert_finite, call_checked, fit_checked

BANDS = ((1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30.1), (30.1, 40.1))
OCCIPITAL = (7, 8, 9)
GALLERY_RANK = "alpha"
CONDITION_C = 0.3

METHODS = ("v1", "v2")
DEFAULT_METHOD = "v1"
N_CHANNELS = 10
MIN_SAMPLES = 250
TOP_K = 10
PAIR = 2
MIN_GALLERY_PER_CODE = 2
LOGCOV_FLOOR = 1e-5
EYES_C = 0.1
EYES_MAX_ITER = 2000
EYES_ALPHA = (8, 13)
EYES_LOW = (2, 6.5)
EYES_BETA = (13, 30.1)
CENTRING = ("median", "mean", "none")
ASSIGNMENT = ("auto", "joint", "nearest")
V2_PARAMS = {"centring": "median", "diffs": (0,), "assignment": "auto", "floor": LOGCOV_FLOOR}
VARIANTS = {
    "v2": {"centring": "median", "diffs": (0,), "assignment": "joint"},
    "logcov_nearest": {"centring": "median", "diffs": (0,), "assignment": "nearest"},
    "mean_centring": {"centring": "mean", "diffs": (0,), "assignment": "joint"},
    "no_centring": {"centring": "none", "diffs": (0,), "assignment": "joint"},
    "with_diffs": {"centring": "median", "diffs": (0, 1, 2), "assignment": "joint"},
}
SWEEP_SIZES = (3, 6, 9)
CRITERION = (
    "Pre-registered in code before the run. Primary evidence is the group evaluation inside train: every "
    "combination of 3, 6 and 9 held-out people (220, 924 and 220 splits), eye models fitted on the remaining "
    "train people, retrieval inside the held-out gallery. v2 is marked 'recommended experimental' only if for "
    "every held-out size (a) mean P@10 of v2 > mean P@10 of v1, (b) mean Top-1 of v2 >= mean Top-1 of v1 and "
    "(c) P@10 wins of v2 over v1 > losses. Secondary check: on validation v2 must not be below v1 in Top-1 or in "
    "P@10 hits. A single-factor ablation is called an improvement only if it raises the mean of its metric "
    "(Top-1 for identity factors, P@10 for retrieval factors) for all three sizes; otherwise the simpler "
    "specified variant is kept. v1 stays the default and the only method used for submission files whatever "
    "the outcome. Validation was seen while the prototype was designed (median chosen after 58/60 vs 60/60), "
    "so validation numbers are not independent evidence; splits of the group evaluation overlap."
)
RU_EYES = {"closed": "закрыты", "open": "открыты"}


def band_powers(x: np.ndarray) -> np.ndarray:
    """Absolute band powers per channel, shape (windows, 10, 7)."""
    f, p = welch(x, FS, nperseg=250)
    return np.stack([p[..., (f >= a) & (f < b)].sum(-1) * 0.5 for a, b in BANDS], -1)


def identity_features(bp: np.ndarray) -> np.ndarray:
    """Log absolute band powers flattened to 70 values per window."""
    return np.log(bp).reshape(len(bp), -1)


def occipital_alpha(bp: np.ndarray) -> np.ndarray:
    """Mean relative 8-13 Hz power over O1, O2, Oz."""
    tot = bp.sum(-1)
    return (bp[:, OCCIPITAL, 2:4].sum(-1) / tot[:, OCCIPITAL]).mean(1)


def condition_features(bp: np.ndarray) -> np.ndarray:
    """Occipital relative alpha, log alpha/beta per channel and log relative band powers (81 values)."""
    tot = bp.sum(-1, keepdims=True)
    rel = np.log(bp / tot).reshape(len(bp), -1)
    ab = np.log(bp[:, :, 2:4].sum(-1) / bp[:, :, 4:6].sum(-1))
    return np.c_[occipital_alpha(bp), ab, rel]


def condition_model():
    """Standardised logistic regression for P(eyes closed)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=CONDITION_C, max_iter=3000))


def unit(a: np.ndarray) -> np.ndarray:
    """Row-normalise for cosine similarity."""
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


def identify(id_gal: np.ndarray, gal_codes: np.ndarray, id_q: np.ndarray):
    """Return gallery codes, the query x code cosine matrix and the predicted code per query."""
    mu, sd = id_gal.mean(0), id_gal.std(0) + 1e-9
    zg, zq = unit((id_gal - mu) / sd), unit((id_q - mu) / sd)
    codes = np.unique(gal_codes)
    cents = unit(np.stack([zg[gal_codes == c].mean(0) for c in codes]))
    sc = zq @ cents.T
    return codes, sc, codes[sc.argmax(1)]


def assign_gallery_condition(p_gal: np.ndarray, alpha_gal: np.ndarray, gal_codes: np.ndarray, mode: str = GALLERY_RANK) -> np.ndarray:
    """Label the top five windows of every gallery code as eyes closed (True)."""
    key = p_gal if mode == "probability" else alpha_gal
    ec = np.zeros(len(gal_codes), bool)
    for c in np.unique(gal_codes):
        m = np.flatnonzero(gal_codes == c)
        if len(m) != 10:
            raise ValueError(f"gallery code {c} has {len(m)} windows, expected 10")
        ec[m[np.argsort(-key[m], kind="stable")[:5]]] = True
    return ec


def rank_candidates(p_q: float, pred_code: str, gal_ids, gal_codes, gal_ec, p_gal, k: int = 10):
    """Return indices of the top-k gallery windows and their similarity values."""
    hard = np.where(gal_ec, p_q, 1 - p_q)
    soft = p_q * p_gal + (1 - p_q) * (1 - p_gal)
    sim = hard + 0.1 * soft
    sim = np.where(gal_codes == pred_code, sim - 2.0, sim)
    order = np.lexsort((np.asarray(gal_ids), -sim))[:k]
    assert_finite(sim[order], name="similarity")
    return order, sim[order]


def features_for(md: ModuleData, rows: list[dict]):
    """Band powers of the listed archive rows."""
    return band_powers(md.load_many("archive", [r["id"] for r in rows]).astype(np.float64))


def run_split(bp_g, bp_q, gal_ids, gal_codes, q_ids, p_gal, p_q, mode=GALLERY_RANK):
    """Identity and retrieval for one split given eyes-closed probabilities."""
    codes, sc, pred = identify(identity_features(bp_g), gal_codes, identity_features(bp_q))
    gal_ec = assign_gallery_condition(p_gal, occipital_alpha(bp_g), gal_codes, mode)
    ranked = [rank_candidates(p_q[i], pred[i], gal_ids, gal_codes, gal_ec, p_gal) for i in range(len(q_ids))]
    return {"codes": codes, "scores": sc, "pred": pred, "gal_ec": gal_ec, "ranked": ranked}


def metrics(res, gal_codes, gal_cond, q_codes, q_cond) -> dict:
    """Top-1, Precision@10 and per-query details against known labels."""
    top1 = res["pred"] == q_codes
    prec = []
    for i, (order, _) in enumerate(res["ranked"]):
        prec.append(np.mean((gal_cond[order] == q_cond[i]) & (gal_codes[order] != q_codes[i])))
    return {"top1": float(top1.mean()), "precision_at_10": float(np.mean(prec)),
            "gallery_condition_acc": float(np.mean(res["gal_ec"] == (gal_cond == "eyesclosed"))),
            "n_queries": int(len(q_codes)), "per_query_precision": [float(p) for p in prec],
            "identity_correct": top1.tolist()}


def split_arrays(md: ModuleData, split: str):
    """Rows, band powers and label arrays of gallery and queries of one split."""
    rows = md.split_rows("archive", split)
    gal = sorted((r for r in rows if r["role"] == "gallery"), key=lambda r: r["id"])
    qry = sorted((r for r in rows if r["role"] == "query"), key=lambda r: r["id"])
    return gal, qry, features_for(md, gal), features_for(md, qry)


def fit_condition(bp: np.ndarray, cond: np.ndarray):
    """Fit the eyes-closed model on train windows."""
    return fit_checked(condition_model(), condition_features(bp), cond == "eyesclosed")


def check_method(method) -> str:
    """Return a known method name; None means the default ``v1``."""
    method = DEFAULT_METHOD if method is None else str(method)
    if method not in METHODS:
        raise ValueError(f"unknown 3.1 method {method!r}; choose one of {METHODS}")
    return method


def check_windows(x, name: str = "windows") -> np.ndarray:
    """Return windows as float64 (n, 10, samples) after shape, length and finiteness checks."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != N_CHANNELS:
        raise ValueError(f"{name}: expected shape (windows, {N_CHANNELS} channels, samples), got {x.shape}; a missing channel cannot be filled in")
    if x.shape[0] == 0 or x.shape[2] < MIN_SAMPLES:
        raise ValueError(f"{name}: need at least one window of {MIN_SAMPLES} samples, got {x.shape}")
    assert_finite(x, name=name)
    return x


def _band_log(f: np.ndarray, d: np.ndarray, band: tuple) -> np.ndarray:
    """Log of the 0.5 Hz-step band power with a 1e-8 floor."""
    return np.log(d[..., (f >= band[0]) & (f < band[1])].sum(-1) * 0.5 + 1e-8)


def eyes_features(x) -> np.ndarray:
    """30 eye features: log alpha, alpha minus log 2-6.5 Hz and alpha minus log 13-30 Hz on 10 channels."""
    x = check_windows(x, "eye windows")
    f, d = welch(x, FS, nperseg=250)
    alpha = _band_log(f, d, EYES_ALPHA)
    out = np.hstack([alpha, alpha - _band_log(f, d, EYES_LOW), alpha - _band_log(f, d, EYES_BETA)])
    assert_finite(out, name="eye features")
    return out


def eyes_model():
    """Standardised logistic regression whose decision value is positive for eyes closed."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=EYES_C, max_iter=EYES_MAX_ITER))


def check_conditions(cond) -> np.ndarray:
    """Training eye labels as an array of 'eyesclosed'/'eyesopen' with both classes present."""
    cond = np.asarray(cond).astype(str)
    found = set(np.unique(cond).tolist())
    if found != {"eyesclosed", "eyesopen"}:
        raise ValueError(f"training labels must contain exactly 'eyesclosed' and 'eyesopen', got {sorted(found)}")
    return cond


def fit_eyes(features: np.ndarray, closed: np.ndarray):
    """Fit the v2 eye model on precomputed training features."""
    return fit_checked(eyes_model(), features, np.asarray(closed, dtype=bool))


def channel_scale(x_gal: np.ndarray) -> np.ndarray:
    """Per-channel standard deviation over gallery windows and time, shape (1, 10, 1); zero variance is an error."""
    sd = x_gal.std((0, 2), keepdims=True)
    bad = np.flatnonzero(~(sd.ravel() > 0))
    if bad.size:
        raise ValueError(f"gallery channel(s) {bad.tolist()} have zero variance; a flat or missing channel cannot be scaled")
    return sd


def logcov(x: np.ndarray, floor: float = LOGCOV_FLOOR) -> np.ndarray:
    """Matrix logarithm of each window's time-centred 10 x 10 covariance (eigenvalues floored), 100 values per window."""
    c = x - x.mean(-1, keepdims=True)
    cov = np.einsum("nik,njk->nij", c, c) / x.shape[-1]
    w, v = np.linalg.eigh(cov)
    out = np.einsum("nik,nk,njk->nij", v, np.log(np.maximum(w, floor)), v).reshape(len(x), -1)
    assert_finite(out, name="log-covariance")
    return out


def logcov_blocks(x: np.ndarray, scale: np.ndarray, diffs=(0,), floor: float = LOGCOV_FLOOR) -> list:
    """Log-covariance blocks of the scaled signal and of its finite differences of the given orders."""
    xs = x / scale
    return [logcov(np.diff(xs, n=int(j), axis=-1), floor) for j in diffs]


def code_distances(blocks_g: list, blocks_q: list, gal_codes: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Squared Frobenius distance of every query to every code centroid, each block divided by its mean, blocks averaged."""
    parts = []
    for bg, bq in zip(blocks_g, blocks_q):
        cents = np.stack([bg[gal_codes == c].mean(0) for c in codes])
        d = ((bq[:, None, :] - cents[None, :, :]) ** 2).sum(-1)
        m = d.mean()
        parts.append(d / m if m > 0 else d)
    out = np.mean(parts, 0)
    assert_finite(out, name="code distances")
    return out


def assign_codes(dist: np.ndarray, assignment: str = "auto"):
    """Code index per query and the rule used; 'joint' gives exactly two queries per code (Hungarian), 'auto' uses it only for a full batch."""
    if assignment not in ASSIGNMENT:
        raise ValueError(f"assignment must be one of {ASSIGNMENT}, got {assignment!r}")
    nq, nc = dist.shape
    full = nq == PAIR * nc
    if assignment == "auto":
        assignment = "joint" if full else "nearest"
    if assignment == "joint":
        if not full:
            raise ValueError(f"joint assignment needs exactly {PAIR} queries per gallery code: {nq} queries, {nc} codes")
        _, col = linear_sum_assignment(np.repeat(dist, PAIR, axis=1))
        return col // PAIR, "joint"
    return dist.argmin(1), "nearest"


def _stat(how: str):
    """Median or mean function for a centring rule."""
    return np.median if how == "median" else np.mean


def centre_scores(scores: np.ndarray, groups: np.ndarray, how: str = "median") -> np.ndarray:
    """Subtract the median (or mean) of the scores inside every group; 'none' returns a copy."""
    if how not in CENTRING:
        raise ValueError(f"centring must be one of {CENTRING}, got {how!r}")
    scores = np.asarray(scores, dtype=np.float64)
    out = scores.copy()
    if how == "none":
        return out
    for g in np.unique(groups):
        m = groups == g
        out[m] = scores[m] - _stat(how)(scores[m])
    return out


def centre_queries(s_q: np.ndarray, pred: np.ndarray, s_gal: np.ndarray, gal_codes: np.ndarray, how: str = "median") -> np.ndarray:
    """Centre query scores inside each predicted code; a query alone in its code uses that code's gallery median (no invented pair)."""
    out = centre_scores(s_q, pred, how)
    if how == "none":
        return out
    for i, g in enumerate(pred):
        if np.count_nonzero(pred == g) == 1:
            out[i] = float(s_q[i]) - _stat(how)(np.asarray(s_gal, dtype=np.float64)[gal_codes == g])
    return out


def rank_by_product(g_c: np.ndarray, q_c: float, pred_code, gal_codes: np.ndarray, gal_ids: np.ndarray, k: int = TOP_K):
    """Top-k gallery windows outside the predicted code by the product of centred scores; ties by ascending archive_id."""
    eligible = gal_codes != pred_code
    if np.count_nonzero(eligible) < k:
        raise ValueError(f"only {np.count_nonzero(eligible)} gallery windows outside code {pred_code}, need {k}")
    sim = np.where(eligible, g_c * q_c, -np.inf)
    order = np.lexsort((gal_ids, -sim))[:k]
    top = sim[order]
    assert_finite(top, name="similarity")
    if len(set(gal_ids[order].tolist())) != k or np.any(np.diff(top) > 0):
        raise ValueError("ranking must hold distinct archive ids with non-increasing similarity")
    return order, top


def check_gallery(gal_ids, gal_codes, q_ids, n_gal: int, n_q: int, k: int = TOP_K):
    """Validate identifiers and gallery groups; return gallery ids, codes and query ids as arrays."""
    gal_ids, gal_codes, q_ids = np.asarray(gal_ids).astype(str), np.asarray(gal_codes).astype(str), np.asarray(q_ids).astype(str)
    if len(gal_ids) != n_gal or len(gal_codes) != n_gal or len(q_ids) != n_q:
        raise ValueError("ids, codes and windows differ in length")
    if len(set(gal_ids.tolist())) != n_gal or len(set(q_ids.tolist())) != n_q or set(gal_ids.tolist()) & set(q_ids.tolist()):
        raise ValueError("archive ids must be unique and a query cannot be part of the gallery")
    codes, counts = np.unique(gal_codes, return_counts=True)
    small = codes[counts < MIN_GALLERY_PER_CODE]
    if small.size:
        raise ValueError(f"gallery codes {small.tolist()} have fewer than {MIN_GALLERY_PER_CODE} windows; median centring needs a group")
    if n_gal < k:
        raise ValueError(f"gallery of {n_gal} windows is smaller than k={k}")
    return gal_ids, gal_codes, q_ids


def run_split_v2(x_g, x_q, gal_ids, gal_codes, q_ids, s_gal, s_q, centring: str = "median", diffs=(0,),
                 assignment: str = "auto", floor: float = LOGCOV_FLOOR, k: int = TOP_K) -> dict:
    """Identity and retrieval of one split with the v2 prototype given raw eye decision scores (positive = closed)."""
    x_g, x_q = check_windows(x_g, "gallery"), check_windows(x_q, "queries")
    gal_ids, gal_codes, q_ids = check_gallery(gal_ids, gal_codes, q_ids, len(x_g), len(x_q), k)
    s_gal, s_q = np.asarray(s_gal, dtype=np.float64), np.asarray(s_q, dtype=np.float64)
    if s_gal.shape != (len(x_g),) or s_q.shape != (len(x_q),):
        raise ValueError("one eye score per gallery window and per query is required")
    assert_finite(s_gal, s_q, name="eye scores")
    codes = np.unique(gal_codes)
    scale = channel_scale(x_g)
    dist = code_distances(logcov_blocks(x_g, scale, diffs, floor), logcov_blocks(x_q, scale, diffs, floor), gal_codes, codes)
    idx, used = assign_codes(dist, assignment)
    pred = codes[idx]
    g_c = centre_scores(s_gal, gal_codes, centring)
    q_c = centre_queries(s_q, pred, s_gal, gal_codes, centring)
    ranked = [rank_by_product(g_c, q_c[i], pred[i], gal_codes, gal_ids, k) for i in range(len(q_ids))]
    return {"method": "v2", "codes": codes, "scores": -dist, "distances": dist, "pred": pred, "assignment": used,
            "gal_ec": g_c > 0, "q_ec": q_c > 0, "gal_score": g_c, "q_score": q_c, "q_raw": s_q, "ranked": ranked}


def fit(x_train, cond_train, method=DEFAULT_METHOD, train_ids=None, **options) -> dict:
    """Fit the trainable eye model of a method on training windows only and return a model dictionary."""
    method = check_method(method)
    x = check_windows(x_train, "train windows")
    cond = check_conditions(cond_train)
    if len(cond) != len(x):
        raise ValueError("one label per training window is required")
    ids = None if train_ids is None else [str(i) for i in train_ids]
    if method == "v1":
        return {"method": "v1", "condition_model": fit_condition(band_powers(x), cond), "n_train": len(x), "train_ids": ids,
                "params": {"bands": BANDS, "occipital": OCCIPITAL, "gallery_rank": GALLERY_RANK, "condition_c": CONDITION_C}}
    params = {**V2_PARAMS, **options}
    unknown = set(params) - set(V2_PARAMS)
    if unknown or params["centring"] not in CENTRING or params["assignment"] not in ASSIGNMENT:
        raise ValueError(f"bad v2 options {options}")
    params["diffs"] = tuple(int(j) for j in params["diffs"])
    eyes = fit_eyes(eyes_features(x), cond == "eyesclosed")
    return {"method": "v2", "eyes_model": eyes, "n_train": len(x), "train_ids": ids,
            "params": {**params, "eyes_c": EYES_C, "eyes_bands": {"alpha": EYES_ALPHA, "low": EYES_LOW, "beta": EYES_BETA}}}


def eye_scores(model: dict, x) -> np.ndarray:
    """Eye score per window: P(eyes closed) for v1, logistic decision value for v2."""
    x = check_windows(x, "windows")
    if check_method(model["method"]) == "v1":
        return call_checked(model["condition_model"].predict_proba, condition_features(band_powers(x)))[:, 1]
    return call_checked(model["eyes_model"].decision_function, eyes_features(x))


def search(model: dict, x_gal, gal_ids, gal_codes, x_q, q_ids, assignment: str | None = None, k: int = TOP_K) -> dict:
    """Identify the code of every query and rank k gallery windows of other codes with a fitted model."""
    method = check_method(model["method"])
    x_gal, x_q = check_windows(x_gal, "gallery"), check_windows(x_q, "queries")
    gal_ids, gal_codes, q_ids = check_gallery(gal_ids, gal_codes, q_ids, len(x_gal), len(x_q), k)
    s_gal, s_q = eye_scores(model, x_gal), eye_scores(model, x_q)
    if method == "v1":
        res = run_split(band_powers(x_gal), band_powers(x_q), gal_ids, gal_codes, q_ids, s_gal, s_q)
        return {**res, "method": "v1", "assignment": "nearest", "gal_score": s_gal, "q_score": s_q, "q_raw": s_q, "q_ec": s_q > 0.5}
    p = model["params"]
    return run_split_v2(x_gal, x_q, gal_ids, gal_codes, q_ids, s_gal, s_q, p["centring"], p["diffs"],
                        assignment or p["assignment"], p["floor"], k)


def save_model(model: dict, path: Path) -> str:
    """Store a fitted model dictionary with joblib."""
    check_method(model.get("method"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return str(path)


def load_model(path: Path) -> dict:
    """Load a model written by :func:`save_model`; joblib executes pickled code, so only local trusted files are allowed."""
    model = joblib.load(Path(path))
    if not isinstance(model, dict) or check_method(model.get("method")) not in METHODS:
        raise ValueError(f"{path} is not a 3.1 model")
    needed = "condition_model" if model["method"] == "v1" else "eyes_model"
    if needed not in model or "params" not in model:
        raise ValueError(f"{path} lacks {needed} or params")
    return model


def figure_example(path: Path, md: ModuleData, gal, qry, res, qi: int, label: str = "") -> str:
    """Spectra of one validation query, its predicted code's gallery and its ten neighbours with hits marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xg = md.load_many("archive", [r["id"] for r in gal]).astype(np.float64)
    xq = md.load("archive", qry[qi]["id"]).astype(np.float64)
    f, pq = welch(xq, FS, nperseg=250)
    _, pg = welch(xg, FS, nperseg=250)
    band = (f >= 1) & (f <= 40)
    order, sim = res["ranked"][qi]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    for rank, j in enumerate(order):
        hit = gal[j]["condition"] == qry[qi]["condition"] and gal[j]["subject"] != qry[qi]["subject"]
        ax[0].semilogy(f[band], pg[j].mean(0)[band], color="tab:green" if hit else "tab:red", lw=0.8, alpha=0.7)
    own = [j for j, r in enumerate(gal) if r["subject"] == res["pred"][qi]]
    ax[0].semilogy(f[band], pg[own].mean((0, 1))[band], "k--", lw=1.2, label="predicted code, gallery mean")
    ax[0].semilogy(f[band], pq.mean(0)[band], "b", lw=2, label="query")
    ax[0].set_xlabel("Hz")
    ax[0].set_ylabel("PSD, uV^2/Hz (channel mean)")
    ax[0].set_title("Query and ten neighbours (green = relevant, red = not)" + (f", {label}" if label else ""))
    ax[0].legend(fontsize=8)
    ax[1].axis("off")
    lines = [f"query {qry[qi]['id']}: true {qry[qi]['condition']}, predicted code {res['pred'][qi]}",
             f"identity correct: {res['pred'][qi] == qry[qi]['subject']}", ""]
    for rank, (j, s) in enumerate(zip(order, sim), 1):
        hit = gal[j]["condition"] == qry[qi]["condition"] and gal[j]["subject"] != qry[qi]["subject"]
        lines.append(f"{rank:2d} {gal[j]['id']} code {gal[j]['subject'][:6]} {gal[j]['condition']:10s} sim {s:.3f} {'hit' if hit else 'miss'}")
    ax[1].text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def load_split(md: ModuleData, split: str) -> dict:
    """Signals, band powers and labels of a train or validation split: gallery then queries, each sorted by archive_id."""
    if split not in ("train", "validation"):
        raise ValueError("research and v2 evaluation read only the train and validation splits")
    gal, qry, bp_g, bp_q = split_arrays(md, split)
    rows = gal + qry
    x = md.load_many("archive", [r["id"] for r in rows]).astype(np.float64)
    return {"rows": rows, "gal": gal, "qry": qry, "x": x, "bp": np.vstack([bp_g, bp_q]),
            "ids": np.array([r["id"] for r in rows]), "codes": np.array([r["subject"] for r in rows]),
            "cond": np.array([r["condition"] for r in rows]), "gallery": np.array([r["role"] == "gallery" for r in rows])}


def loso_scores(features: np.ndarray, closed: np.ndarray, codes: np.ndarray, method: str) -> np.ndarray:
    """Out-of-person eye scores: every person's windows scored by a model fitted on the other people only."""
    out = np.zeros(len(features))
    for person in np.unique(codes):
        m = codes == person
        if method == "v1":
            clf = fit_checked(condition_model(), features[~m], closed[~m])
            out[m] = call_checked(clf.predict_proba, features[m])[:, 1]
        else:
            out[m] = call_checked(fit_eyes(features[~m], closed[~m]).decision_function, features[m])
    return out


def evaluate(res: dict, gal_codes, gal_cond, q_codes, q_cond) -> dict:
    """Integer and fractional Top-1 and P@10 of one search result against known labels (labels joined only here)."""
    mt = metrics(res, np.asarray(gal_codes), np.asarray(gal_cond), np.asarray(q_codes), np.asarray(q_cond))
    hits = [int(round(p * TOP_K)) for p in mt["per_query_precision"]]
    if "q_ec" in res:
        mt["query_condition_acc"] = float(np.mean(np.asarray(res["q_ec"]) == (np.asarray(q_cond) == "eyesclosed")))
    return {**mt, "top1_k": int(np.sum(mt["identity_correct"])), "hits": hits, "hits_sum": int(sum(hits)),
            "of": TOP_K * len(hits)}


def split_variants(d: dict, gal: np.ndarray, qry: np.ndarray, s1: tuple, s2: tuple, variants=VARIANTS) -> dict:
    """Run v1 and every v2 variant on one gallery/query split with given eye scores; return search results."""
    out = {"v1": run_split(d["bp"][gal], d["bp"][qry], d["ids"][gal], d["codes"][gal], d["ids"][qry], s1[0], s1[1])}
    out["v1"]["q_ec"] = np.asarray(s1[1]) > 0.5
    for name, opt in variants.items():
        out[name] = run_split_v2(d["x"][gal], d["x"][qry], d["ids"][gal], d["codes"][gal], d["ids"][qry], s2[0], s2[1], **opt)
    return out


def group_scores(d: dict, cf: np.ndarray, ef: np.ndarray, held):
    """Held-out mask and eye scores of the held-out windows from v1 and v2 models fitted on the other people only."""
    test = np.isin(d["codes"], list(held))
    tr = ~test
    if not test.any() or not tr.any():
        raise ValueError("held-out group must leave people on both sides")
    closed = d["cond"] == "eyesclosed"
    clf = fit_checked(condition_model(), cf[tr], closed[tr])
    p1 = call_checked(clf.predict_proba, cf[test])[:, 1]
    s2 = call_checked(fit_eyes(ef[tr], closed[tr]).decision_function, ef[test])
    return test, p1, s2


def group_split(d: dict, cf: np.ndarray, ef: np.ndarray, held, variants=VARIANTS) -> dict:
    """Fit both eye models on train people outside ``held`` and evaluate every method on the held-out people."""
    test, p1, s2 = group_scores(d, cf, ef, held)
    gal, qry = test & d["gallery"], test & ~d["gallery"]
    pos = {j: i for i, j in enumerate(np.flatnonzero(test))}
    gi, qi = [pos[j] for j in np.flatnonzero(gal)], [pos[j] for j in np.flatnonzero(qry)]
    res = split_variants(d, gal, qry, (p1[gi], p1[qi]), (s2[gi], s2[qi]), variants)
    lab = (d["codes"][gal], d["cond"][gal], d["codes"][qry], d["cond"][qry])
    return {name: evaluate(r, *lab) for name, r in res.items()}


def summarise(values: np.ndarray) -> dict:
    """Mean, median and 10th/90th percentiles of per-split values."""
    v = np.asarray(values, dtype=np.float64)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90))}


def compare(new: np.ndarray, old: np.ndarray) -> dict:
    """Wins, ties and losses of ``new`` against ``old`` after rounding differences to 6 decimals."""
    d = np.round(np.asarray(new) - np.asarray(old), 6)
    return {"wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum())}


def group_sweep(d: dict, sizes=SWEEP_SIZES, variants=VARIANTS) -> list:
    """All combinations of held-out train people for each size, with per-split metrics and aggregates."""
    cf, ef = condition_features(d["bp"]), eyes_features(d["x"])
    people = np.unique(d["codes"])
    out = []
    for size in sizes:
        rows = []
        for held in combinations(people.tolist(), size):
            r = group_split(d, cf, ef, held, variants)
            row = {"held": list(held)}
            for name in ["v1", *variants]:
                row[name] = {"top1": r[name]["top1"], "p10": r[name]["precision_at_10"]}
            row["v2_query"] = [{"code_ok": bool(ok), "hits": h} for ok, h in zip(r["v2"]["identity_correct"], r["v2"]["hits"])]
            rows.append(row)
        entry = {"held_out": size, "splits": len(rows), "methods": {}}
        for name in ["v1", *variants]:
            entry["methods"][name] = {m: summarise([row[name][m] for row in rows]) for m in ("top1", "p10")}
        v1p, v2p = np.array([r["v1"]["p10"] for r in rows]), np.array([r["v2"]["p10"] for r in rows])
        v1t, v2t = np.array([r["v1"]["top1"] for r in rows]), np.array([r["v2"]["top1"] for r in rows])
        entry["p10_vs_v1"], entry["top1_vs_v1"] = compare(v2p, v1p), compare(v2t, v1t)
        qs = [q for r in rows for q in r["v2_query"]]
        ok = np.array([q["code_ok"] for q in qs])
        hits = np.array([q["hits"] for q in qs])
        entry["v2_error_analysis"] = {
            "queries": int(len(qs)), "code_ok": int(ok.sum()),
            "p10_when_code_ok": float(hits[ok].mean() / TOP_K) if ok.any() else None,
            "p10_when_code_wrong": float(hits[~ok].mean() / TOP_K) if (~ok).any() else None,
            "zero_hit_queries": int((hits == 0).sum()), "zero_hit_with_wrong_code": int(((hits == 0) & ~ok).sum())}
        entry["rows"] = [{k: v for k, v in r.items() if k != "v2_query"} for r in rows]
        out.append(entry)
    return out


def query_record(row: dict, res: dict, gal_rows: list, ev: dict, i: int) -> dict:
    """Per-query prediction record of one method: predicted code, eye score and ten labelled neighbours."""
    order, sim = res["ranked"][i]
    eyes = "closed" if row["condition"] == "eyesclosed" else "open"
    nb = []
    for rank, (j, s) in enumerate(zip(order, sim), 1):
        g = gal_rows[j]
        nb.append({"rank": rank, "id": g["id"], "code": g["subject"], "eyes": "closed" if g["condition"] == "eyesclosed" else "open",
                   "eyes_pred": "closed" if bool(res["gal_ec"][j]) else "open", "score": round(float(s), 6),
                   "hit": bool(g["condition"] == row["condition"] and g["subject"] != row["subject"])})
    return {"pred_code": str(res["pred"][i]), "code_ok": bool(res["pred"][i] == row["subject"]),
            "eyes_pred": "closed" if bool(res["q_ec"][i]) else "open", "eyes_ok": bool(res["q_ec"][i]) == (eyes == "closed"),
            "eyes_score": round(float(res["q_score"][i]), 6), "eyes_raw": round(float(res["q_raw"][i]), 6),
            "assignment": res.get("assignment", "nearest"), "neighbours": nb, "hits": int(ev["hits"][i])}


def _num(x: float, digits: int = 2) -> str:
    """Russian decimal comma formatting."""
    return f"{x:.{digits}f}".replace(".", ",")


def explain_query(q: dict, queries: list) -> str:
    """Short Russian explanation of one validation query built only from its computed numbers."""
    v1, v2 = q["by_method"]["v1"], q["by_method"]["v2"]
    true = RU_EYES[q["eyes"]]
    if v1["code_ok"] and v2["code_ok"]:
        parts = [f"Код {q['code']} обе версии нашли верно."]
    else:
        parts = [f"Код: текущая версия - {'верно' if v1['code_ok'] else 'ошибка, ' + v1['pred_code']}, "
                 f"прототип - {'верно' if v2['code_ok'] else 'ошибка, ' + v2['pred_code']}."]
    wrong_gal = sum(1 for n in v1["neighbours"] if n["eyes_pred"] != n["eyes"])
    if not v1["eyes_ok"]:
        parts.append(f"Текущая версия сравнила вероятность закрытых глаз {_num(v1['eyes_score'], 3)} с порогом 0,5 и отнесла "
                     f"запрос к режиму «глаза {RU_EYES[v1['eyes_pred']]}», хотя глаза {true}. Поэтому соседи взяты из "
                     f"противоположного режима: {v1['hits']}/10.")
    else:
        tail = f" Неверный режим в галерее у {wrong_gal} из 10 соседей." if wrong_gal else ""
        parts.append(f"Текущая версия верно определила режим запроса (вероятность закрытых глаз {_num(v1['eyes_score'], 3)}): "
                     f"{v1['hits']}/10.{tail}")
    mates = [o for o in queries if o["id"] != q["id"] and o["by_method"]["v2"]["pred_code"] == v2["pred_code"]]
    if mates:
        mate = mates[0]["by_method"]["v2"]["eyes_raw"]
        same = ""
        if v2["eyes_raw"] > 0 and mate > 0:
            same = ", обе выше нуля, то есть без центрирования оба запроса выглядели бы как «глаза закрыты»"
        elif v2["eyes_raw"] < 0 and mate < 0:
            same = ", обе ниже нуля, то есть без центрирования оба запроса выглядели бы как «глаза открыты»"
        parts.append(f"Прототип сравнивает запрос со вторым запросом того же кода: оценки {_num(v2['eyes_raw'])} и {_num(mate)}"
                     f"{same}. После вычитания медианы пары остаётся {_num(v2['eyes_score'])}, значит «глаза "
                     f"{RU_EYES[v2['eyes_pred']]}». Окна галереи центрируются по медиане своего кода: {v2['hits']}/10.")
    else:
        parts.append(f"Прототип центрирует оценку по медиане галереи предсказанного кода: {_num(v2['eyes_score'])}, "
                     f"«глаза {RU_EYES[v2['eyes_pred']]}», {v2['hits']}/10.")
    if v1["hits"] == v2["hits"]:
        parts.append("Выигрыша на этом запросе нет.")
    return " ".join(parts)


def psd_db(x: np.ndarray):
    """Frequencies 1-40 Hz and 10*log10 of the channel-mean Welch PSD (uV^2/Hz) per window."""
    f, p = welch(x, FS, nperseg=250)
    band = (f >= 1) & (f <= 40)
    out = 10 * np.log10(p.mean(1)[:, band])
    assert_finite(out, name="psd_db")
    return f[band], out


def stand_export(report: dict, val: dict, path: Path) -> dict:
    """Build and write the stand JSON for the archive section from computed research results (no raw EEG)."""
    freq, spectra = psd_db(val["x"])
    windows = {}
    for i, r in enumerate(val["rows"]):
        windows[r["id"]] = {"code": r["subject"], "eyes": "closed" if r["condition"] == "eyesclosed" else "open",
                            "role": r["role"], "psd_db": [round(float(v), 4) for v in spectra[i]]}
    queries = report["validation"]["queries"]
    rep_v = report["validation"]
    totals = {m: {"top1": rep_v[m]["top1_k"], "n": rep_v[m]["n_queries"], "hits": rep_v[m]["hits_sum"], "of": rep_v[m]["of"]}
              for m in METHODS}
    sweep = []
    for e in report["sweep"]:
        rows = e["rows"]
        lost = [{"held": r["held"], "v1_p10": round(r["v1"]["p10"], 6), "v2_p10": round(r["v2"]["p10"], 6),
                 "v1_top1": round(r["v1"]["top1"], 6), "v2_top1": round(r["v2"]["top1"], 6)}
                for r in rows if round(r["v2"]["p10"] - r["v1"]["p10"], 6) < 0]
        sweep.append({"held_out": e["held_out"], "splits": e["splits"],
                      "top1": {m: round(e["methods"][m]["top1"]["mean"], 6) for m in METHODS},
                      "p10": {m: round(e["methods"][m]["p10"]["mean"], 6) for m in METHODS},
                      "top1_dist": {m: e["methods"][m]["top1"] for m in METHODS},
                      "p10_dist": {m: e["methods"][m]["p10"] for m in METHODS},
                      "p10_wins": e["p10_vs_v1"]["wins"], "p10_ties": e["p10_vs_v1"]["ties"], "p10_losses": e["p10_vs_v1"]["losses"],
                      "top1_wins": e["top1_vs_v1"]["wins"], "top1_ties": e["top1_vs_v1"]["ties"], "top1_losses": e["top1_vs_v1"]["losses"],
                      "ablation": {n: {"top1": round(e["methods"][n]["top1"]["mean"], 6), "p10": round(e["methods"][n]["p10"]["mean"], 6)}
                                   for n in e["methods"]},
                      "per_split": {f"{m}_{k}": [round(r[m][k], 6) for r in rows] for m in METHODS for k in ("p10", "top1")},
                      "held": [r["held"] for r in rows], "lost": lost})
    td = report["train_diag"]
    abl = td["ablation"]
    names = [("logcov raw", "logcov_nearest", "log-cov, ближайший центр"), ("+ joint assignment", "v2", "log-cov, назначение пар"),
             ("mean centring", "mean_centring", "центрирование по среднему"), ("median centring", "v2", "центрирование по медиане"),
             ("+ differences", "with_diffs", "добавлены разности"), ("no centring", "no_centring", "без центрирования")]
    payload = {
        "generated": now_msk(), "code": environment()["code"], "split": "validation",
        "methods": [
            {"id": "v1", "name": "Текущая версия (конкурсная)", "selected": True, "experimental": False,
             "desc": "Код - косинус профиля из 70 логарифмов мощности к центрам кодов. Режим глаз - вероятность закрытых глаз "
                     "с порогом 0,5 для запроса; в галерее пять окон с самой сильной затылочной альфой на код считаются закрытыми."},
            {"id": "v2", "name": "Прототип: log-cov, назначение пар, медиана", "selected": False, "experimental": True,
             "desc": "Код - матричный логарифм ковариации 10 x 10, два запроса на код по венгерскому алгоритму. Режим глаз - "
                     "логистическая регрессия на 30 спектральных признаках, оценки центрируются медианой внутри кода галереи "
                     "и внутри пары запросов. Экспериментальный результат после конкурса, в отправленных CSV его нет."}],
        "freq": [round(float(v), 2) for v in freq], "psd_def": "10*log10(mean over 10 channels of Welch PSD, uV^2/Hz), Welch 125 Hz, nperseg 250",
        "windows": windows, "queries": queries, "totals": totals,
        "single_query": report["validation"].get("single_query_totals"),
        "sweep": sweep,
        "train_diag": {"codes": td["codes"], "top1": {m: [td[m]["top1_k"], td[m]["n_queries"]] for m in METHODS},
                       "p10": {m: [td[m]["hits_sum"], td[m]["of"]] for m in METHODS},
                       "ablation": [{"name": n, "label_ru": ru, "variant": v, "top1": [abl[v]["top1_k"], abl[v]["n_queries"]],
                                     "p10": [abl[v]["hits_sum"], abl[v]["of"]]} for n, v, ru in names]},
        "validation_ablation": [{"variant": n, "top1": [v["top1_k"], v["n_queries"]], "hits": [v["hits_sum"], v["of"]]}
                                for n, v in report["validation"]["variants"].items()],
        "hypothesis": {k: report["hypothesis"][k] for k in ("statement", "supported_on_sweep", "validation_with_diffs", "caveat")},
        "explain": {q["id"]: explain_query(q, queries) for q in queries},
        "notes": {"hit": "окно другого человека с тем же режимом глаз", "overlap": "разбиения перекрываются",
                  "validation": "3 человека validation не подтверждают качество на 12 неизвестных людях",
                  "criterion": report["criterion"], "decision": report["decision"]}}
    write_json(Path(path), payload)
    return payload


def validation_block(tr: dict, val: dict) -> dict:
    """Fit both methods on all train windows, search the validation split, and record per-query predictions."""
    models = {m: fit(tr["x"], tr["cond"], m, train_ids=tr["ids"]) for m in METHODS}
    g, q = val["gallery"], ~val["gallery"]
    lab = (val["codes"][g], val["cond"][g], val["codes"][q], val["cond"][q])
    out, res = {}, {}
    for m in METHODS:
        res[m] = search(models[m], val["x"][g], val["ids"][g], val["codes"][g], val["x"][q], val["ids"][q])
        out[m] = evaluate(res[m], *lab)
    queries = []
    for i, row in enumerate(val["qry"]):
        queries.append({"id": row["id"], "code": row["subject"], "eyes": "closed" if row["condition"] == "eyesclosed" else "open",
                        "by_method": {m: query_record(row, res[m], val["gal"], out[m], i) for m in METHODS}})
    single = [search(models["v2"], val["x"][g], val["ids"][g], val["codes"][g], val["x"][q][i:i + 1], val["ids"][q][i:i + 1])
              for i in range(int(q.sum()))]
    s_hits = [int(evaluate(s, lab[0], lab[1], lab[2][i:i + 1], lab[3][i:i + 1])["hits"][0]) for i, s in enumerate(single)]
    s_ok = [bool(s["pred"][0] == lab[2][i]) for i, s in enumerate(single)]
    out["single_query_totals"] = {"method": "v2", "assignment": "nearest", "top1": int(sum(s_ok)), "n": len(s_ok),
                                  "hits": int(sum(s_hits)), "of": TOP_K * len(s_hits), "per_query_hits": s_hits,
                                  "rule": "each query searched alone: nearest code centroid, query centred by its predicted code's gallery median"}
    s_g, s_q = eye_scores(models["v2"], val["x"][g]), eye_scores(models["v2"], val["x"][q])
    out["variants"] = {}
    for name, opt in VARIANTS.items():
        e = evaluate(run_split_v2(val["x"][g], val["x"][q], val["ids"][g], val["codes"][g], val["ids"][q], s_g, s_q, **opt), *lab)
        out["variants"][name] = {"top1_k": e["top1_k"], "n_queries": e["n_queries"], "hits_sum": e["hits_sum"], "of": e["of"], "hits": e["hits"]}
    out["queries"] = queries
    return {"block": out, "models": models, "res": res}


def train_diagnostic(tr: dict) -> dict:
    """12-code train split with leave-one-person-out eye scores (mixed folds), v1, v2 and ablations."""
    closed = tr["cond"] == "eyesclosed"
    p1 = loso_scores(condition_features(tr["bp"]), closed, tr["codes"], "v1")
    s2 = loso_scores(eyes_features(tr["x"]), closed, tr["codes"], "v2")
    g, q = tr["gallery"], ~tr["gallery"]
    res = split_variants(tr, g, q, (p1[g], p1[q]), (s2[g], s2[q]))
    lab = (tr["codes"][g], tr["cond"][g], tr["codes"][q], tr["cond"][q])
    ev = {n: evaluate(r, *lab) for n, r in res.items()}
    per_query = [{"id": tr["ids"][q][i], "code": tr["codes"][q][i], "eyes": tr["cond"][q][i],
                  **{n: {"pred_code": str(res[n]["pred"][i]), "hits": ev[n]["hits"][i]} for n in res}}
                 for i in range(int(q.sum()))]
    return {"codes": int(len(np.unique(tr["codes"][g]))), "v1": ev["v1"], "v2": ev["v2"],
            "ablation": {n: ev[n] for n in VARIANTS}, "per_query": per_query,
            "note": "eye scores of every person come from a model fitted on the other 11 train people; identity uses the whole train gallery"}


def decide(report: dict) -> dict:
    """Apply the pre-registered criterion to the computed numbers."""
    per_size, ok = [], True
    for e in report["sweep"]:
        mm = e["methods"]
        a = mm["v2"]["p10"]["mean"] > mm["v1"]["p10"]["mean"]
        b = mm["v2"]["top1"]["mean"] >= mm["v1"]["top1"]["mean"]
        c = e["p10_vs_v1"]["wins"] > e["p10_vs_v1"]["losses"]
        per_size.append({"held_out": e["held_out"], "p10_mean_higher": a, "top1_not_lower": b, "wins_gt_losses": c})
        ok = ok and a and b and c
    v = report["validation"]
    val_ok = v["v2"]["top1_k"] >= v["v1"]["top1_k"] and v["v2"]["hits_sum"] >= v["v1"]["hits_sum"]
    factors = {}
    for name, metric in (("logcov_nearest", "top1"), ("mean_centring", "p10"), ("no_centring", "p10"), ("with_diffs", "p10")):
        factors[name] = {"metric": metric, "v2_better_all_sizes": all(e["methods"]["v2"][metric]["mean"] > e["methods"][name][metric]["mean"] for e in report["sweep"]),
                         "variant_better_all_sizes": all(e["methods"][name][metric]["mean"] > e["methods"]["v2"][metric]["mean"] for e in report["sweep"])}
    return {"per_size": per_size, "validation_not_worse": bool(val_ok), "recommended_experimental": bool(ok and val_ok),
            "default_method": DEFAULT_METHOD, "factors": factors}


def hypothesis(report: dict) -> dict:
    """Check of the main remaining v2 error: identity mistakes, and whether difference blocks reduce them on every size."""
    sizes = {}
    for e in report["sweep"]:
        mm = e["methods"]
        sizes[str(e["held_out"])] = {"error_analysis": e["v2_error_analysis"],
                                     "top1": {"v2": mm["v2"]["top1"]["mean"], "with_diffs": mm["with_diffs"]["top1"]["mean"]},
                                     "p10": {"v2": mm["v2"]["p10"]["mean"], "with_diffs": mm["with_diffs"]["p10"]["mean"]}}
    better = all(v["top1"]["with_diffs"] > v["top1"]["v2"] and v["p10"]["with_diffs"] > v["p10"]["v2"] for v in sizes.values())
    v = report["validation"]["variants"]["with_diffs"]
    return {"statement": "Most remaining v2 retrieval losses come with a wrong code (a mixed query pair); adding log-covariance blocks "
                         "of the first and second differences should raise mean Top-1 and P@10 for every held-out size.",
            "per_size": sizes, "supported_on_sweep": bool(better),
            "validation_with_diffs": {"top1": [v["top1_k"], v["n_queries"]], "hits": [v["hits_sum"], v["of"]]},
            "caveat": "difference blocks were already tried by the audit on train and validation and are chosen on the same train "
                      "people that the sweep uses; v2 keeps the specified single block until an independent check"}


def figure_sweep(path: Path, sweep: list) -> str:
    """Histograms of per-split P@10 and Top-1 differences (v2 minus v1) for every held-out size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, len(sweep), figsize=(4.2 * len(sweep), 6.4), squeeze=False)
    for col, e in enumerate(sweep):
        for row, key in enumerate(("p10", "top1")):
            d = np.array([r["v2"][key] - r["v1"][key] for r in e["rows"]])
            ax[row, col].hist(d, bins=np.linspace(-1.025, 1.025, 42), color="tab:blue")
            ax[row, col].axvline(0, color="k", lw=0.8)
            w = compare([r["v2"][key] for r in e["rows"]], [r["v1"][key] for r in e["rows"]])
            ax[row, col].set_title(f"{e['held_out']} held out, {e['splits']} splits: {key} v2-v1\n"
                                   f"wins {w['wins']}, ties {w['ties']}, losses {w['losses']}", fontsize=9)
            ax[row, col].set_xlabel(f"{key} difference")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def research(module_dir: Path, out_dir: Path, stand_path: Path | None = None, sizes=SWEEP_SIZES) -> dict:
    """Post-final comparison of v1 and v2 on validation, the train diagnostic and the group sweep; writes JSON, TSV-ready numbers, figures and the stand export."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = now_msk()
    write_json(out_dir / "results.json", {"criterion": CRITERION, "criterion_registered": started, "status": "running"})
    md = ModuleData(module_dir)
    tr, val = load_split(md, "train"), load_split(md, "validation")
    vb = validation_block(tr, val)
    report = {"criterion": CRITERION, "criterion_registered": started, "environment": environment(), "seed": None,
              "seed_note": "no random state is used: lbfgs logistic regression, eigh and the Hungarian solver are deterministic",
              "params": {"v1": vb["models"]["v1"]["params"], "v2": vb["models"]["v2"]["params"], "variants": VARIANTS,
                         "top_k": TOP_K, "pair": PAIR},
              "data": {"train": {"people": int(len(np.unique(tr["codes"]))), "windows": int(len(tr["ids"])),
                                 "gallery": int(tr["gallery"].sum()), "queries": int((~tr["gallery"]).sum())},
                       "validation": {"people": int(len(np.unique(val["codes"]))), "windows": int(len(val["ids"])),
                                      "gallery": int(val["gallery"].sum()), "queries": int((~val["gallery"]).sum())},
                       "test_signals_read": len(md.test_reads)},
              "validation": vb["block"]}
    report["train_diag"] = train_diagnostic(tr)
    report["sweep"] = group_sweep(tr, sizes)
    report["decision"] = decide(report)
    report["hypothesis"] = hypothesis(report)
    fig = out_dir / "figures"
    fig.mkdir(exist_ok=True)
    report["figures"] = {"sweep": figure_sweep(fig / "sweep.png", report["sweep"])}
    gains = [(q["by_method"]["v2"]["hits"] - q["by_method"]["v1"]["hits"], q["id"]) for q in report["validation"]["queries"]]
    best = sorted(gains, key=lambda t: (-t[0], t[1]))[0][1]
    qi = [r["id"] for r in val["qry"]].index(best)
    for m in METHODS:
        report["figures"][f"example_{m}"] = figure_example(fig / f"example_{m}_{best}.png", md, val["gal"], val["qry"], vb["res"][m], qi, m)
    model_path = save_model(vb["models"]["v2"], out_dir / "models" / "m31_v2.joblib")
    again = load_model(model_path)
    g, q = val["gallery"], ~val["gallery"]
    re = search(again, val["x"][g], val["ids"][g], val["codes"][g], val["x"][q], val["ids"][q])
    report["model"] = {"path": model_path, "round_trip_identical": bool(
        np.array_equal(re["pred"], vb["res"]["v2"]["pred"]) and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                                                                     for a, b in zip(re["ranked"], vb["res"]["v2"]["ranked"])))}
    report["data"]["test_signals_read"] = len(md.test_reads)
    report["finished"] = now_msk()
    report["status"] = "done"
    write_json(out_dir / "results.json", report)
    if stand_path is not None:
        stand_export(report, val, Path(stand_path))
        report["stand"] = str(stand_path)
    return report


def validate_v2(module_dir: Path, out: Path) -> dict:
    """Validation-mode evaluation of the v2 prototype: train diagnostic with out-of-person eye scores and validation with a model fitted on train."""
    md = ModuleData(module_dir)
    vo, mo = out / "validation" / "m31_v2", out / "models" / "m31_v2"
    vo.mkdir(parents=True, exist_ok=True)
    tr, val = load_split(md, "train"), load_split(md, "validation")
    diag = train_diagnostic(tr)
    model = fit(tr["x"], tr["cond"], "v2", train_ids=tr["ids"])
    path = save_model(model, mo / "m31_v2_model.joblib")
    model = load_model(path)
    g, q = val["gallery"], ~val["gallery"]
    res = search(model, val["x"][g], val["ids"][g], val["codes"][g], val["x"][q], val["ids"][q])
    ev = evaluate(res, val["codes"][g], val["cond"][g], val["codes"][q], val["cond"][q])
    ev["predictions"] = {i: str(c) for i, c in zip(val["ids"][q].tolist(), res["pred"])}
    ev["example_figure"] = figure_example(vo / "example_query.png", md, val["gal"], val["qry"], res, 0, "v2")
    d2 = diag["v2"]
    report = {"method": "v2", "experimental": True, "note": "post-final prototype; v1 remains the submitted method",
              "params": model["params"], "environment": environment(), "train": d2, "validation": ev, "model": path,
              "test_signals_read": len(md.test_reads)}
    write_json(vo / "results.json", report)
    return {k: {"v2": {"top1": report[k]["top1"], "P@10": report[k]["precision_at_10"], "gallery_cond": report[k]["gallery_condition_acc"],
                       "query_cond": report[k]["query_condition_acc"]}} for k in ("train", "validation")}


def validate(module_dir: Path, out: Path, method: str | None = None) -> dict:
    """Evaluate on train (condition model leave-subject-out) and on validation (model fitted on train); ``method='v2'`` evaluates the prototype."""
    if check_method(method) == "v2":
        return validate_v2(module_dir, out)
    md = ModuleData(module_dir)
    vo, mo = out / "validation" / "m31", out / "models" / "m31"
    vo.mkdir(parents=True, exist_ok=True)
    mo.mkdir(parents=True, exist_ok=True)
    report = {"note": "train has the test shape (12 codes) but is not independent: the feature set was chosen after the review looked at train"}
    tr_rows = md.split_rows("archive", "train")
    bp_tr_all = features_for(md, tr_rows)
    cond_tr = np.array([r["condition"] for r in tr_rows])
    subj_tr = np.array([r["subject"] for r in tr_rows])
    ids_tr = [r["id"] for r in tr_rows]
    p_all = np.zeros(len(tr_rows))
    for s in np.unique(subj_tr):
        m = subj_tr == s
        clf = fit_checked(condition_model(), condition_features(bp_tr_all[~m]), cond_tr[~m] == "eyesclosed")
        p_all[m] = call_checked(clf.predict_proba, condition_features(bp_tr_all[m]))[:, 1]
    final_clf = fit_condition(bp_tr_all, cond_tr)
    for split in ("train", "validation"):
        gal, qry, bp_g, bp_q = split_arrays(md, split)
        if split == "train":
            pos = {k: i for i, k in enumerate(ids_tr)}
            p_gal = p_all[[pos[r["id"]] for r in gal]]
            p_q = p_all[[pos[r["id"]] for r in qry]]
        else:
            p_gal = call_checked(final_clf.predict_proba, condition_features(bp_g))[:, 1]
            p_q = call_checked(final_clf.predict_proba, condition_features(bp_q))[:, 1]
        gal_codes = np.array([r["subject"] for r in gal])
        gal_cond = np.array([r["condition"] for r in gal])
        q_codes = np.array([r["subject"] for r in qry])
        q_cond = np.array([r["condition"] for r in qry])
        entry = {}
        for mode in ("probability", "alpha"):
            res = run_split(bp_g, bp_q, [r["id"] for r in gal], gal_codes, [r["id"] for r in qry], p_gal, p_q, mode)
            mt = metrics(res, gal_codes, gal_cond, q_codes, q_cond)
            mt["query_condition_acc"] = float(np.mean((p_q > 0.5) == (q_cond == "eyesclosed")))
            entry[f"gallery_rank_{mode}"] = mt
            if split == "validation" and mode == GALLERY_RANK:
                report["example_figure"] = figure_example(vo / "example_query.png", md, gal, qry, res, 0)
        report[split] = entry
    joblib.dump({"condition_model": final_clf, "bands": BANDS, "occipital": OCCIPITAL, "gallery_rank": GALLERY_RANK,
                 "identity": "cosine to code centroid of log band powers standardised on the split gallery"},
                mo / "m31_model.joblib")
    write_json(vo / "results.json", report)
    return {k: {m: {"top1": v["top1"], "P@10": v["precision_at_10"], "gallery_cond": v["gallery_condition_acc"],
                    "query_cond": v["query_condition_acc"]} for m, v in report[k].items()} for k in ("train", "validation")}


def final(module_dir: Path, out: Path) -> dict:
    """Single guarded build of identity.csv and retrieval.csv for the test split."""
    md = ModuleData(module_dir)
    sub = out / "submission"
    outputs = [sub / "identity.csv", sub / "retrieval.csv", out / "models" / "m31" / "m31_final.joblib"]
    with FinalRun(out, "m31", [md], outputs):
        tr_rows = md.split_rows("archive", "train")
        clf = fit_condition(features_for(md, tr_rows), np.array([r["condition"] for r in tr_rows]))
        gal, qry, bp_g, bp_q = split_arrays(md, "test")
        gal_codes = np.array([r["subject"] for r in gal])
        if len(gal) != 120 or len(qry) != 24 or len(np.unique(gal_codes)) != 12:
            raise ValueError("unexpected test gallery or query size")
        p_gal = call_checked(clf.predict_proba, condition_features(bp_g))[:, 1]
        p_q = call_checked(clf.predict_proba, condition_features(bp_q))[:, 1]
        res = run_split(bp_g, bp_q, [r["id"] for r in gal], gal_codes, [r["id"] for r in qry], p_gal, p_q)
        q_index = {r["id"]: i for i, r in enumerate(qry)}
        with open(md.root / "templates" / "identity.csv", encoding="utf-8-sig") as f:
            tmpl = list(csv.DictReader(f))
        with open(sub / "identity.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["query_id", "predicted_subject"])
            for r in tmpl:
                w.writerow([r["query_id"], res["pred"][q_index[r["query_id"]]]])
        with open(md.root / "templates" / "retrieval.csv", encoding="utf-8-sig") as f:
            rtmpl = list(csv.DictReader(f))
        with open(sub / "retrieval.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["query_id", "rank", "archive_id", "similarity"])
            for r in rtmpl:
                order, sim = res["ranked"][q_index[r["query_id"]]]
                k = int(r["rank"]) - 1
                w.writerow([r["query_id"], r["rank"], gal[order[k]]["id"], f"{sim[k]:.6f}"])
        joblib.dump({"condition_model": clf, "pred": dict(zip([r["id"] for r in qry], res["pred"].tolist())),
                     "gallery_ec": dict(zip([r["id"] for r in gal], res["gal_ec"].tolist()))}, outputs[2])
    return {"identity": str(sub / "identity.csv"), "retrieval": str(sub / "retrieval.csv")}


def main(argv=None) -> int:
    """Research command: ``python -m neuroart.m31_archive --module-dir DIR --out DIR [--stand FILE] [--sizes 3,6,9]``."""
    p = argparse.ArgumentParser(prog="python -m neuroart.m31_archive", description="3.1 post-final comparison of v1 and v2 (train and validation only)")
    p.add_argument("--module-dir", type=Path, required=True, help="03_Archive_Synthesis folder")
    p.add_argument("--out", type=Path, required=True, help="output folder outside the repository")
    p.add_argument("--stand", type=Path, help="path of the stand export archive.json")
    p.add_argument("--sizes", default=",".join(map(str, SWEEP_SIZES)), help="held-out group sizes, comma separated")
    a = p.parse_args(argv)
    rep = research(a.module_dir.expanduser().resolve(), a.out.expanduser().resolve(),
                   a.stand.expanduser().resolve() if a.stand else None, tuple(int(s) for s in a.sizes.split(",")))
    summary = {"validation": {m: [rep["validation"][m]["top1_k"], rep["validation"][m]["hits_sum"]] for m in METHODS},
               "train_diag": {m: [rep["train_diag"][m]["top1_k"], rep["train_diag"][m]["hits_sum"]] for m in METHODS},
               "sweep": [{"held_out": e["held_out"], **{m: [round(e["methods"][m]["top1"]["mean"], 4), round(e["methods"][m]["p10"]["mean"], 4)]
                                                        for m in METHODS}, "p10_vs_v1": e["p10_vs_v1"]} for e in rep["sweep"]],
               "decision": rep["decision"]["recommended_experimental"], "test_signals_read": rep["data"]["test_signals_read"]}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
