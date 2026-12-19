"""Task 3.1: person code identification and same-condition retrieval in the EEG archive.

Identity and eye condition are separated. Identity uses the cosine similarity
of a query's standardised log band-power profile (10 channels x 7 bands) to the
centroid of each gallery code; the scaler is fitted on the gallery of the same
split without labels. Eye condition uses a logistic model trained on train
windows only (occipital relative alpha, alpha/beta ratio per channel, relative
band powers). Inside each gallery code the five windows with the highest
eyes-closed probability are labelled eyes closed and the other five eyes open
(published 5+5 structure); the ranking key is occipital relative alpha, chosen
on validation over the classifier probability. Retrieval excludes the predicted
code of the query and ranks the remaining gallery windows by agreement between
the query's eyes-closed probability and the candidate's assigned condition,
then by agreement of the two probabilities, then by archive_id. A cosine
feature-similarity tie-break was measured and dropped: it favoured windows of
the query's own person and lowered train Precision@10 from 0.833 to 0.783.
"""
from __future__ import annotations

import csv
from pathlib import Path

import joblib
import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FS, ModuleData
from .guard import FinalRun, write_json
from .numerics import assert_finite, call_checked, fit_checked

BANDS = ((1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30.1), (30.1, 40.1))
OCCIPITAL = (7, 8, 9)
GALLERY_RANK = "alpha"
CONDITION_C = 0.3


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


def figure_example(path: Path, md: ModuleData, gal, qry, res, qi: int) -> str:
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
    ax[0].set_title("Query and ten neighbours (green = relevant, red = not)")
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


def validate(module_dir: Path, out: Path) -> dict:
    """Evaluate on train (condition model leave-subject-out) and on validation (model fitted on train)."""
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
