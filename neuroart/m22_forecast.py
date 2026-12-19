"""Task 2.2: forecast of the normalised beta/alpha index 5 and 10 s ahead from 20 s of EEG.

The index is computed per README on ten non-overlapping 2 s windows of the
visible interval [0, 20) s with the organizer scale.json bounds. The main
forecaster needs no training: the median of the last five window indices is
used for both horizons. Persistence (last window) and a ridge regression on
summary statistics, fitted on train people only, are reported for comparison.
Only the first 2500 samples of each record are ever used.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import SEED
from .data import ModuleData
from .features import index_windows
from .guard import FinalRun, write_json
from .numerics import call_checked, fit_checked

TABLE = "history"
HORIZONS = (5, 10)
TARGET_WINDOWS = {5: (23, 25), 10: (28, 30)}
N_LAST = 5
RIDGE_ALPHA = 3.0


def scale_bounds(md: ModuleData) -> tuple[float, float]:
    """L and H from scale.json."""
    lo, hi = json.loads((md.root / "scale.json").read_text(encoding="utf-8"))
    return float(lo), float(hi)


def queries(md: ModuleData, split: str) -> dict:
    """Query id to {5: target, 10: target} for one split (targets None on test)."""
    q = {}
    for r in md.split_rows(TABLE, split):
        q.setdefault(r["query_id"], {})[int(r["horizon_s"])] = float(r["target"]) if r["target"] != "" else None
    for k, v in q.items():
        if set(v) != set(HORIZONS):
            raise ValueError(f"{k}: horizons {sorted(v)}")
    return q


def visible(md: ModuleData, keys, lo: float, hi: float) -> dict:
    """Ten window indices per query from the first 2500 samples."""
    out = {}
    for k in keys:
        x = md.load(TABLE, k)
        if x.shape[1] < 2500:
            raise ValueError(f"{k}: fewer than 2500 samples")
        out[k] = index_windows(x[:, :2500], lo, hi)
    return out


def summary(v: np.ndarray) -> np.ndarray:
    """Last value, median of last 3 and 5, median, mean, trend slope and IQR of the visible indices."""
    t = np.arange(len(v))
    return np.array([v[-1], np.median(v[-3:]), np.median(v[-N_LAST:]), np.median(v), v.mean(),
                     np.polyfit(t, v, 1)[0], np.subtract(*np.percentile(v, [75, 25]))])


def predict_simple(method: str, v: np.ndarray, k: int = N_LAST) -> np.ndarray:
    """Training-free forecasts for both horizons."""
    if method == "persistence":
        p = v[-1]
    elif method == "median_last":
        p = np.median(v[-k:])
    else:
        raise ValueError(method)
    return np.clip(np.array([p, p]), 0, 1)


def ridge_fit_predict(Vtr: dict, Ttr: dict, Vte: dict) -> dict:
    """Ridge per horizon on summary features of training people; returns test predictions."""
    keys = list(Vtr)
    A = np.array([summary(Vtr[k]) for k in keys])
    B = np.array([summary(Vte[k]) for k in Vte])
    P = np.zeros((len(Vte), 2))
    for h, hz in enumerate(HORIZONS):
        m = fit_checked(make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA)), A, np.array([Ttr[k][hz] for k in keys]))
        P[:, h] = call_checked(m.predict, B)
    return {k: np.clip(P[i], 0, 1) for i, k in enumerate(Vte)}


def errors(P: dict, T: dict) -> dict:
    """MAE and RMSE over all pairs and per horizon."""
    keys = list(P)
    e = np.array([P[k] for k in keys]) - np.array([[T[k][h] for h in HORIZONS] for k in keys])
    out = {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "pairs": int(e.size)}
    for i, h in enumerate(HORIZONS):
        out[f"mae_{h}s"] = float(np.abs(e[:, i]).mean())
        out[f"rmse_{h}s"] = float(np.sqrt((e[:, i] ** 2).mean()))
    out["person_mae"] = {k: round(float(np.abs(e[j]).mean()), 4) for j, k in enumerate(keys)}
    return out


def evaluate_methods(Vtr, Ttr, Vva, Tva) -> dict:
    """Leave-one-person-out on train and train->validation for the three methods."""
    res = {}
    for name in ("persistence", "median_last5_main", "ridge"):
        if name == "ridge":
            lo = {}
            for k in Vtr:
                rest = {j: Vtr[j] for j in Vtr if j != k}
                lo.update(ridge_fit_predict(rest, {j: Ttr[j] for j in rest}, {k: Vtr[k]}))
            va = ridge_fit_predict(Vtr, Ttr, Vva)
        else:
            method = "persistence" if name == "persistence" else "median_last"
            lo = {k: predict_simple(method, v) for k, v in Vtr.items()}
            va = {k: predict_simple(method, v) for k, v in Vva.items()}
        res[name] = {"loso_train_people": errors(lo, Ttr), "validation_people": errors(va, Tva),
                     "validation_predictions": {k: [round(float(x), 5) for x in va[k]] for k in va}}
    return res


def window_count_curve(V: dict, T: dict) -> dict:
    """MAE per horizon for the median of the last k windows, k = 1..10 (training-free)."""
    out = {}
    for k in range(1, 11):
        P = {q: predict_simple("median_last", v, k) for q, v in V.items()}
        e = errors(P, T)
        out[k] = {"mae_5s": round(e["mae_5s"], 4), "mae_10s": round(e["mae_10s"], 4)}
    return out


def _plots(vdir: Path, Vva: dict, Tva: dict, res: dict, curve_tr: dict) -> list[str]:
    """Validation trajectories with last value, forecast and actual; error versus window count."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(Vva)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.4), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        t = np.arange(10) * 2 + 1
        ax.plot(t, Vva[k], "o-", color="#555", label="видимый индекс")
        ax.axhline(Vva[k][-1], color="#aaa", ls=":", label="последнее значение")
        p = res["median_last5_main"]["validation_predictions"][k]
        ax.plot([24, 29], p, "s", color="#1f77b4", ms=8, label="прогноз (медиана 5)")
        ax.plot([24, 29], [Tva[k][5], Tva[k][10]], "*", color="#d62728", ms=12, label="факт")
        ax.axvline(20, color="k", lw=0.8)
        ax.set_title(k)
        ax.set_xlabel("Время, с")
    np.atleast_1d(axes)[0].set_ylabel("Нормированный индекс")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(vdir / "fig_validation_forecasts.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ks = sorted(curve_tr)
    ax.plot(ks, [curve_tr[k]["mae_5s"] for k in ks], "o-", label="горизонт 5 с")
    ax.plot(ks, [curve_tr[k]["mae_10s"] for k in ks], "s-", label="горизонт 10 с")
    ax.set_xlabel("Число последних окон в медиане")
    ax.set_ylabel("MAE, 17 человек train")
    ax.legend()
    fig.tight_layout()
    fig.savefig(vdir / "fig_error_vs_windows.png", dpi=150)
    plt.close(fig)
    return [str(vdir / "fig_validation_forecasts.png"), str(vdir / "fig_error_vs_windows.png")]


def params_path(out: Path) -> Path:
    """Location of the forecaster parameters."""
    return out / "models" / "m22" / "params.json"


def save_params(md: ModuleData, out: Path, lo: float, hi: float) -> dict:
    """Store the training-free forecaster definition."""
    p = {"task": "2.2", "method": "median_last", "n_windows": N_LAST, "horizons_s": list(HORIZONS),
         "target_windows_s": TARGET_WINDOWS, "visible_interval_s": [0, 20], "window_s": 2, "overlap": 0,
         "welch": "Hann, nperseg=250, fs=125", "index": "sum_ch beta[13,30] / (sum_ch alpha[8,13) + 1e-8), power = PSD sum x 0.5",
         "normalisation": "clip((I-L)/max(H-L,1e-8),0,1)", "L": lo, "H": hi, "scale_json": "scale.json",
         "training": "none (comparison ridge fitted on train people only)", "seed": SEED}
    write_json(params_path(out), p)
    return p


def validate(module_dir: Path, out: Path) -> dict:
    """Compare forecasters by person and store parameters and figures."""
    md = ModuleData(module_dir)
    vdir = out / "validation" / "m22"
    vdir.mkdir(parents=True, exist_ok=True)
    lo, hi = scale_bounds(md)
    Ttr, Tva = queries(md, "train"), queries(md, "validation")
    Vtr, Vva = visible(md, Ttr, lo, hi), visible(md, Tva, lo, hi)
    res = evaluate_methods(Vtr, Ttr, Vva, Tva)
    curve_tr = window_count_curve(Vtr, Ttr)
    figs = _plots(vdir, Vva, Tva, res, curve_tr)
    params = save_params(md, out, lo, hi)
    write_json(vdir / "metrics.json", {"methods": res, "median_window_count_curve_train": curve_tr,
                                       "n_train_people": len(Ttr), "n_validation_people": len(Tva),
                                       "params": params, "figures": figs,
                                       "visible_indices_validation": {k: v.round(4).tolist() for k, v in Vva.items()}})
    m = res["median_last5_main"]
    return {"loso_mae": m["loso_train_people"]["mae"], "loso_rmse": m["loso_train_people"]["rmse"],
            "validation_mae": m["validation_people"]["mae"], "validation_rmse": m["validation_people"]["rmse"],
            "persistence_loso_mae": res["persistence"]["loso_train_people"]["mae"],
            "ridge_loso_mae": res["ridge"]["loso_train_people"]["mae"], "metrics": str(vdir / "metrics.json")}


def final(module_dir: Path, out: Path) -> dict:
    """Single guarded forecast of the seven test queries."""
    md = ModuleData(module_dir)
    target = out / "submission" / "forecast.csv"
    with FinalRun(out, "m22", [md], [target], seed=SEED):
        lo, hi = scale_bounds(md)
        save_params(md, out, lo, hi)
        with open(md.root / "templates" / "forecast.csv", encoding="utf-8-sig") as f:
            tmpl = [(r["query_id"], int(r["horizon_s"])) for r in csv.DictReader(f)]
        test = queries(md, "test")
        if {q for q, _ in tmpl} != set(test) or len(tmpl) != len(set(tmpl)) or len(tmpl) != 2 * len(test):
            raise ValueError("template keys differ from test queries")
        V = visible(md, test, lo, hi)
        pred = {k: predict_simple("median_last", v) for k, v in V.items()}
        with open(target, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["query_id", "horizon_s", "predicted_index"])
            for q, h in tmpl:
                val = float(pred[q][HORIZONS.index(h)])
                if not (np.isfinite(val) and 0 <= val <= 1):
                    raise ValueError(f"{q} {h}: {val}")
                w.writerow([q, h, repr(val)])
    return {"rows": len(tmpl), "queries": len(test), "file": str(target)}
