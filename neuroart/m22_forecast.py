"""Task 2.2: forecast of the normalised beta/alpha index 5 and 10 s ahead from 20 s of EEG.

The index is computed per README on ten non-overlapping 2 s windows of the
visible interval [0, 20) s with the organizer scale.json bounds. The main
forecaster needs no training: the median of the last five window indices is
used for both horizons. Persistence (last window) and a ridge regression on
summary statistics, fitted on train people only, are reported for comparison.
Only the first 2500 samples of each record are ever used.

Post-final research methods are selectable through :class:`Forecaster` and the
``method`` argument of :func:`validate`; ``median`` stays the default and the
only method of :func:`final`, so the submitted answers remain reproducible.
``median_huber`` keeps the median at +5 s and replaces the +10 s forecast by
StandardScaler + HuberRegressor(alpha=10, max_iter=500) on seven statistics of
the ten visible values. :func:`research` compares all methods by leaving one
train person out and on validation people, runs a leakage test and writes the
results and the stand export.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import SEED
from .data import FS, ModuleData
from .features import index_windows
from .guard import FinalRun, code_version, environment, now_msk, write_json
from .numerics import assert_finite, call_checked, fit_checked

TABLE = "history"
HORIZONS = (5, 10)
TARGET_WINDOWS = {5: (23, 25), 10: (28, 30)}
N_LAST = 5
RIDGE_ALPHA = 3.0

VISIBLE_SAMPLES = 2500
N_WINDOWS = 10
WINDOW_CENTRES_S = tuple(2 * i + 1 for i in range(N_WINDOWS))
DEFAULT_METHOD = "median"
HUBER_ALPHA = 10.0
HUBER_MAX_ITER = 500
BLEND_WEIGHT = 0.5
STATS = ("mean", "median", "std", "mean_last3", "last", "median_last5", "slope")
PARTS = {"median": ("median5", "median5"), "median_huber": ("median5", "huber"), "last": ("last", "last"),
         "ridge": ("ridge", "ridge"), "huber_raw": ("huber_raw", "huber_raw"), "blend": ("median5", "blend")}
METHODS = tuple(PARTS)
MODEL_KIND = {"huber": "huber", "blend": "huber", "huber_raw": "huber_raw", "ridge": "ridge"}
METHOD_NAMES = {"median": "Медиана последних 5 (конкурсная)", "median_huber": "Медиана +5 с, Huber +10 с",
                "last": "Последнее значение", "ridge": "Ridge по сводным признакам",
                "huber_raw": "Huber без стандартизации", "blend": "Медиана +5 с, смесь 50% на +10 с"}
CANDIDATE = "median_huber"
CRITERION = {
    "primary_evaluation": "leave-one-person-out over the train people (one query per person), both horizons pooled",
    "candidate": CANDIDATE, "reference": DEFAULT_METHOD,
    "accept_if_all": {
        "loso_mae_lower": "LOSO MAE of the candidate < LOSO MAE of the reference",
        "loso_rmse_lower": "LOSO RMSE of the candidate < LOSO RMSE of the reference",
        "loso_mae_h10_lower": "LOSO MAE at +10 s of the candidate < reference (+5 s is identical by construction)",
        "people_improved_majority": "per-person MAE strictly lower than the reference for more than half of train people",
        "validation_not_worse": "validation MAE and RMSE of the candidate not higher than the reference (check only)"},
    "fixed_in_advance": "alpha=10, max_iter=500, seven statistics, median of last 5, blend weight 0.5, ridge alpha 3.0",
    "comparison_only": [m for m in METHODS if m not in (DEFAULT_METHOD, CANDIDATE)],
    "default": "median stays the default of validate() and the only method of final() whatever the outcome",
    "leak_test_pass": "every prediction of every method unchanged (max change 0.0) when samples after 20 s are appended or changed"}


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


def series(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Ten window indices from the first 2500 samples of one signal; later samples are never read."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] < VISIBLE_SAMPLES:
        raise ValueError(f"expected channels x at least {VISIBLE_SAMPLES} samples, got {x.shape}")
    return index_windows(x[:, :VISIBLE_SAMPLES], lo, hi)


def visible(md: ModuleData, keys, lo: float, hi: float) -> dict:
    """Ten window indices per query from the first 2500 samples."""
    out = {}
    for k in keys:
        x = md.load(TABLE, k)
        if x.shape[1] < VISIBLE_SAMPLES:
            raise ValueError(f"{k}: fewer than 2500 samples")
        out[k] = series(x, lo, hi)
    return out


def summary(v: np.ndarray) -> np.ndarray:
    """Last value, median of last 3 and 5, median, mean, trend slope and IQR of the visible indices."""
    t = np.arange(len(v))
    return np.array([v[-1], np.median(v[-3:]), np.median(v[-N_LAST:]), np.median(v), v.mean(),
                     np.polyfit(t, v, 1)[0], np.subtract(*np.percentile(v, [75, 25]))])


def stats(V) -> np.ndarray:
    """Seven statistics per series (rows): mean, median, std, mean of last 3, last, median of last 5, slope."""
    V = _as_series(V)
    c = np.arange(V.shape[1]) - (V.shape[1] - 1) / 2
    return np.column_stack([V.mean(1), np.median(V, 1), V.std(1), V[:, -3:].mean(1), V[:, -1],
                            np.median(V[:, -N_LAST:], axis=1), (V @ c) / (c @ c)])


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


def _as_series(V) -> np.ndarray:
    """Two-dimensional float array of window-index series (one series per row)."""
    V = np.atleast_2d(np.asarray(V, dtype=np.float64))
    if V.ndim != 2 or V.shape[1] < N_LAST:
        raise ValueError(f"expected series of at least {N_LAST} values per row, got {V.shape}")
    assert_finite(V, name="series")
    return V


def _features(kind: str, V: np.ndarray) -> np.ndarray:
    """Regression inputs: module summary() for ridge, the seven statistics for Huber."""
    return np.array([summary(v) for v in V]) if kind == "ridge" else stats(V)


def fit_linear(kind: str, V, y) -> dict:
    """Fit one regression part on the given rows only and return its linear parameters.

    ``ridge`` is StandardScaler + Ridge(alpha=3) on summary(), ``huber`` is
    StandardScaler + HuberRegressor(alpha=10, max_iter=500) on the seven
    statistics and ``huber_raw`` is the same Huber without standardisation.
    """
    V = _as_series(V)
    X = _features(kind, V)
    if kind == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    elif kind == "huber":
        model = make_pipeline(StandardScaler(), HuberRegressor(alpha=HUBER_ALPHA, max_iter=HUBER_MAX_ITER))
    elif kind == "huber_raw":
        model = HuberRegressor(alpha=HUBER_ALPHA, max_iter=HUBER_MAX_ITER)
    else:
        raise ValueError(kind)
    fit_checked(model, X, np.asarray(y, dtype=np.float64))
    steps = [s for _, s in getattr(model, "steps", [("model", model)])]
    scaler = steps[0] if len(steps) == 2 else None
    est = steps[-1]
    return {"kind": kind, "features": "summary" if kind == "ridge" else list(STATS),
            "mean": None if scaler is None else scaler.mean_.tolist(),
            "scale": None if scaler is None else scaler.scale_.tolist(),
            "coef": np.asarray(est.coef_, dtype=np.float64).tolist(), "intercept": float(est.intercept_),
            "n_train": int(len(V))}


def predict_linear(m: dict, V) -> np.ndarray:
    """Unclipped output of stored linear parameters: ((X - mean) / scale) @ coef + intercept."""
    X = _features(m["kind"], _as_series(V))
    if m["mean"] is not None:
        X = (X - np.asarray(m["mean"])) / np.asarray(m["scale"])
    coef, b = np.asarray(m["coef"]), float(m["intercept"])
    return np.asarray(call_checked(lambda Z: Z @ coef + b, X))


class Forecaster:
    """Forecaster of the normalised index at +5 s and +10 s for one selectable method.

    Methods (see PARTS): ``median`` (submitted, median of the last five values
    for both horizons), ``median_huber`` (median at +5 s, scaled Huber at
    +10 s), ``last``, ``ridge``, ``huber_raw`` and ``blend`` (median at +5 s,
    half median and half scaled Huber at +10 s). Regression parts are fitted
    in :meth:`fit` on the rows passed there only, so the caller chooses the
    training people of each fold. Every prediction is clipped to [0, 1].
    """

    def __init__(self, method: str = DEFAULT_METHOD):
        """Select a method from METHODS."""
        if method not in PARTS:
            raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")
        self.method = method
        self.models: dict[int, dict] = {}

    def _needs(self) -> dict:
        """Horizon to regression kind for the parts that must be fitted."""
        return {h: MODEL_KIND[p] for h, p in zip(HORIZONS, PARTS[self.method]) if p in MODEL_KIND}

    @property
    def trainable(self) -> bool:
        """True when at least one horizon uses a fitted regression."""
        return bool(self._needs())

    def fit(self, V, T) -> "Forecaster":
        """Fit the regression parts on series V (n x 10) and targets T (n x 2 for horizons 5 and 10 s)."""
        V = _as_series(V)
        T = np.asarray(T, dtype=np.float64).reshape(len(V), len(HORIZONS))
        assert_finite(T, name="targets")
        self.models = {h: fit_linear(kind, V, T[:, HORIZONS.index(h)]) for h, kind in self._needs().items()}
        return self

    def predict(self, V) -> np.ndarray:
        """Forecasts (n x 2) for horizons 5 and 10 s, clipped to [0, 1]."""
        V = _as_series(V)
        if set(self.models) != set(self._needs()):
            raise RuntimeError(f"{self.method}: fit() must be called before predict()")
        med = np.median(V[:, -N_LAST:], axis=1)
        cols = []
        for h, part in zip(HORIZONS, PARTS[self.method]):
            if part == "median5":
                cols.append(med)
            elif part == "last":
                cols.append(V[:, -1])
            elif part == "blend":
                cols.append(med * (1 - BLEND_WEIGHT) + np.clip(predict_linear(self.models[h], V), 0, 1) * BLEND_WEIGHT)
            else:
                cols.append(predict_linear(self.models[h], V))
        return np.clip(np.column_stack(cols), 0, 1)

    def to_dict(self) -> dict:
        """JSON-ready definition and fitted parameters."""
        return {"task": "2.2", "method": self.method, "parts": dict(zip(map(str, HORIZONS), PARTS[self.method])),
                "n_last": N_LAST, "huber_alpha": HUBER_ALPHA, "huber_max_iter": HUBER_MAX_ITER,
                "ridge_alpha": RIDGE_ALPHA, "blend_weight": BLEND_WEIGHT, "clip": [0, 1],
                "models": {str(h): m for h, m in self.models.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "Forecaster":
        """Rebuild a forecaster stored by :meth:`to_dict`."""
        f = cls(d["method"])
        f.models = {int(h): m for h, m in d.get("models", {}).items()}
        if set(f.models) != set(f._needs()):
            raise ValueError(f"{f.method}: stored models {sorted(f.models)} do not match the method")
        return f


def save_forecaster(path: Path, f: Forecaster) -> None:
    """Store a forecaster as JSON."""
    write_json(Path(path), f.to_dict())


def load_forecaster(path: Path) -> Forecaster:
    """Load a forecaster stored by :func:`save_forecaster`."""
    return Forecaster.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def loso_predict(method: str, V, T, groups) -> np.ndarray:
    """Forecasts where each person's rows come from a forecaster fitted on all other people."""
    V = _as_series(V)
    T = np.asarray(T, dtype=np.float64)
    groups = np.asarray(groups)
    f = Forecaster(method)
    if not f.trainable:
        return f.predict(V)
    P = np.zeros((len(V), len(HORIZONS)))
    for g in dict.fromkeys(groups.tolist()):
        out = groups == g
        P[out] = Forecaster(method).fit(V[~out], T[~out]).predict(V[out])
    return P


def holdout_predict(method: str, Vtr, Ttr, Vte) -> np.ndarray:
    """Fit on the training rows only and forecast the evaluation rows."""
    return Forecaster(method).fit(Vtr, Ttr).predict(Vte)


def scores(P, T, groups) -> dict:
    """MAE and RMSE over all pairs and per horizon, plus per-person errors."""
    E = np.asarray(P, dtype=np.float64) - np.asarray(T, dtype=np.float64)
    groups = np.asarray(groups)
    out = {"mae": float(np.abs(E).mean()), "rmse": float(np.sqrt((E ** 2).mean()))}
    for i, h in enumerate(HORIZONS):
        out[f"mae_h{h}"] = float(np.abs(E[:, i]).mean())
        out[f"rmse_h{h}"] = float(np.sqrt((E[:, i] ** 2).mean()))
    out["pairs"] = int(E.size)
    out["n_people"] = len(set(groups.tolist()))
    out["per_person"] = [{"subject": str(g), "mae": float(np.abs(E[groups == g]).mean()),
                          "rmse": float(np.sqrt((E[groups == g] ** 2).mean())), "n": int(E[groups == g].size)}
                         for g in dict.fromkeys(groups.tolist())]
    return out


def compare_methods(Vtr, Ttr, ids_tr, Vva, Tva, ids_va, methods=METHODS) -> dict:
    """LOSO on train people and train -> validation forecasts and errors for every method.

    One query is one person in history.csv, so the query id is the group.
    Per-person improvement counts are relative to the default method.
    """
    res = {"loso": {}, "validation": {}}
    for m in methods:
        res["loso"][m] = {"pred": loso_predict(m, Vtr, Ttr, ids_tr)}
        res["validation"][m] = {"pred": holdout_predict(m, Vtr, Ttr, Vva)}
    for split, T, ids in (("loso", Ttr, ids_tr), ("validation", Tva, ids_va)):
        for m in methods:
            res[split][m]["scores"] = scores(res[split][m]["pred"], T, ids)
        if DEFAULT_METHOD in res[split]:
            ref = {p["subject"]: p["mae"] for p in res[split][DEFAULT_METHOD]["scores"]["per_person"]}
            for m in methods:
                s = res[split][m]["scores"]
                s["improved_vs_default"] = sum(p["mae"] < ref[p["subject"]] for p in s["per_person"])
    return res


def decide(cmp: dict, candidate: str = CANDIDATE, reference: str = DEFAULT_METHOD) -> dict:
    """Apply the pre-registered acceptance criterion to the comparison."""
    L, V = cmp["loso"], cmp["validation"]
    lc, lr = L[candidate]["scores"], L[reference]["scores"]
    vc, vr = V[candidate]["scores"], V[reference]["scores"]
    checks = {"loso_mae_lower": lc["mae"] < lr["mae"], "loso_rmse_lower": lc["rmse"] < lr["rmse"],
              "loso_mae_h10_lower": lc["mae_h10"] < lr["mae_h10"],
              "people_improved_majority": lc["improved_vs_default"] > lc["n_people"] / 2,
              "validation_not_worse": vc["mae"] <= vr["mae"] and vc["rmse"] <= vr["rmse"]}
    return {"candidate": candidate, "reference": reference, "checks": checks, "accepted": all(checks.values()),
            "people_improved": f"{lc['improved_vs_default']}/{lc['n_people']}",
            "validation_people_improved": f"{vc['improved_vs_default']}/{vc['n_people']}",
            "default_unchanged": DEFAULT_METHOD}


def leak_test(signals_tr: dict, Ttr, signals_va: dict, lo: float, hi: float, methods=METHODS,
              seed: int = SEED) -> dict:
    """Append and alter samples after 20 s; every LOSO and validation forecast must stay identical.

    The reference uses the signals as given. Variants keep the first 2500
    samples and add 10 s of Gaussian noise, replace those 10 s by a +-150 uV
    square wave, add the noise inverted and scaled by 5, or add 20 s of noise.
    Training targets are unchanged, so any difference would come from samples
    after 20 s.
    """
    rng = np.random.default_rng(seed)
    ktr, kva = list(signals_tr), list(signals_va)
    signals = {**signals_tr, **signals_va}
    head = {k: np.asarray(x)[:, :VISIBLE_SAMPLES] for k, x in signals.items()}
    noise = {k: rng.normal(0, 30, (x.shape[0], 1250)).astype(np.float32) for k, x in head.items()}
    square = np.where(np.arange(1250) % 25 < 12, 150.0, -150.0).astype(np.float32)
    long_noise = {k: rng.normal(0, 30, (x.shape[0], 2500)).astype(np.float32) for k, x in head.items()}
    variants = {
        "append_10s_noise": lambda k: np.concatenate([head[k], noise[k]], axis=1),
        "change_tail_to_square_wave": lambda k: np.concatenate([head[k], np.tile(square, (head[k].shape[0], 1))], axis=1),
        "change_tail_inverted_x5": lambda k: np.concatenate([head[k], -5 * noise[k]], axis=1),
        "append_20s_noise": lambda k: np.concatenate([head[k], long_noise[k]], axis=1)}

    def run(make) -> dict:
        """Forecasts of all methods for signals produced by ``make(key)``."""
        Vtr = np.array([series(make(k), lo, hi) for k in ktr])
        Vva = np.array([series(make(k), lo, hi) for k in kva])
        return {m: np.vstack([loso_predict(m, Vtr, Ttr, ktr), holdout_predict(m, Vtr, Ttr, Vva)]) for m in methods}

    ref = run(lambda k: signals[k])
    out = {"variants": list(variants), "methods": list(methods), "per_variant": {}}
    for name, make in variants.items():
        got = run(make)
        out["per_variant"][name] = max(float(np.max(np.abs(got[m] - ref[m]))) for m in methods)
    out["max_change"] = max(out["per_variant"].values())
    out["passed"] = out["max_change"] == 0.0
    out["seed"] = seed
    out["n_signals"] = len(signals)
    return out


def _round(x, n: int = 6):
    """Rounded float for the stand export."""
    return round(float(x), n)


def _largest_errors(cmp: dict, ids: dict, T: dict, methods, per_split: dict) -> list[dict]:
    """Largest absolute errors per split for the given methods, largest first."""
    rows = []
    for split, n in per_split.items():
        for m in methods:
            P = cmp[split][m]["pred"]
            E = np.abs(P - T[split])
            flat = [(E[i, j], i, j) for i in range(E.shape[0]) for j in range(E.shape[1])]
            for e, i, j in sorted(flat, key=lambda r: -r[0])[:n]:
                rows.append({"id": ids[split][i], "split": split, "method": m, "horizon": HORIZONS[j],
                             "truth": float(T[split][i, j]), "pred": float(P[i, j]), "abs_err": float(e)})
    return sorted(rows, key=lambda r: -r["abs_err"])


def jump_analysis(V, T, P, ids, Ttr, Vtr, qid: str | None = None) -> dict:
    """Share of the +5 s absolute error sum caused by one query (default: the largest +5 s error).

    Also reports the +5 s MAE without that query (sensitivity only; the main
    results keep every query) and how often train people show a +5 s target
    above all ten visible values.
    """
    V, T, P = np.asarray(V), np.asarray(T), np.asarray(P)
    ids = list(ids)
    e5 = np.abs(P[:, 0] - T[:, 0])
    i = int(np.argmax(e5)) if qid is None else ids.index(qid)
    rest = np.delete(e5, i)
    above_tr = int(np.sum(np.asarray(Ttr)[:, 0] > np.asarray(Vtr).max(axis=1)))
    v = V[i]
    out = {"id": ids[i], "share_of_abs_error_h5": float(e5[i] / e5.sum()), "abs_err_h5": float(e5[i]),
           "truth_h5": float(T[i, 0]), "truth_h10": float(T[i, 1]), "pred_h5": float(P[i, 0]),
           "visible_max": float(v.max()), "visible_median_last5": float(np.median(v[-N_LAST:])),
           "mae_h5_all": float(e5.mean()), "mae_h5_without": float(rest.mean()) if rest.size else None,
           "train_people_h5_above_visible_max": f"{above_tr}/{len(Vtr)}", "is_largest_h5_error": bool(i == int(np.argmax(e5)))}
    if T[i, 0] > v.max():
        cause_en = (f"the +5 s target ({T[i, 0]:.3f}) is above all ten visible values (max {v.max():.3f}, "
                    f"median of the last five {np.median(v[-N_LAST:]):.3f}) and the +10 s target is back at {T[i, 1]:.3f}. "
                    "Probably a short burst of beta activity or an artefact in the [23, 25) s window that is absent "
                    "from the first 20 s; the signal after 20 s is not provided, so the cause cannot be checked")
        cause = (f"цель на +5 с ({_ru(T[i, 0])}) выше всех десяти видимых значений (максимум {_ru(v.max())}, "
                 f"медиана последних пяти {_ru(np.median(v[-N_LAST:]))}), а на +10 с снова {_ru(T[i, 1])}. "
                 "Вероятно, это кратковременный всплеск бета-активности или артефакт в окне [23, 25) с, "
                 "которого нет в первых 20 с; сигнал после 20 с не выдан, поэтому причину проверить нельзя")
    else:
        cause_en = (f"the +5 s target ({T[i, 0]:.3f}) lies within the visible values (max {v.max():.3f}); "
                    "the error probably comes from the choice of statistic rather than a jump after 20 s")
        cause = (f"цель на +5 с ({_ru(T[i, 0])}) лежит в пределах видимых значений (максимум {_ru(v.max())}); "
                 "вероятно, ошибка связана с выбором статистики, а не со скачком после 20 с")
    out["note"] = (f"гипотеза: у {ids[i]} {cause}. Факт: эта одна ошибка даёт "
                   f"{100 * out['share_of_abs_error_h5']:.0f}% суммы абсолютных ошибок на +5 с на validation; "
                   f"в train цель на +5 с превышала максимум видимых значений у {above_tr} из {len(Vtr)} человек.")
    out["note_en"] = (f"hypothesis: for {ids[i]} {cause_en}. Fact: this single error is "
                      f"{100 * out['share_of_abs_error_h5']:.0f}% of the sum of absolute +5 s errors on validation; "
                      f"in train the +5 s target exceeded the visible maximum for {above_tr} of {len(Vtr)} people.")
    return out


def _seconds(x: float):
    """Seconds as int when whole, otherwise float."""
    return int(x) if float(x).is_integer() else float(x)


def _ru(x: float, nd: int = 3) -> str:
    """Number with a decimal comma for Russian notes."""
    return f"{float(x):.{nd}f}".replace(".", ",")


def research(module_dir: Path, out_dir: Path, stand_path: Path | None = None, methods=METHODS,
             registered: dict | None = None) -> dict:
    """Compare all methods on train (LOSO by person) and validation, run the leakage test and write outputs.

    Reads only train and validation rows. Writes ``results.json`` into
    ``out_dir`` and, when ``stand_path`` is given, the stand export built by
    :func:`stand_payload`. ``registered`` is the criterion file written before
    the run and is stored verbatim.
    """
    md = ModuleData(module_dir)
    lo, hi = scale_bounds(md)
    Q = {"train": queries(md, "train"), "validation": queries(md, "validation")}
    ids = {s: sorted(Q[s]) for s in Q}
    sig = {s: {k: md.load(TABLE, k) for k in ids[s]} for s in Q}
    V = {s: np.array([series(sig[s][k], lo, hi) for k in ids[s]]) for s in Q}
    T = {s: np.array([[Q[s][k][h] for h in HORIZONS] for k in ids[s]]) for s in Q}
    cmp = compare_methods(V["train"], T["train"], ids["train"], V["validation"], T["validation"], ids["validation"], methods)
    leak = leak_test(sig["train"], T["train"], sig["validation"], lo, hi, methods)
    split_t = {"loso": T["train"], "validation": T["validation"]}
    split_ids = {"loso": ids["train"], "validation": ids["validation"]}
    split_v = {"loso": V["train"], "validation": V["validation"]}
    main_methods = [m for m in (DEFAULT_METHOD, CANDIDATE) if m in methods]
    largest = _largest_errors(cmp, split_ids, split_t, main_methods, {"loso": 5, "validation": 3})
    jump = jump_analysis(V["validation"], T["validation"], cmp["validation"][DEFAULT_METHOD]["pred"],
                         ids["validation"], T["train"], V["train"])
    keep = np.array([k != jump["id"] for k in ids["validation"]])
    without = {m: {key: val for key, val in scores(cmp["validation"][m]["pred"][keep], T["validation"][keep],
                                                   np.array(ids["validation"])[keep]).items() if key != "per_person"}
               for m in methods} if keep.any() else {}
    jump["validation_without_query"] = without
    full = {m: Forecaster(m).fit(V["train"], T["train"]) for m in methods}
    curve = window_count_curve(dict(zip(ids["train"], V["train"])), {k: Q["train"][k] for k in ids["train"]})
    per_query = {split: [{"id": k, "subject": k, "series": split_v[split][i].tolist(),
                          "truth": {f"h{h}": float(split_t[split][i, j]) for j, h in enumerate(HORIZONS)},
                          "pred": {m: {f"h{h}": float(cmp[split][m]["pred"][i, j]) for j, h in enumerate(HORIZONS)}
                                   for m in methods}}
                         for i, k in enumerate(split_ids[split])] for split in ("loso", "validation")}
    res = {"task": "2.2", "generated": now_msk(), "code": code_version(), "environment": environment(), "seed": SEED,
           "params": {"methods": {m: dict(zip(map(str, HORIZONS), PARTS[m])) for m in methods},
                      "default": DEFAULT_METHOD, "candidate": CANDIDATE, "stats": list(STATS), "n_last": N_LAST,
                      "huber_alpha": HUBER_ALPHA, "huber_max_iter": HUBER_MAX_ITER, "ridge_alpha": RIDGE_ALPHA,
                      "ridge_features": "summary(): last, median last 3, median last 5, median, mean, slope, IQR",
                      "blend_weight": BLEND_WEIGHT, "visible_samples": VISIBLE_SAMPLES, "windows": N_WINDOWS,
                      "window_centres_s": list(WINDOW_CENTRES_S), "target_windows_s": TARGET_WINDOWS,
                      "boundary_s": _seconds(VISIBLE_SAMPLES / FS), "window_s": _seconds(VISIBLE_SAMPLES / FS / N_WINDOWS),
                      "scale": {"lo": lo, "hi": hi}, "clip": [0, 1],
                      "grouping": "history.csv has one query per person (module README), so subject = query_id"},
           "criterion": CRITERION, "criterion_registered": registered, "decision": decide(cmp) if CANDIDATE in methods else None,
           "n": {"train_people": len(ids["train"]), "validation_people": len(ids["validation"]),
                 "train_queries": len(ids["train"]), "validation_queries": len(ids["validation"]),
                 "loso_pairs": int(T["train"].size), "validation_pairs": int(T["validation"].size)},
           "aggregates": {split: {m: cmp[split][m]["scores"] for m in methods} for split in ("loso", "validation")},
           "predictions": per_query, "largest_errors": largest, "jump": jump, "leak_test": leak,
           "window_curve_train": curve, "fitted_on_all_train": {m: full[m].to_dict() for m in methods}}
    write_json(Path(out_dir) / "results.json", res)
    if stand_path is not None:
        write_json(Path(stand_path), stand_payload(res))
    return {"results": str(Path(out_dir) / "results.json"), "stand": None if stand_path is None else str(stand_path),
            "decision": res["decision"], "leak_test_passed": leak["passed"]}


def stand_payload(res: dict) -> dict:
    """Stand export (R/stand/forecast.json) built from research() results."""
    methods = list(res["params"]["methods"])

    def agg(s: dict) -> dict:
        """Aggregates with per-person rows rounded for display."""
        return {"mae": _round(s["mae"]), "rmse": _round(s["rmse"]), "mae_h5": _round(s["mae_h5"]),
                "mae_h10": _round(s["mae_h10"]), "rmse_h5": _round(s["rmse_h5"]), "rmse_h10": _round(s["rmse_h10"]),
                "improved_vs_default": s.get("improved_vs_default"), "pairs": s["pairs"],
                "per_person": [{"subject": p["subject"], "mae": _round(p["mae"]), "rmse": _round(p["rmse"]), "n": p["n"]}
                               for p in s["per_person"]]}

    def q(rows: list[dict]) -> list[dict]:
        """Per-query rows with window times, series, truth and predictions."""
        return [{"id": r["id"], "subject": r["subject"], "t": list(WINDOW_CENTRES_S),
                 "series": [_round(x) for x in r["series"]],
                 "truth": {k: _round(v) for k, v in r["truth"].items()},
                 "pred": {m: {k: _round(v) for k, v in p.items()} for m, p in r["pred"].items()}} for r in rows]

    j = res["jump"]
    hm = res["fitted_on_all_train"].get(CANDIDATE, {}).get("models", {}).get("10")
    return {"generated": res["generated"], "code": res["code"],
            "scale": {"lo": res["params"]["scale"]["lo"], "hi": res["params"]["scale"]["hi"]},
            "boundary_s": res["params"]["boundary_s"], "window_s": res["params"]["window_s"],
            "target_windows_s": {str(h): list(w) for h, w in res["params"]["target_windows_s"].items()},
            "target_windows_interval": "[start, end)",
            "methods": [{"id": m, "name": METHOD_NAMES[m], "selected": m == DEFAULT_METHOD,
                         "experimental": m != DEFAULT_METHOD, "parts": res["params"]["methods"][m]} for m in methods],
            "loso": {"people": res["n"]["train_people"],
                     "by_method": {m: agg(res["aggregates"]["loso"][m]) for m in methods},
                     "queries": q(res["predictions"]["loso"])},
            "validation": {"people": res["n"]["validation_people"],
                           "by_method": {m: agg(res["aggregates"]["validation"][m]) for m in methods},
                           "queries": q(res["predictions"]["validation"])},
            "largest_errors": [{"id": r["id"], "split": r["split"], "method": r["method"], "horizon": r["horizon"],
                                "truth": _round(r["truth"]), "pred": _round(r["pred"]), "abs_err": _round(r["abs_err"])}
                               for r in res["largest_errors"]],
            "jump": {"id": j["id"], "share_of_abs_error_h5": _round(j["share_of_abs_error_h5"], 4), "note": j["note"],
                     "note_en": j["note_en"], "truth_h10": _round(j["truth_h10"]), "abs_err_h5": _round(j["abs_err_h5"]),
                     "truth_h5": _round(j["truth_h5"]), "pred_h5": _round(j["pred_h5"]), "visible_max": _round(j["visible_max"]),
                     "mae_h5_all": _round(j["mae_h5_all"]), "mae_h5_without": None if j["mae_h5_without"] is None else _round(j["mae_h5_without"]),
                     "train_people_h5_above_visible_max": j["train_people_h5_above_visible_max"],
                     "validation_without_query": {m: {k: _round(v) if isinstance(v, float) else v for k, v in s.items()}
                                                  for m, s in j.get("validation_without_query", {}).items()},
                     "note_kind": "sensitivity only; all other aggregates keep every query"},
            "leak_test": {"passed": res["leak_test"]["passed"], "max_change": res["leak_test"]["max_change"],
                          "variants": res["leak_test"]["variants"]},
            "decision": res["decision"],
            "window_curve_train": {str(k): v for k, v in res["window_curve_train"].items()},
            "huber_h10": None if hm is None else {"stats": list(STATS), "coef_standardised": [_round(c) for c in hm["coef"]],
                                                  "intercept": _round(hm["intercept"]), "n_train": hm["n_train"]}}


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


def evaluate_method(method: str, Vtr: dict, Ttr: dict, Vva: dict, Tva: dict) -> dict:
    """One selectable method in the format of evaluate_methods (rows sorted by query id for fitting)."""
    ktr, kva = sorted(Vtr), sorted(Vva)
    Xtr = np.array([Vtr[k] for k in ktr])
    Ytr = np.array([[Ttr[k][h] for h in HORIZONS] for k in ktr])
    lo = dict(zip(ktr, loso_predict(method, Xtr, Ytr, ktr)))
    va = dict(zip(kva, holdout_predict(method, Xtr, Ytr, np.array([Vva[k] for k in kva]))))
    return {"loso_train_people": errors(lo, Ttr), "validation_people": errors(va, Tva),
            "validation_predictions": {k: [round(float(x), 5) for x in va[k]] for k in va}}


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


def validate(module_dir: Path, out: Path, method: str = DEFAULT_METHOD) -> dict:
    """Compare forecasters by person and store parameters and figures.

    With the default method the outputs are those of the submitted version.
    Another method from METHODS is evaluated in addition (LOSO on train people
    and train -> validation), added to metrics.json under its id, and its
    parameters fitted on all train people are stored next to the metrics.
    """
    if method not in PARTS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")
    md = ModuleData(module_dir)
    vdir = out / "validation" / "m22"
    vdir.mkdir(parents=True, exist_ok=True)
    lo, hi = scale_bounds(md)
    Ttr, Tva = queries(md, "train"), queries(md, "validation")
    Vtr, Vva = visible(md, Ttr, lo, hi), visible(md, Tva, lo, hi)
    res = evaluate_methods(Vtr, Ttr, Vva, Tva)
    if method != DEFAULT_METHOD:
        res[method] = evaluate_method(method, Vtr, Ttr, Vva, Tva)
    curve_tr = window_count_curve(Vtr, Ttr)
    figs = _plots(vdir, Vva, Tva, res, curve_tr)
    params = save_params(md, out, lo, hi)
    write_json(vdir / "metrics.json", {"methods": res, "median_window_count_curve_train": curve_tr,
                                       "n_train_people": len(Ttr), "n_validation_people": len(Tva),
                                       "params": params, "figures": figs,
                                       "visible_indices_validation": {k: v.round(4).tolist() for k, v in Vva.items()}})
    m = res["median_last5_main"]
    out_summary = {"loso_mae": m["loso_train_people"]["mae"], "loso_rmse": m["loso_train_people"]["rmse"],
                   "validation_mae": m["validation_people"]["mae"], "validation_rmse": m["validation_people"]["rmse"],
                   "persistence_loso_mae": res["persistence"]["loso_train_people"]["mae"],
                   "ridge_loso_mae": res["ridge"]["loso_train_people"]["mae"], "metrics": str(vdir / "metrics.json")}
    if method != DEFAULT_METHOD:
        ktr = sorted(Vtr)
        f = Forecaster(method).fit(np.array([Vtr[k] for k in ktr]), np.array([[Ttr[k][h] for h in HORIZONS] for k in ktr]))
        save_forecaster(vdir / f"params_{method}.json", f)
        e = res[method]
        out_summary.update({"method": method, f"{method}_loso_mae": e["loso_train_people"]["mae"],
                            f"{method}_loso_rmse": e["loso_train_people"]["rmse"],
                            f"{method}_validation_mae": e["validation_people"]["mae"],
                            f"{method}_validation_rmse": e["validation_people"]["rmse"],
                            f"{method}_params": str(vdir / f"params_{method}.json")})
    return out_summary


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
