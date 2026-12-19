"""Task 2.1: rest / focus / movie classification of 2 s windows across people.

Main model: relative band powers plus filter-bank (theta, alpha, beta)
tangent-space vectors of shrunk channel covariances, standardisation and
multinomial logistic regression with C = 0.1. Every trainable step sits in one
pipeline, so leave-one-person-out folds refit references, scaling and weights
on the training people only. The final model is fitted on train only;
validation serves for hyper-parameter checks and evaluation.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import SEED
from .data import ModuleData
from .features import StateFeatures, periodogram
from .guard import FinalRun, sha256, write_json
from .numerics import call_checked, fit_checked
from .organizer import common_digest, load_common

TABLE = "states"
CLASSES = ("rest", "focus", "movie")
CLASS_RU = {"rest": "покой", "focus": "задание", "movie": "фильм"}
MAIN_C = 0.1
C_GRID = (1.0, 0.1, 0.01)
CLIP_UV = 149.5
FLAT_UV = 0.5
OUTLIER_Z = 3.5


def main_pipeline(kind: str = "rel_fbtan", C: float = MAIN_C, drop_channel: int | None = None) -> Pipeline:
    """Feature extraction, standardisation and logistic regression in one estimator."""
    return Pipeline([("features", StateFeatures(kind=kind, drop_channel=drop_channel)),
                     ("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=C, max_iter=5000))])


def common_pipeline(common) -> Pipeline:
    """Organizer baseline: common.features followed by the steps of common.model()."""
    return Pipeline([("features", FunctionTransformer(common.features)), *common.model().steps])


def load_split(md: ModuleData, split: str):
    """Windows, labels, groups and ids of one open split."""
    rs = md.split_rows(TABLE, split)
    ids = [r["window_id"] for r in rs]
    return (md.load_many(TABLE, ids).astype(np.float64), np.array([r["state"] for r in rs]),
            np.array([r["group"] for r in rs]), ids)


def scores(y_true, y_pred) -> dict:
    """F1-macro, accuracy, per-class F1 and confusion matrix in CLASSES order."""
    return {"f1_macro": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro")),
            "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
            "f1_per_class": dict(zip(CLASSES, f1_score(y_true, y_pred, labels=CLASSES, average=None).round(4).tolist())),
            "confusion_rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
            "n": int(len(y_true))}


def _fold(make, X, y, g, person):
    """Fit on all people but one and predict the held-out person."""
    tr = g != person
    m = fit_checked(make(), X[tr], y[tr])
    return person, call_checked(m.predict, X[~tr])


def loso(make, X, y, g, n_jobs: int = 4) -> dict:
    """Leave-one-person-out predictions, pooled scores and per-person spread."""
    pred = np.empty(len(y), dtype=object)
    per = {}
    for person, p in Parallel(n_jobs=n_jobs)(delayed(_fold)(make, X, y, g, q) for q in np.unique(g)):
        pred[g == person] = p
        per[person] = float(f1_score(y[g == person], p, labels=CLASSES, average="macro"))
    v = np.array(list(per.values()))
    return {"pooled": scores(y, pred.astype(str)), "person_f1_mean": float(v.mean()), "person_f1_sd": float(v.std()),
            "person_f1_min": float(v.min()), "person_f1_max": float(v.max()), "pred": pred.astype(str)}


def holdout(make, Xtr, ytr, Xva, yva) -> tuple[dict, np.ndarray, object]:
    """Fit on train, score on validation."""
    m = fit_checked(make(), Xtr, ytr)
    p = call_checked(m.predict, Xva)
    return scores(yva, p), p, m


def artifact_flags(X: np.ndarray, ref_logstd: np.ndarray) -> dict:
    """Per-window artifact indicators: clipping share, flat channels, amplitude outlier vs train."""
    clip = (np.abs(X) >= CLIP_UV).mean((1, 2))
    flat = (X.std(-1) < FLAT_UV).sum(1)
    logstd = np.log(X.std(-1).mean(1))
    med = np.median(ref_logstd)
    mad = np.median(np.abs(ref_logstd - med)) * 1.4826
    z = (logstd - med) / mad
    flagged = (clip > 0) | (flat > 0) | (np.abs(z) > OUTLIER_Z)
    return {"clip_share": clip, "flat_channels": flat, "amp_z": z, "flagged": flagged}


def _flag_summary(flags: dict, y) -> dict:
    """Counts of flagged windows per class."""
    return {"windows_with_clipping": int((flags["clip_share"] > 0).sum()),
            "max_clip_share": float(flags["clip_share"].max()),
            "windows_with_flat_channel": int((flags["flat_channels"] > 0).sum()),
            "amplitude_outliers": int((np.abs(flags["amp_z"]) > OUTLIER_Z).sum()),
            "flagged_total": int(flags["flagged"].sum()),
            "flagged_per_class": {c: int((flags["flagged"] & (y == c)).sum()) for c in CLASSES}}


def feature_influence(model: Pipeline, channels) -> dict:
    """Standardised logistic coefficients aggregated by feature group and the strongest single features per class."""
    names = np.array(model.named_steps["features"].feature_names(channels))
    coef = model.named_steps["clf"].coef_
    cls = list(model.named_steps["clf"].classes_)
    groups = {}
    for i, n in enumerate(names):
        if n.startswith("rel_"):
            key = "rel " + n.split("_")[1]
        elif n.startswith("logtotal"):
            key = "log total power"
        else:
            key = "tangent " + n.split("_")[1]
        groups.setdefault(key, []).append(i)
    by_group = {k: float(np.abs(coef[:, idx]).mean()) for k, idx in groups.items()}
    top = {}
    for k, c in enumerate(cls):
        order = np.argsort(-coef[k])[:8]
        top[c] = [(str(names[i]), round(float(coef[k, i]), 3)) for i in order]
    return {"mean_abs_coef_by_group": dict(sorted(by_group.items(), key=lambda t: -t[1])), "top_positive_per_class": top}


def _plots(out_dir: Path, cm, Xtr, ytr, influence: dict) -> list[str]:
    """Confusion matrix, class-mean spectra and feature-group influence figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    f, p = periodogram(Xtr)
    band = (f >= 1) & (f <= 40)
    for c in CLASSES:
        ax[0].semilogy(f[band], p[ytr == c][..., band].mean((0, 1)), label=f"{c} ({CLASS_RU[c]})")
    ax[0].set_xlabel("Частота, Гц")
    ax[0].set_ylabel("Средняя PSD, мкВ²/Гц (train)")
    ax[0].legend()
    ax[0].set_title("Спектры по классам, train")
    cm = np.asarray(cm)
    ax[1].imshow(cm, cmap="Blues")
    ax[1].set_xticks(range(3), [CLASS_RU[c] for c in CLASSES])
    ax[1].set_yticks(range(3), [CLASS_RU[c] for c in CLASSES])
    ax[1].set_xlabel("Предсказанный класс")
    ax[1].set_ylabel("Истинный класс")
    ax[1].set_title("Матрица ошибок, validation (45 окон)")
    for i in range(3):
        for j in range(3):
            ax[1].text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_spectra_confusion.png", dpi=150)
    plt.close(fig)
    files.append(str(out_dir / "fig_spectra_confusion.png"))
    g = influence["mean_abs_coef_by_group"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(list(g)[::-1], list(g.values())[::-1], color="#3b6ea8")
    ax.set_xlabel("Средний |коэффициент| стандартизованного признака")
    ax.set_title("Влияние групп признаков, итоговая модель (train)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_feature_groups.png", dpi=150)
    plt.close(fig)
    files.append(str(out_dir / "fig_feature_groups.png"))
    return files


def model_paths(out: Path) -> tuple[Path, Path]:
    """Saved model and parameter file locations."""
    d = out / "models" / "m21"
    return d / "model.joblib", d / "params.json"


def fit_and_save(md: ModuleData, out: Path, Xtr, ytr) -> Pipeline:
    """Fit the main pipeline on train only and store it with its parameters."""
    model = fit_checked(main_pipeline(), Xtr, ytr)
    mp, pp = model_paths(out)
    mp.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, mp)
    write_json(pp, {"task": "2.1", "features": "relative band powers (1-4, 4-8, 8-10, 10-13, 13-20, 20-30, 30-40 Hz) "
                    "+ log total power + log-Euclidean tangent vectors of shrunk covariances in theta/alpha/beta",
                    "classifier": "StandardScaler + LogisticRegression(C=0.1, max_iter=5000)", "C": MAIN_C,
                    "covariance_shrink": 0.05, "fit_split": "train", "n_train_windows": int(len(ytr)),
                    "classes": list(model.named_steps["clf"].classes_), "channels": list(md.channels(TABLE)),
                    "seed": SEED, "common_py_sha256": common_digest(md.root), "model_sha256": sha256(mp)})
    return model


def validate(module_dir: Path, out: Path) -> dict:
    """Leave-one-person-out on train, train->validation, checks and the saved train-only model."""
    md = ModuleData(module_dir)
    vdir = out / "validation" / "m21"
    vdir.mkdir(parents=True, exist_ok=True)
    common = load_common(md.root)
    Xtr, ytr, gtr, _ = load_split(md, "train")
    Xva, yva, gva, ids_va = load_split(md, "validation")
    makers = {"A_common_py": lambda: common_pipeline(common),
              "B_relative_C0.1": lambda: main_pipeline("rel"),
              "F_rel_fbtangent_C0.1_main": lambda: main_pipeline("rel_fbtan")}
    for C in C_GRID:
        if C != MAIN_C:
            makers[f"F_rel_fbtangent_C{C:g}"] = (lambda C=C: main_pipeline("rel_fbtan", C))
    comparison, main_val_pred, main_loso = {}, None, None
    for name, make in makers.items():
        lo = loso(make, Xtr, ytr, gtr, n_jobs=1 if name.startswith("A_") else 4)
        va, pv, _ = holdout(make, Xtr, ytr, Xva, yva)
        va["person_f1"] = {p: float(f1_score(yva[gva == p], pv[gva == p], labels=CLASSES, average="macro")) for p in np.unique(gva)}
        comparison[name] = {"loso_11_people": {k: v for k, v in lo.items() if k != "pred"}, "validation_3_people": va}
        if name.endswith("_main"):
            main_val_pred, main_loso = pv, lo
    ref_logstd = np.log(Xtr.std(-1).mean(1))
    fl_tr, fl_va = artifact_flags(Xtr, ref_logstd), artifact_flags(Xva, ref_logstd)
    keep_va, keep_tr = ~fl_va["flagged"], ~fl_tr["flagged"]
    artifacts = {"train": _flag_summary(fl_tr, ytr), "validation": _flag_summary(fl_va, yva),
                 "validation_scores_all": scores(yva, main_val_pred),
                 "validation_scores_unflagged_only": scores(yva[keep_va], main_val_pred[keep_va]),
                 "loso_scores_unflagged_only": scores(ytr[keep_tr], main_loso["pred"][keep_tr]),
                 "note": "sensitivity check only; no window is removed from training or outputs"}
    chans = md.channels(TABLE)
    ablation = {}
    for i, ch in enumerate(chans):
        lo = loso(lambda i=i: main_pipeline("rel_fbtan", drop_channel=i), Xtr, ytr, gtr)
        ablation[ch] = {"loso_pooled_f1": lo["pooled"]["f1_macro"], "loso_pooled_acc": lo["pooled"]["accuracy"]}
    base_f1 = main_loso["pooled"]["f1_macro"]
    for ch in ablation:
        ablation[ch]["delta_vs_all_channels"] = round(ablation[ch]["loso_pooled_f1"] - base_f1, 4)
    model = fit_and_save(md, out, Xtr, ytr)
    influence = feature_influence(model, chans)
    cm = comparison["F_rel_fbtangent_C0.1_main"]["validation_3_people"]["confusion_rows_true_cols_pred"]
    figs = _plots(vdir, cm, Xtr, ytr, influence)
    with open(vdir / "validation_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window_id", "state", "predicted_state", "artifact_flag"])
        for k, t, p, a in zip(ids_va, yva, main_val_pred, fl_va["flagged"]):
            w.writerow([k, t, p, int(a)])
    metrics = {"main_model": "F_rel_fbtangent_C0.1_main", "comparison": comparison, "artifacts": artifacts,
               "channel_exclusion_loso": ablation, "feature_influence": influence, "figures": figs,
               "model": str(model_paths(out)[0]), "reference_guide_f1": 0.493}
    write_json(vdir / "metrics.json", metrics)
    main = comparison["F_rel_fbtangent_C0.1_main"]
    return {"loso_pooled_f1": main["loso_11_people"]["pooled"]["f1_macro"],
            "loso_pooled_acc": main["loso_11_people"]["pooled"]["accuracy"],
            "validation_f1": main["validation_3_people"]["f1_macro"],
            "validation_acc": main["validation_3_people"]["accuracy"],
            "baseline_common_validation_f1": comparison["A_common_py"]["validation_3_people"]["f1_macro"],
            "metrics": str(vdir / "metrics.json")}


def read_template(path: Path) -> list[dict]:
    """Rows of an organizer template CSV."""
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def final(module_dir: Path, out: Path) -> dict:
    """Single guarded prediction of the 60 test windows with the train-only model."""
    md = ModuleData(module_dir)
    target = out / "submission" / "states.csv"
    mp, pp = model_paths(out)
    with FinalRun(out, "m21", [md], [target], seed=SEED):
        if mp.exists() and pp.exists() and json.loads(pp.read_text(encoding="utf-8"))["model_sha256"] == sha256(mp):
            model = joblib.load(mp)
            source = "saved train-only model"
        else:
            Xtr, ytr, _, _ = load_split(md, "train")
            model = fit_and_save(md, out, Xtr, ytr)
            source = "refitted on train"
        tmpl = read_template(md.root / "templates" / "states.csv")
        ids = [r["window_id"] for r in tmpl]
        test = {r["window_id"] for r in md.split_rows(TABLE, "test")}
        if set(ids) != test or len(ids) != len(set(ids)):
            raise ValueError("template window ids differ from test rows")
        pred = call_checked(model.predict, md.load_many(TABLE, ids).astype(np.float64))
        if not set(pred) <= set(CLASSES):
            raise ValueError(f"unexpected labels {set(pred)}")
        with open(target, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["window_id", "predicted_state"])
            w.writerows(zip(ids, pred))
    return {"rows": len(ids), "model": source, "counts": {c: int((pred == c).sum()) for c in CLASSES}, "file": str(target)}
