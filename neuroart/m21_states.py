"""Task 2.1: rest / focus / movie classification of 2 s windows across people.

Main (competition) model ``lr_current``: relative band powers plus filter-bank
(theta, alpha, beta) tangent-space vectors of shrunk channel covariances,
standardisation and multinomial logistic regression with C = 0.1. Every
trainable step sits in one pipeline, so leave-one-person-out folds refit
references, scaling and weights on the training people only. The final model
is fitted on train only; validation serves for hyper-parameter checks and
evaluation. :func:`final` always uses this model, so the submitted answers stay
reproducible.

Research models, selectable by id through :func:`make_model` and
``validate(..., method=...)``:

* ``svm_rbf`` - 40 log band powers (8-13, 13-20, 20-30.5, 30.5-40.5 Hz per
  channel), standardisation and an RBF SVM with C = 3;
* ``blend`` - weighted sum of the ``lr_current`` probabilities and the softmax
  of the SVM decision scores after aligning the class order (equal weights by
  default). The sum is a score combination, not a calibrated confidence;
* ``spectrum`` - ``lr_current`` features plus 79 log values of the
  channel-mean spectrum from 1 to 40 Hz in 0.5 Hz steps;
* ``quota`` and ``spectrum_quota`` - batch-only experiments that give exactly
  one third of a declared balanced batch to every class by the largest summed
  score. They are refused for single windows, single recordings and user files.

:func:`research` evaluates all of them on identical person-disjoint splits
(train to validation, leave-one-person-out, all 165 triples and 330
quadruples of held-out train people, nested leave-one-person-out with the
blend weight chosen inside the training people) together with channel and
feature-group ablation, and :func:`export_stand` writes the stand file.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from . import SEED
from .data import ModuleData
from .features import REL_BANDS, TANGENT_BANDS, StateFeatures, periodogram
from .guard import FinalRun, code_version, environment, now_msk, sha256, write_json
from .numerics import assert_finite, call_checked, fit_checked
from .organizer import common_digest, load_common

TABLE = "states"
CLASSES = ("rest", "focus", "movie")
CLASS_RU = {"rest": "покой", "focus": "задание", "movie": "фильм"}
CLASS_STAND = {"rest": "Покой", "focus": "Фокус", "movie": "Фильм"}
MAIN_C = 0.1
C_GRID = (1.0, 0.1, 0.01)
CLIP_UV = 149.5
FLAT_UV = 0.5
OUTLIER_Z = 3.5
N_JOBS = 2

DEFAULT_MODEL = "lr_current"
SVM_C = 3.0
LOG_POWER_BANDS = ((8, 13), (13, 20), (20, 30.5), (30.5, 40.5))
SPECTRUM_HZ = (1.0, 40.0)
LOG_FLOOR = 1e-8
BLEND_WEIGHT = 0.5
BLEND_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
PASS_F1 = 0.55
THRESHOLD_TOL = 1e-9
GUIDE_THRESHOLDS = {"f1": 0.55, "f1_second": 0.60, "acc": 0.70,
                    "note": "Руководство участника, задача 2.1, раздел А: F1-macro 0,55 - 1 балл, 0,60 - 2 балла; "
                            "Accuracy 0,70 - 1 балл. Жюри считает их на скрытом test; здесь это ориентир, а не прогноз балла."}
FEATURE_GROUPS = ("rel", "logtotal", "tan_theta", "tan_alpha", "tan_beta")
GROUP_RU = {"rel": "Относительные мощности 7 полос", "logtotal": "Общая мощность 1-40 Гц",
            "tan_theta": "Касательные векторы θ", "tan_alpha": "Касательные векторы α", "tan_beta": "Касательные векторы β"}
MODEL_INFO = {
    "lr_current": {
        "name": "Логистическая регрессия (конкурсная)", "experimental": False, "batch_only": False,
        "score_kind": "probability",
        "desc": "Относительные мощности 7 полос, общая мощность и касательные векторы ковариаций в полосах θ, α, β; "
                "стандартизация и логистическая регрессия C = 0,1. Обучение только на train. Этой моделью получены "
                "сданные ответы, она остаётся основной."},
    "svm_rbf": {
        "name": "RBF SVM, C = 3", "experimental": True, "batch_only": False,
        "score_kind": "softmax of SVM decision scores, not calibrated",
        "desc": "40 логарифмов мощности (полосы 8-13, 13-20, 20-30,5 и 30,5-40,5 Гц на 10 каналах), стандартизация "
                "и SVM с RBF-ядром, C = 3. Метка - голосование SVM. Softmax оценок SVM не является вероятностью."},
    "blend": {
        "name": "Смесь логистической регрессии и SVM", "experimental": True, "batch_only": False,
        "score_kind": "score combination, not calibrated",
        "desc": "Вероятности конкурсной модели и softmax оценок SVM складываются с равными весами после "
                "согласования порядка классов. Это объединение оценок, а не откалиброванная уверенность."},
    "spectrum": {
        "name": "Логистическая регрессия + спектр 1-40 Гц", "experimental": True, "batch_only": False,
        "score_kind": "probability",
        "desc": "К признакам конкурсной модели добавлены 79 логарифмов среднего по каналам спектра от 1 до 40 Гц "
                "с шагом 0,5 Гц. Все обучаемые шаги выполняются внутри фолда."},
    "quota": {
        "name": "Квота на партию", "experimental": True, "batch_only": True,
        "score_kind": "probability, then equal-thirds assignment",
        "desc": "Вероятности конкурсной модели, затем каждому классу назначается ровно треть окон сбалансированной "
                "партии по максимуму суммы вероятностей. Только пакетный эксперимент: к одиночному окну, отдельной "
                "записи и пользовательскому файлу не применяется. Разрешение организатора на квоты в 2.1 не получено."},
    "spectrum_quota": {
        "name": "Спектр + квота на партию", "experimental": True, "batch_only": True,
        "score_kind": "probability, then equal-thirds assignment",
        "desc": "Модель со спектром 1-40 Гц и назначение ровно трети окон партии каждому классу. Только пакетный "
                "эксперимент для партии с известным равным балансом классов; к одиночному окну, отдельной записи "
                "и пользовательскому файлу не применяется."},
}
MODEL_IDS = tuple(MODEL_INFO)
SCORE_KIND_RU = {"probability": "вероятность модели",
                 "softmax of SVM decision scores, not calibrated": "softmax оценок SVM, не вероятность",
                 "score combination, not calibrated": "сумма оценок двух моделей, не откалиброванная уверенность",
                 "probability, then equal-thirds assignment": "вероятность, затем квота на сбалансированную партию"}
CRITERION_RU = ("Кандидат получает отметку «рекомендован для одиночных окон», только если на одних и тех же разбиениях по людям "
                "выполнено всё: (a) F1-macro LOSO не ниже конкурсной модели + 0,02; (b) 165 троек: средняя F1 не ниже конкурсной "
                "+ 0,01 и побед больше, чем поражений; (c) 330 четвёрок: то же условие; (d) F1 LOSO не ниже конкурсной хотя бы у 6 "
                "из 11 человек; (e) для смеси: вложенный LOSO с выбором веса только на обучающих людях не ниже конкурсной; (f) F1 "
                "на validation не ниже конкурсной - это лишь проверка согласованности, одна validation не повышает статус модели. "
                "Конкурсная модель остаётся основной при любом исходе. Модели с квотой - только пакетный эксперимент.")
QUOTA_BASE = {"quota": "lr_current", "spectrum_quota": "spectrum"}


def main_pipeline(kind: str = "rel_fbtan", C: float = MAIN_C, drop_channel: int | None = None) -> Pipeline:
    """Feature extraction, standardisation and logistic regression in one estimator."""
    return Pipeline([("features", StateFeatures(kind=kind, drop_channel=drop_channel)),
                     ("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=C, max_iter=5000))])


def common_pipeline(common) -> Pipeline:
    """Organizer baseline: common.features followed by the steps of common.model()."""
    return Pipeline([("features", FunctionTransformer(common.features)), *common.model().steps])


class LogBandPowers(BaseEstimator, TransformerMixin):
    """Stateless log absolute band powers: the bands of LOG_POWER_BANDS times channels, band-major."""

    def fit(self, X, y=None):
        """Nothing is learned; returns self."""
        return self

    def transform(self, X):
        """log(PSD sum times 0.5 Hz + 1e-8 uV^2) for every band and channel."""
        f, p = periodogram(np.asarray(X, dtype=np.float64))
        out = np.hstack([np.log(p[..., (f >= a) & (f < b)].sum(-1) * 0.5 + LOG_FLOOR) for a, b in LOG_POWER_BANDS])
        assert_finite(out, name="log band powers")
        return out


def spectrum_freqs() -> np.ndarray:
    """Frequencies of the mean-spectrum features, 1 to 40 Hz in 0.5 Hz steps."""
    f, _ = periodogram(np.zeros((1, 1, 250)))
    return f[(f >= SPECTRUM_HZ[0]) & (f <= SPECTRUM_HZ[1])]


class MeanLogSpectrum(BaseEstimator, TransformerMixin):
    """Stateless log of the channel-mean periodogram at 1-40 Hz (79 values on the 0.5 Hz grid)."""

    def fit(self, X, y=None):
        """Nothing is learned; returns self."""
        return self

    def transform(self, X):
        """log(mean over channels of the PSD + 1e-8) per frequency bin."""
        f, p = periodogram(np.asarray(X, dtype=np.float64))
        sel = (f >= SPECTRUM_HZ[0]) & (f <= SPECTRUM_HZ[1])
        out = np.log(p[:, :, sel].mean(1) + LOG_FLOOR)
        assert_finite(out, name="mean log spectrum")
        return out


def feature_group_columns(group: str, n_channels: int) -> np.ndarray:
    """Column indices of one StateFeatures("rel_fbtan") group for the given channel count."""
    nb = len(REL_BANDS)
    tri = n_channels * (n_channels + 1) // 2
    spans = {"rel": (0, nb * n_channels), "logtotal": (nb * n_channels, (nb + 1) * n_channels)}
    start = (nb + 1) * n_channels
    for k in TANGENT_BANDS:
        spans[f"tan_{k}"] = (start, start + tri)
        start += tri
    if group not in spans:
        raise ValueError(f"unknown feature group {group!r}")
    return np.arange(*spans[group])


class FeatureGroupDrop(BaseEstimator, TransformerMixin):
    """Stateless removal of one StateFeatures column group, for feature-group ablation."""

    def __init__(self, group: str | None = None, n_channels: int = 10):
        self.group = group
        self.n_channels = n_channels

    def fit(self, X, y=None):
        """Nothing is learned; returns self."""
        return self

    def transform(self, X):
        """Input without the columns of ``group`` (unchanged when ``group`` is None)."""
        if self.group is None:
            return X
        return np.delete(np.asarray(X), feature_group_columns(self.group, self.n_channels), axis=1)


def svm_pipeline(C: float = SVM_C) -> Pipeline:
    """40 log band powers, standardisation and an RBF SVM."""
    return Pipeline([("features", LogBandPowers()), ("scale", StandardScaler()), ("clf", SVC(kernel="rbf", C=C))])


def spectrum_pipeline(C: float = MAIN_C) -> Pipeline:
    """Main features plus the 79-value mean log spectrum, standardisation and logistic regression."""
    feats = FeatureUnion([("state", StateFeatures()), ("spectrum", MeanLogSpectrum())])
    return Pipeline([("features", feats), ("scale", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=5000))])


def ablation_pipeline(drop_group: str | None = None, n_channels: int = 10) -> Pipeline:
    """Main pipeline with one feature group removed after extraction."""
    return Pipeline([("features", StateFeatures()), ("drop", FeatureGroupDrop(drop_group, n_channels)),
                     ("scale", StandardScaler()), ("clf", LogisticRegression(C=MAIN_C, max_iter=5000))])


def align_columns(source_classes, target_classes) -> np.ndarray:
    """Indices that reorder score columns given in ``source_classes`` order into ``target_classes`` order."""
    src = [str(c) for c in source_classes]
    tgt = [str(c) for c in target_classes]
    if len(set(src)) != len(src) or sorted(src) != sorted(tgt):
        raise ValueError(f"class sets differ: {src} vs {tgt}")
    return np.array([src.index(c) for c in tgt])


def blend_combine(p_lr: np.ndarray, s_svm: np.ndarray, weight: float) -> np.ndarray:
    """(1 - weight) * logistic probabilities + weight * softmax SVM scores, columns already aligned."""
    return (1.0 - weight) * np.asarray(p_lr) + weight * np.asarray(s_svm)


class ScoreBlend(BaseEstimator, ClassifierMixin):
    """Weighted sum of ``lr_current`` probabilities and softmax(SVM decision scores).

    The SVM columns are reordered to the logistic class order before summing.
    The result ranks classes; it is a score combination, not a calibrated
    probability.
    """

    def __init__(self, weight: float = BLEND_WEIGHT, lr_C: float = MAIN_C, svm_C: float = SVM_C):
        self.weight = weight
        self.lr_C = lr_C
        self.svm_C = svm_C

    def fit(self, X, y):
        """Fit both members on the same training windows and fix the column alignment."""
        self.lr_ = fit_checked(main_pipeline(C=self.lr_C), X, y)
        self.svm_ = fit_checked(svm_pipeline(self.svm_C), X, y)
        self.align()
        return self

    def align(self):
        """Set ``classes_`` from the logistic member and the SVM column order that matches it."""
        self.classes_ = np.asarray(self.lr_.classes_)
        self.svm_order_ = align_columns(self.svm_.classes_, self.classes_)
        return self

    def component_scores(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Logistic probabilities and softmax SVM scores, both in ``classes_`` order."""
        p = call_checked(self.lr_.predict_proba, X)
        s = softmax(call_checked(self.svm_.decision_function, X), axis=1)[:, self.svm_order_]
        return p, s

    def blend_scores(self, X, weight: float | None = None) -> np.ndarray:
        """Blended scores in ``classes_`` order; ``weight`` overrides the fitted weight."""
        p, s = self.component_scores(X)
        return blend_combine(p, s, self.weight if weight is None else weight)

    def predict(self, X):
        """Class with the largest blended score."""
        return self.classes_[self.blend_scores(X).argmax(1)]


class BatchOnlyError(RuntimeError):
    """Raised when a batch-only quota model is asked to label independent windows."""


def batch_quota(scores) -> np.ndarray:
    """Class column per window, exactly n/k windows per class, maximising the summed scores.

    ``scores`` has shape (n, k) with n a positive multiple of k. The Hungarian
    algorithm solves the assignment on the score matrix with every class column
    repeated n/k times. Single windows and batches that cannot be split into
    equal parts are refused.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] < 2 or s.shape[0] < s.shape[1] or s.shape[0] % s.shape[1]:
        raise BatchOnlyError(f"batch quota needs a balanced batch of n = k * m windows, got shape {s.shape}")
    assert_finite(s, name="quota scores")
    per = s.shape[0] // s.shape[1]
    _, cols = linear_sum_assignment(-np.repeat(s, per, axis=1))
    return cols // per


class BatchQuota(BaseEstimator, ClassifierMixin):
    """Batch-only experiment: scores of a base model id, then equal thirds per declared balanced batch."""

    batch_only = True

    def __init__(self, base: str = DEFAULT_MODEL):
        self.base = base

    def fit(self, X, y):
        """Fit the base model on the training windows."""
        if self.base not in ("lr_current", "spectrum", "blend"):
            raise ValueError(f"unsupported quota base {self.base!r}")
        self.model_ = fit_checked(make_model(self.base), X, y)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict(self, X):
        """Refused: a quota needs a declared balanced batch, see :meth:`predict_batch`."""
        raise BatchOnlyError("quota models are batch-only; they never label single windows, recordings or user files")

    def predict_batch(self, X, declared_balanced: bool = False):
        """Equal-share labels for a batch the caller declares balanced across classes."""
        if not declared_balanced:
            raise BatchOnlyError("the batch must be declared balanced before a quota is applied")
        classes, s, _ = class_scores(self.model_, X)
        return classes[batch_quota(s)]


def make_model(model_id: str = DEFAULT_MODEL):
    """Unfitted estimator for one of MODEL_IDS; the default is the competition model."""
    if model_id == "lr_current":
        return main_pipeline()
    if model_id == "svm_rbf":
        return svm_pipeline()
    if model_id == "blend":
        return ScoreBlend()
    if model_id == "spectrum":
        return spectrum_pipeline()
    if model_id in QUOTA_BASE:
        return BatchQuota(QUOTA_BASE[model_id])
    raise ValueError(f"unknown model id {model_id!r}; choose from {MODEL_IDS}")


def class_scores(model, X) -> tuple[np.ndarray, np.ndarray, str]:
    """Classes, per-class scores and their kind for a fitted model-id estimator."""
    if isinstance(model, BatchQuota):
        return class_scores(model.model_, X)
    if isinstance(model, ScoreBlend):
        return model.classes_, model.blend_scores(X), MODEL_INFO["blend"]["score_kind"]
    clf = model.steps[-1][1] if hasattr(model, "steps") else model
    if isinstance(clf, SVC):
        return np.asarray(model.classes_), softmax(call_checked(model.decision_function, X), axis=1), MODEL_INFO["svm_rbf"]["score_kind"]
    return np.asarray(model.classes_), call_checked(model.predict_proba, X), "probability"


def predict_windows(model, X) -> np.ndarray:
    """Labels for independent windows (unknown data, single recordings, user files); refuses quota models."""
    if getattr(model, "batch_only", False):
        raise BatchOnlyError("quota models are batch-only and cannot label independent windows")
    return call_checked(model.predict, X)


def save_model(model, model_id: str, directory: Path, extra: dict | None = None) -> dict:
    """Store a fitted model-id estimator with its parameters and SHA256 in ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    mp = directory / "model.joblib"
    joblib.dump(model, mp)
    info = MODEL_INFO[model_id]
    params = {"task": "2.1", "model_id": model_id, "name": info["name"], "experimental": info["experimental"],
              "batch_only": info["batch_only"], "score_kind": info["score_kind"], "estimator": str(model),
              "classes": [str(c) for c in model.classes_], "fit_split": "train", "seed": SEED, "code": code_version(),
              **(extra or {}), "model_sha256": sha256(mp)}
    write_json(directory / "params.json", params)
    return params


def load_model(directory: Path):
    """Load a model saved by :func:`save_model` after checking its SHA256; returns (model, params)."""
    directory = Path(directory)
    params = json.loads((directory / "params.json").read_text(encoding="utf-8"))
    mp = directory / "model.joblib"
    if sha256(mp) != params["model_sha256"]:
        raise ValueError(f"{mp} does not match the SHA256 in params.json")
    return joblib.load(mp), params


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


def class_index(labels) -> np.ndarray:
    """Positions of class labels in CLASSES."""
    return np.array([CLASSES.index(str(c)) for c in labels], dtype=int)


def class_report(y_idx, pred_idx) -> dict:
    """F1-macro, accuracy, correct count, per-class precision, recall and F1, confusion (rows truth, columns prediction)."""
    y_idx = np.asarray(y_idx, dtype=int)
    pred_idx = np.asarray(pred_idx, dtype=int)
    labels = list(range(len(CLASSES)))
    p, r, f, s = precision_recall_fscore_support(y_idx, pred_idx, labels=labels, zero_division=0)
    return {"f1": float(f.mean()), "acc": float(np.mean(y_idx == pred_idx)), "correct": int((y_idx == pred_idx).sum()),
            "n": int(len(y_idx)),
            "per_class": [{"class": c, "precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]), "support": int(s[k])}
                          for k, c in enumerate(CLASSES)],
            "confusion": confusion_matrix(y_idx, pred_idx, labels=labels).tolist()}


def macro_f1(y_idx, pred_idx) -> float:
    """F1-macro over the three classes for index labels."""
    return float(f1_score(y_idx, pred_idx, labels=list(range(len(CLASSES))), average="macro", zero_division=0))


def fold_components(Xtr, ytr, Xte, spectrum: bool = True) -> dict:
    """Fit the base estimators on one training part and score the evaluation windows in CLASSES order.

    Returns logistic probabilities ``lr``, softmax SVM scores ``svm``, SVM vote
    labels ``svm_pred`` (class indices) and, if requested, probabilities
    ``spectrum`` of the spectrum model. Nothing from ``Xte`` enters fitting.
    """
    blend = ScoreBlend().fit(Xtr, ytr)
    p, s = blend.component_scores(Xte)
    order = align_columns(blend.classes_, CLASSES)
    out = {"lr": p[:, order], "svm": s[:, order], "svm_pred": class_index(call_checked(blend.svm_.predict, Xte))}
    if spectrum:
        sp = fit_checked(spectrum_pipeline(), Xtr, ytr)
        out["spectrum"] = call_checked(sp.predict_proba, Xte)[:, align_columns(sp.classes_, CLASSES)]
    return out


def quota_by_batch(s: np.ndarray, batches) -> np.ndarray:
    """Equal-share assignment applied separately inside every batch label."""
    batches = np.asarray(batches)
    out = np.empty(len(s), dtype=int)
    for b in np.unique(batches):
        idx = batches == b
        out[idx] = batch_quota(s[idx])
    return out


def derive_predictions(comp: dict, batches, weight: float = BLEND_WEIGHT) -> dict:
    """Class indices of every model id from fold components; quota models assign inside each batch."""
    pred = {"lr_current": comp["lr"].argmax(1), "svm_rbf": np.asarray(comp["svm_pred"]),
            "blend": blend_combine(comp["lr"], comp["svm"], weight).argmax(1),
            "quota": quota_by_batch(comp["lr"], batches)}
    if "spectrum" in comp:
        pred["spectrum"] = comp["spectrum"].argmax(1)
        pred["spectrum_quota"] = quota_by_batch(comp["spectrum"], batches)
    return {k: pred[k] for k in MODEL_IDS if k in pred}


def model_scores(comp: dict, model_id: str, weight: float = BLEND_WEIGHT) -> np.ndarray:
    """Per-class scores behind a model id's decision, in CLASSES order."""
    if model_id in ("lr_current", "quota"):
        return comp["lr"]
    if model_id == "svm_rbf":
        return comp["svm"]
    if model_id == "blend":
        return blend_combine(comp["lr"], comp["svm"], weight)
    return comp["spectrum"]


def reaches(values, threshold: float = PASS_F1) -> np.ndarray:
    """values >= threshold in exact arithmetic.

    F1 values that equal the threshold as fractions (for example 33 of 60
    windows under an equal-thirds quota give exactly 0.55) may land a few ulp
    below it in floating point, depending on the class summation order; values
    within THRESHOLD_TOL below the threshold therefore count as reaching it.
    """
    return np.asarray(values, dtype=np.float64) >= threshold - THRESHOLD_TOL


def choose_weight(y_idx, p_lr, s_svm, grid=BLEND_GRID) -> tuple[float, list[float]]:
    """Blend weight with the highest pooled F1-macro; ties go to the weight nearest 0.5, then the smaller one."""
    f1s = [macro_f1(y_idx, blend_combine(p_lr, s_svm, w).argmax(1)) for w in grid]
    best = max(f1s)
    cands = [w for w, f in zip(grid, f1s) if f == best]
    return float(min(cands, key=lambda w: (abs(w - 0.5), w))), f1s


def selection_criterion() -> dict:
    """Pre-registered rule for recommending a research model; written before any evaluation runs."""
    return {
        "default": DEFAULT_MODEL,
        "default_unchanged": "lr_current stays the default and the only model used for the submitted answers, whatever the outcome.",
        "eligible": ["svm_rbf", "blend", "spectrum"],
        "not_eligible_for_single_windows": ["quota", "spectrum_quota"],
        "rule": "A candidate is marked 'recommended for single windows' only if ALL hold on identical person-disjoint splits: "
                "(a) LOSO pooled F1-macro >= lr_current + 0.02; "
                "(b) 165 triples: mean F1 >= lr_current + 0.01 and wins > losses; "
                "(c) 330 quadruples: mean F1 >= lr_current + 0.01 and wins > losses; "
                "(d) LOSO per-person F1 not lower than lr_current for at least 6 of 11 people; "
                "(e) blend only: nested LOSO F1 with the weight chosen inside the training people >= lr_current LOSO F1; "
                "(f) validation F1 not lower than lr_current (consistency check only, it can never promote a model alone).",
        "quota_models": "Batch-only experiments, reported with the same metrics; never applied to unknown data, single recordings or user files.",
        "blend_weight_grid": list(BLEND_GRID),
        "blend_weight_choice": "highest pooled inner-LOSO F1-macro on the training people of the outer fold; ties to the weight nearest 0.5, then the smaller weight",
        "pass_threshold_f1": PASS_F1,
        "hypothesis_h1": {
            "statement": "rest is the weakest class of lr_current because the absolute power level differs between people; "
                         "removing the absolute-level group (log total power, 10 columns) raises LOSO rest recall",
            "test": "feature-group ablation 'logtotal' on the same 11 LOSO folds",
            "supported_if": "LOSO rest recall rises by at least 3 of 55 windows and LOSO F1-macro falls by no more than 0.01",
        },
    }


def _run_task(spec: tuple, X, y, tr, te):
    """One fold of the research grid: components or an ablation variant fitted on ``tr`` and scored on ``te``."""
    if spec[0] == "components":
        return fold_components(X[tr], y[tr], X[te], spectrum=spec[1])
    if spec[0] == "channel":
        model = main_pipeline(drop_channel=spec[1])
    else:
        model = ablation_pipeline(spec[1], X.shape[1])
    model = fit_checked(model, X[tr], y[tr])
    return class_index(call_checked(model.predict, X[te]))


def _pooled(parts: list[tuple[np.ndarray, dict]], n: int) -> dict:
    """Stack per-fold component arrays back into the original window order."""
    out = {}
    for idx, comp in parts:
        for k, v in comp.items():
            if k not in out:
                out[k] = np.zeros((n, *np.asarray(v).shape[1:]), dtype=np.asarray(v).dtype)
            out[k][idx] = v
    return out


def _loss_analysis(y, base, pred, groups, ids) -> dict:
    """Where a model differs from lr_current: fixed and broken windows, confusion change, per-person F1 change."""
    fixed = (base != y) & (pred == y)
    broken = (base == y) & (pred != y)
    cm_delta = (np.array(class_report(y, pred)["confusion"]) - np.array(class_report(y, base)["confusion"])).tolist()
    people = []
    for p in sorted(np.unique(groups)):
        m = groups == p
        people.append({"subject": str(p), "delta_f1": macro_f1(y[m], pred[m]) - macro_f1(y[m], base[m])})
    worst = sorted(((cm_delta[i][j], i, j) for i in range(3) for j in range(3) if i != j), reverse=True)[0]
    return {"fixed": int(fixed.sum()), "broken": int(broken.sum()),
            "fixed_by_true_class": {c: int((fixed & (y == k)).sum()) for k, c in enumerate(CLASSES)},
            "broken_by_true_class": {c: int((broken & (y == k)).sum()) for k, c in enumerate(CLASSES)},
            "confusion_delta": cm_delta,
            "largest_new_confusion": {"truth": CLASSES[worst[1]], "pred": CLASSES[worst[2]], "added_windows": int(worst[0])},
            "per_person_delta_f1": people,
            "people_worse": [q["subject"] for q in people if q["delta_f1"] < 0],
            "broken_windows": [{"id": ids[i], "truth": CLASSES[y[i]], "lr_current": CLASSES[base[i]], "model": CLASSES[pred[i]]}
                               for i in np.flatnonzero(broken)] if ids is not None else None,
            "fixed_windows": [{"id": ids[i], "truth": CLASSES[y[i]], "lr_current": CLASSES[base[i]], "model": CLASSES[pred[i]]}
                              for i in np.flatnonzero(fixed)] if ids is not None else None}


def _split_summary(f1s: dict, accs: dict, held: list, people: list) -> dict:
    """Mean, deciles, pass share, wins and losses against lr_current and person involvement in losses."""
    base = np.asarray(f1s["lr_current"])
    out = {}
    for k, v in f1s.items():
        v = np.asarray(v)
        a = np.asarray(accs[k])
        lose = v < base - THRESHOLD_TOL
        win = v > base + THRESHOLD_TOL
        inv = {}
        if k != "lr_current" and lose.any():
            for p in people:
                has = np.array([p in h for h in held])
                inv[str(p)] = {"share_of_splits_lost": float(lose[has].mean()), "splits": int(has.sum())}
        out[k] = {"n": int(len(v)), "f1": v.tolist(), "acc": a.tolist(), "acc_mean": float(a.mean()),
                  "mean": float(v.mean()), "median": float(np.median(v)),
                  "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                  "share_ge_055": float(reaches(v).mean()), "count_ge_055": int(reaches(v).sum()),
                  "count_exactly_055": int((np.abs(v - PASS_F1) <= THRESHOLD_TOL).sum()),
                  "count_ge_055_float_compare": int((v >= PASS_F1).sum()),
                  "wins_vs_lr_current": int(win.sum()), "losses_vs_lr_current": int(lose.sum()),
                  "ties_vs_lr_current": int((~win & ~lose).sum()), "mean_delta_vs_lr_current": float((v - base).mean()),
                  "held": [list(h) for h in held],
                  "loss_share_by_person": inv}
    return out


def _person_stability(parts, y, groups, weight) -> dict:
    """Each held-out person's own F1 across all splits that hold them out, per model."""
    acc = {}
    for idx, comp, batches in parts:
        pred = derive_predictions(comp, batches, weight)
        for p in np.unique(groups[idx]):
            m = groups[idx] == p
            for k, v in pred.items():
                acc.setdefault(k, {}).setdefault(str(p), []).append(macro_f1(y[idx][m], v[m]))
    return {k: {p: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n_splits": len(v)}
                for p, v in d.items()} for k, d in acc.items()}


def _check_candidates(res: dict, nested: dict) -> dict:
    """Apply the pre-registered criterion to every eligible candidate."""
    base = res["lr_current"]
    out = {}
    for k in selection_criterion()["eligible"]:
        r = res[k]
        pp_base = {q["subject"]: q["f1"] for q in base["loso"]["per_person"]}
        not_lower = sum(q["f1"] >= pp_base[q["subject"]] for q in r["loso"]["per_person"])
        checks = {
            "a_loso_gain_ge_0.02": r["loso"]["f1"] - base["loso"]["f1"] >= 0.02,
            "b_triples_mean_gain_ge_0.01_and_wins_gt_losses": (r["triples"]["mean"] - base["triples"]["mean"] >= 0.01
                                                               and r["triples"]["wins_vs_lr_current"] > r["triples"]["losses_vs_lr_current"]),
            "c_quads_mean_gain_ge_0.01_and_wins_gt_losses": (r["quads"]["mean"] - base["quads"]["mean"] >= 0.01
                                                             and r["quads"]["wins_vs_lr_current"] > r["quads"]["losses_vs_lr_current"]),
            "d_people_not_lower_ge_6_of_11": not_lower >= 6,
            "f_validation_not_lower": r["validation"]["f1"] >= base["validation"]["f1"],
        }
        if k == "blend":
            checks["e_nested_loso_ge_lr_current"] = nested["loso"]["f1"] >= base["loso"]["f1"]
        out[k] = {"checks": checks, "people_not_lower": int(not_lower), "recommended_for_single_windows": all(checks.values())}
    return out


def _channel_ablation(outputs: dict, y_tr, y_va, g_tr, base_loso: float, base_val: float, channels, specs) -> dict:
    """LOSO and validation F1 deltas of every channel or feature-group variant of lr_current."""
    rows = {}
    for spec in specs:
        pred = np.zeros(len(y_tr), dtype=int)
        for p in np.unique(g_tr):
            pred[g_tr == p] = outputs[("ablation_loso", spec, p)]
        lo = macro_f1(y_tr, pred)
        va = macro_f1(y_va, outputs[("ablation_validation", spec)])
        rows[spec] = {"loso_f1": lo, "loso_acc": float(np.mean(pred == y_tr)), "validation_f1": va,
                      "delta_f1": lo - base_loso, "delta_f1_validation": va - base_val,
                      "loso_recall": [q["recall"] for q in class_report(y_tr, pred)["per_class"]],
                      "loso_correct_per_class": np.diag(class_report(y_tr, pred)["confusion"]).tolist()}
    ch = [rows[("channel", i)] for i in range(len(channels))]
    gr = [rows[("group", g)] for g in FEATURE_GROUPS]
    return {"model": "lr_current", "metric": "LOSO F1-macro, 11 people of train; validation F1 as a second view",
            "base_loso_f1": base_loso, "base_validation_f1": base_val,
            "channels": list(channels), "loso_f1": [r["loso_f1"] for r in ch], "delta_f1": [r["delta_f1"] for r in ch],
            "delta_f1_validation": [r["delta_f1_validation"] for r in ch],
            "loso_recall_per_class": [r["loso_recall"] for r in ch],
            "loso_correct_per_class": [r["loso_correct_per_class"] for r in ch],
            "groups": list(FEATURE_GROUPS), "group_names": [GROUP_RU[g] for g in FEATURE_GROUPS],
            "group_loso_f1": [r["loso_f1"] for r in gr], "group_delta_f1": [r["delta_f1"] for r in gr],
            "group_delta_f1_validation": [r["delta_f1_validation"] for r in gr],
            "group_loso_recall_per_class": [r["loso_recall"] for r in gr],
            "group_loso_correct_per_class": [r["loso_correct_per_class"] for r in gr],
            "note": "sensitivity of the model to removing an input, not a physiological cause"}


def _hypothesis_h1(base_loso: dict, abl: dict) -> dict:
    """Evaluate the pre-registered hypothesis H1 from the 'logtotal' feature-group ablation."""
    k = abl["groups"].index("logtotal")
    rest = CLASSES.index("rest")
    base_rest = base_loso["confusion"][rest][rest]
    new_rest = abl["group_loso_correct_per_class"][k][rest]
    delta_f1 = abl["group_delta_f1"][k]
    supported = (new_rest - base_rest >= 3) and (delta_f1 >= -0.01)
    return {**selection_criterion()["hypothesis_h1"], "rest_correct_base": int(base_rest), "rest_correct_without_logtotal": int(new_rest),
            "rest_n": int(sum(base_loso["confusion"][rest])), "delta_f1": delta_f1,
            "correct_per_class_without_logtotal": abl["group_loso_correct_per_class"][k],
            "supported": bool(supported),
            "note": "an ablation shows model sensitivity on these 11 people; it is not evidence of a physiological cause"}


def research(module_dir: Path, out_dir: Path, stand_path: Path | None = None, n_jobs: int = N_JOBS) -> dict:
    """Evaluate every model id on identical person-disjoint splits and write results, figures and the stand file.

    Writes ``protocol.json`` (the pre-registered criterion) before any fitting,
    then ``results.json``, ``figures/*.png`` and, if ``stand_path`` is given,
    the stand export. Uses train and validation only.
    """
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = {"written": now_msk(), "code": code_version(), "seed": SEED, "criterion": selection_criterion()}
    write_json(out_dir / "protocol.json", protocol)
    md = ModuleData(module_dir)
    Xtr, ytr_s, gtr, ids_tr = load_split(md, "train")
    Xva, yva_s, gva, ids_va = load_split(md, "validation")
    ytr, yva = class_index(ytr_s), class_index(yva_s)
    X = np.concatenate([Xtr, Xva])
    y_all = np.concatenate([ytr_s, yva_s])
    n_tr = len(ytr)
    tr_all = np.arange(n_tr)
    va_all = np.arange(n_tr, len(X))
    people = sorted(str(p) for p in np.unique(gtr))
    splits = {"loso": [(p,) for p in people], "triples": list(combinations(people, 3)),
              "quads": list(combinations(people, 4)), "pairs": list(combinations(people, 2))}
    channels = md.channels(TABLE)
    specs = [("channel", i) for i in range(len(channels))] + [("group", g) for g in FEATURE_GROUPS]
    jobs = [(("validation",), ("components", True), tr_all, va_all)]
    for kind, held_list in splits.items():
        for held in held_list:
            te = np.flatnonzero(np.isin(gtr, held))
            jobs.append(((kind, held), ("components", kind != "pairs"), np.setdiff1d(tr_all, te), te))
    for spec in specs:
        jobs.append((("ablation_validation", spec), spec, tr_all, va_all))
        for p in people:
            te = np.flatnonzero(gtr == p)
            jobs.append((("ablation_loso", spec, p), spec, np.setdiff1d(tr_all, te), te))
    results = Parallel(n_jobs=n_jobs)(delayed(_run_task)(spec, X, y_all, tr, te) for _, spec, tr, te in jobs)
    outputs = {key: (te, r) for (key, _, _, te), r in zip(jobs, results)}
    t_fit = time.time() - t0

    val_comp = outputs[("validation",)][1]
    val_pred = derive_predictions(val_comp, np.zeros(len(yva), dtype=int))
    loso_parts = [(outputs[("loso", (p,))][0], outputs[("loso", (p,))][1]) for p in people]
    loso_comp = _pooled(loso_parts, n_tr)
    loso_pred = derive_predictions(loso_comp, gtr)
    split_f1 = {}
    stability = {}
    for kind in ("triples", "quads"):
        f1s = {k: [] for k in MODEL_IDS}
        accs = {k: [] for k in MODEL_IDS}
        parts = []
        for held in splits[kind]:
            te, comp = outputs[(kind, held)]
            pred = derive_predictions(comp, np.zeros(len(te), dtype=int))
            for k, v in pred.items():
                f1s[k].append(macro_f1(ytr[te], v))
                accs[k].append(float(np.mean(ytr[te] == v)))
            parts.append((te, comp, np.zeros(len(te), dtype=int)))
        split_f1[kind] = _split_summary(f1s, accs, splits[kind], people)
        stability[kind] = _person_stability(parts, ytr, gtr, BLEND_WEIGHT)

    res = {}
    for k in MODEL_IDS:
        v = class_report(yva, val_pred[k])
        v["pred"] = val_pred[k].tolist()
        v["scores"] = np.round(model_scores(val_comp, k), 6).tolist()
        v["score_kind"] = MODEL_INFO[k]["score_kind"]
        v["per_person"] = [{"subject": str(p), "f1": macro_f1(yva[gva == p], val_pred[k][gva == p]),
                            "acc": float(np.mean(yva[gva == p] == val_pred[k][gva == p])), "n": int((gva == p).sum())}
                           for p in sorted(np.unique(gva))]
        lo = class_report(ytr, loso_pred[k])
        lo["per_person"] = [{"subject": p, "f1": macro_f1(ytr[gtr == p], loso_pred[k][gtr == p]),
                             "acc": float(np.mean(ytr[gtr == p] == loso_pred[k][gtr == p])), "n": int((gtr == p).sum())}
                            for p in people]
        pf = np.array([q["f1"] for q in lo["per_person"]])
        lo["person_f1_mean"], lo["person_f1_sd"] = float(pf.mean()), float(pf.std())
        lo["person_f1_min"], lo["person_f1_max"] = float(pf.min()), float(pf.max())
        lo["pred"] = loso_pred[k].tolist()
        lo["quota_batch"] = "one held-out person (5 + 5 + 5)" if MODEL_INFO[k]["batch_only"] else None
        res[k] = {"validation": v, "loso": lo, "triples": split_f1["triples"][k], "quads": split_f1["quads"][k],
                  "person_stability": {kind: stability[kind][k] for kind in stability}}
        if k != "lr_current":
            res[k]["loss_analysis"] = {
                "validation": _loss_analysis(yva, val_pred["lr_current"], val_pred[k], gva, ids_va),
                "loso": _loss_analysis(ytr, loso_pred["lr_current"], loso_pred[k], gtr, ids_tr)}

    outer = []
    nested_pred = np.zeros(n_tr, dtype=int)
    for o in people:
        y_in, p_in, s_in = [], [], []
        for i in people:
            if i == o:
                continue
            te, comp = outputs[("pairs", tuple(sorted((o, i))))]
            m = gtr[te] == i
            y_in.append(ytr[te][m])
            p_in.append(comp["lr"][m])
            s_in.append(comp["svm"][m])
        w, f1s = choose_weight(np.concatenate(y_in), np.concatenate(p_in), np.concatenate(s_in))
        m = gtr == o
        nested_pred[m] = blend_combine(loso_comp["lr"][m], loso_comp["svm"][m], w).argmax(1)
        outer.append({"subject": o, "weight": w, "inner_f1_by_weight": f1s,
                      "f1": macro_f1(ytr[m], nested_pred[m]), "acc": float(np.mean(ytr[m] == nested_pred[m])), "n": int(m.sum())})
    w_val, f1s_val = choose_weight(ytr, loso_comp["lr"], loso_comp["svm"])
    nested_val = blend_combine(val_comp["lr"], val_comp["svm"], w_val).argmax(1)
    nested_loso = class_report(ytr, nested_pred)
    nested_loso["per_person"] = outer
    nested_loso["pred"] = nested_pred.tolist()
    nv = class_report(yva, nested_val)
    nv.update({"weight": w_val, "inner_f1_by_weight": f1s_val, "pred": nested_val.tolist()})
    nested = {"model": "blend", "grid": list(BLEND_GRID),
              "rule": selection_criterion()["blend_weight_choice"],
              "outer": "leave one train person out; the weight is chosen by an inner leave-one-person-out over the other 10 people",
              "loso": nested_loso, "validation": nv,
              "reference_loso_f1": {"lr_current": res["lr_current"]["loso"]["f1"], "blend_equal_weights": res["blend"]["loso"]["f1"]}}

    abl = _channel_ablation({key: r for key, (_, r) in outputs.items() if key[0].startswith("ablation")}, ytr, yva, gtr,
                            res["lr_current"]["loso"]["f1"], res["lr_current"]["validation"]["f1"], channels, specs)
    decision = _check_candidates(res, nested)
    hyp = _hypothesis_h1(res["lr_current"]["loso"], abl)
    feats = MeanLogSpectrum().transform(X)
    results_doc = {
        "task": "2.1", "generated": now_msk(), "code": code_version(), "environment": environment(), "seed": SEED,
        "criterion": selection_criterion(), "criterion_written_at": protocol["written"],
        "data": {"train_windows": n_tr, "train_people": len(people), "validation_windows": int(len(yva)),
                 "validation_people": int(len(np.unique(gva))), "channels": list(channels), "fs": 125,
                 "splits": {k: len(v) for k, v in splits.items()}, "test_signals_read": len(md.test_reads)},
        "classes": list(CLASSES), "models": {k: MODEL_INFO[k] for k in MODEL_IDS},
        "windows": [{"id": i, "subject": str(s), "truth": CLASSES[t]} for i, s, t in zip(ids_va, gva, yva)],
        "train_windows": [{"id": i, "subject": str(s), "truth": CLASSES[t]} for i, s, t in zip(ids_tr, gtr, ytr)],
        "results": res, "nested": nested, "ablation": abl, "decision": decision, "hypotheses": {"H1": hyp},
        "thresholds": GUIDE_THRESHOLDS,
        "spectra": {"freq": spectrum_freqs().tolist(),
                    "train_class_mean_log_psd": {c: feats[:n_tr][ytr == k].mean(0).tolist() for k, c in enumerate(CLASSES)},
                    "validation_log_psd": np.round(feats[n_tr:], 4).tolist()},
        "seconds": {"fitting": round(t_fit, 1), "total": round(time.time() - t0, 1)},
        "n_jobs": n_jobs,
    }
    write_json(out_dir / "results.json", results_doc)
    results_doc["figures"] = research_figures(results_doc, out_dir / "figures")
    write_json(out_dir / "results.json", results_doc)
    if stand_path is not None:
        export_stand(results_doc, Path(stand_path), Xva)
    return results_doc


def research_figures(doc: dict, fig_dir: Path) -> list[str]:
    """Confusion matrices, split F1 distributions, per-person LOSO F1 and ablation bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    files = []
    names = [CLASS_RU[c] for c in CLASSES]
    fig, axes = plt.subplots(2, len(MODEL_IDS), figsize=(3.1 * len(MODEL_IDS), 6.4))
    for col, k in enumerate(MODEL_IDS):
        for row, split in enumerate(("validation", "loso")):
            r = doc["results"][k][split]
            cm = np.asarray(r["confusion"])
            ax = axes[row, col]
            ax.imshow(cm, cmap="Blues")
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set_xticks(range(3), names, fontsize=7)
            ax.set_yticks(range(3), names, fontsize=7)
            ax.set_title(f"{k}\n{'validation' if row == 0 else 'LOSO'} F1 {r['f1']:.3f}", fontsize=8)
    fig.supxlabel("Прогноз")
    fig.supylabel("Истина")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_all_models.png", dpi=130)
    plt.close(fig)
    files.append(str(fig_dir / "confusion_all_models.png"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, kind in zip(axes, ("triples", "quads")):
        ax.boxplot([doc["results"][k][kind]["f1"] for k in MODEL_IDS], tick_labels=list(MODEL_IDS))
        ax.axhline(PASS_F1, color="#c44", lw=1, ls="--")
        n = doc["results"]["lr_current"][kind]["n"]
        ax.set_title(f"F1-macro, {n} {'троек' if kind == 'triples' else 'четвёрок'} отложенных людей")
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "split_f1.png", dpi=130)
    plt.close(fig)
    files.append(str(fig_dir / "split_f1.png"))
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = range(len(doc["results"]["lr_current"]["loso"]["per_person"]))
    for k in MODEL_IDS:
        ax.plot(xs, [q["f1"] for q in doc["results"][k]["loso"]["per_person"]], marker="o", label=k)
    ax.plot(xs, [q["f1"] for q in doc["nested"]["loso"]["per_person"]], marker="x", ls="--", color="k", label="blend nested")
    ax.set_xticks(xs, [q["subject"][:4] for q in doc["results"]["lr_current"]["loso"]["per_person"]], fontsize=7)
    ax.set_ylabel("F1-macro отложенного человека")
    ax.legend(fontsize=7, ncol=4)
    ax.set_title("LOSO: устойчивость по людям")
    fig.tight_layout()
    fig.savefig(fig_dir / "loso_per_person.png", dpi=130)
    plt.close(fig)
    files.append(str(fig_dir / "loso_per_person.png"))
    a = doc["ablation"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].bar(a["channels"], a["delta_f1"], color="#3b6ea8")
    axes[0].set_title("Исключение канала: ΔF1 LOSO (чувствительность модели)")
    axes[1].bar([g.replace("_", " ") for g in a["groups"]], a["group_delta_f1"], color="#6a8f3b")
    axes[1].set_title("Исключение группы признаков: ΔF1 LOSO")
    for ax in axes:
        ax.axhline(0, color="k", lw=0.8)
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation.png", dpi=130)
    plt.close(fig)
    files.append(str(fig_dir / "ablation.png"))
    return files


def _r(v, nd: int = 4):
    """Round floats inside nested lists for the stand file."""
    if isinstance(v, (list, tuple)):
        return [_r(x, nd) for x in v]
    return round(float(v), nd) if isinstance(v, float) else v


def _stand_split(r: dict, with_pred: bool) -> dict:
    """Stand view of a validation or LOSO report."""
    out = {"f1": _r(r["f1"]), "acc": _r(r["acc"]), "correct": r["correct"], "n": r["n"],
           "per_class": [{"class": q["class"], "precision": _r(q["precision"]), "recall": _r(q["recall"]), "f1": _r(q["f1"])}
                         for q in r["per_class"]],
           "confusion": r["confusion"]}
    if with_pred:
        out["pred"] = r["pred"]
    return out


def _stand_splits(r: dict, people: list) -> dict:
    """Stand view of the triple or quadruple summary with every per-split F1 and accuracy."""
    return {"n": r["n"], "f1": _r(r["f1"]), "acc": _r(r["acc"]), "mean": _r(r["mean"]), "acc_mean": _r(r["acc_mean"]),
            "median": _r(r["median"]), "share_ge_055": _r(r["share_ge_055"]), "count_ge_055": r["count_ge_055"],
            "count_exactly_055": r["count_exactly_055"],
            "wins": r["wins_vs_lr_current"], "losses": r["losses_vs_lr_current"], "ties": r["ties_vs_lr_current"],
            "held": [[people.index(p) for p in h] for h in r["held"]]}


def export_stand(doc: dict, path: Path, signals: np.ndarray | None = None) -> dict:
    """Write the stand file (R/stand/states.json) from a :func:`research` result.

    Window order equals ``doc["windows"]``; every ``pred`` list and every
    signal row follow that order, so confusion-matrix cells can be linked to
    real windows by id.
    """
    models = [{"id": k, "name": MODEL_INFO[k]["name"], "selected": k == DEFAULT_MODEL,
               "experimental": MODEL_INFO[k]["experimental"], "desc": MODEL_INFO[k]["desc"],
               "score_kind": MODEL_INFO[k]["score_kind"], "score_kind_ru": SCORE_KIND_RU[MODEL_INFO[k]["score_kind"]],
               **({"batch_only": True} if MODEL_INFO[k]["batch_only"] else {})} for k in MODEL_IDS]
    people = sorted({w["subject"] for w in doc["train_windows"]})
    results = {}
    for k in MODEL_IDS:
        r = doc["results"][k]
        lo = _stand_split(r["loso"], False)
        lo["per_person"] = [{"subject": q["subject"], "f1": _r(q["f1"]), "acc": _r(q["acc"]), "n": q["n"]} for q in r["loso"]["per_person"]]
        val = _stand_split(r["validation"], True)
        val["proba" if r["validation"]["score_kind"].startswith("probability") else "scores"] = _r(r["validation"]["scores"], 4)
        val["score_kind"] = r["validation"]["score_kind"]
        val["per_person"] = [{"subject": q["subject"], "f1": _r(q["f1"]), "acc": _r(q["acc"]), "n": q["n"]} for q in r["validation"]["per_person"]]
        results[k] = {"validation": val, "loso": lo,
                      "triples": _stand_splits(r["triples"], people), "quads": _stand_splits(r["quads"], people)}
        if "loss_analysis" in r:
            la = r["loss_analysis"]
            results[k]["vs_lr_current"] = {
                "validation": {"fixed": la["validation"]["fixed"], "broken": la["validation"]["broken"],
                               "confusion_delta": la["validation"]["confusion_delta"],
                               "largest_new_confusion": la["validation"]["largest_new_confusion"],
                               "fixed_ids": [w["id"] for w in la["validation"]["fixed_windows"]],
                               "broken_ids": [w["id"] for w in la["validation"]["broken_windows"]]},
                "loso": {"fixed": la["loso"]["fixed"], "broken": la["loso"]["broken"],
                         "confusion_delta": la["loso"]["confusion_delta"],
                         "largest_new_confusion": la["loso"]["largest_new_confusion"],
                         "people_worse": la["loso"]["people_worse"]}}
    n = doc["nested"]
    nested = {"model": "blend", "grid": n["grid"], "rule_ru": "вес смеси выбирается по F1 внутреннего LOSO только на обучающих людях внешнего фолда",
              "loso": {**_stand_split(n["loso"], False),
                       "per_person": [{"subject": q["subject"], "f1": _r(q["f1"]), "acc": _r(q["acc"]), "n": q["n"], "weight": q["weight"]}
                                      for q in n["loso"]["per_person"]]},
              "validation": {**_stand_split(n["validation"], True), "weight": n["validation"]["weight"]},
              "reference_loso_f1": {k: _r(v) for k, v in n["reference_loso_f1"].items()}}
    a = doc["ablation"]
    ablation = {"model": a["model"], "metric": "f1", "metric_desc": "F1-macro LOSO на 11 людях train; delta - разница с моделью на всех каналах",
                "base_f1": _r(a["base_loso_f1"]), "base_f1_validation": _r(a["base_validation_f1"]),
                "channels": [{"channel": c, "f1": _r(f), "delta": _r(d), "delta_validation": _r(dv), "recall": _r(rc)}
                             for c, f, d, dv, rc in zip(a["channels"], a["loso_f1"], a["delta_f1"], a["delta_f1_validation"], a["loso_recall_per_class"])],
                "delta_f1": _r(a["delta_f1"]),
                "groups": [{"id": g, "name": nm, "f1": _r(f), "delta": _r(d), "delta_validation": _r(dv), "recall": _r(rc)}
                           for g, nm, f, d, dv, rc in zip(a["groups"], a["group_names"], a["group_loso_f1"], a["group_delta_f1"],
                                                          a["group_delta_f1_validation"], a["group_loso_recall_per_class"])],
                "note": "чувствительность модели, не физиологическая причина"}
    out = {"generated": doc["generated"], "code": doc["code"],
           "thresholds": doc["thresholds"],
           "criterion": {"rule_ru": CRITERION_RU, "rule": doc["criterion"]["rule"], "written_at": doc["criterion_written_at"],
                         "default": DEFAULT_MODEL, "blend_weight_grid": doc["criterion"]["blend_weight_grid"],
                         "hypothesis_h1": doc["criterion"]["hypothesis_h1"]},
           "classes": [{"id": c, "name": CLASS_STAND[c]} for c in CLASSES],
           "models": models,
           "windows": [{"id": w["id"], "subject": w["subject"], "truth": w["truth"], "truth_index": CLASSES.index(w["truth"])}
                       for w in doc["windows"]],
           "train_people": people,
           "results": results, "nested": nested, "ablation": ablation,
           "decision": {"default": DEFAULT_MODEL,
                        "criterion": CRITERION_RU,
                        "candidates": {k: {"recommended": v["recommended_for_single_windows"],
                                           "checks": v["checks"]} for k, v in doc["decision"].items()},
                        "note": "Основной остаётся конкурсная модель. Модели с квотой - только пакетный эксперимент."},
           "hypotheses": {"H1": {"statement": doc["hypotheses"]["H1"]["statement"],
                                 "statement_ru": "Гипотеза H1: покой распознаётся хуже всего из-за различий общего уровня мощности "
                                                 "между людьми; если убрать группу «общая мощность» (10 признаков), полнота покоя "
                                                 "в LOSO вырастет минимум на 3 окна из 55 при падении F1 не более 0,01.",
                                 "supported": doc["hypotheses"]["H1"]["supported"],
                                 "rest_correct_base": doc["hypotheses"]["H1"]["rest_correct_base"],
                                 "rest_correct_without_logtotal": doc["hypotheses"]["H1"]["rest_correct_without_logtotal"],
                                 "rest_n": doc["hypotheses"]["H1"]["rest_n"], "delta_f1": _r(doc["hypotheses"]["H1"]["delta_f1"]),
                                 "label": "гипотеза; исключение признаков показывает чувствительность модели, не причину"}},
           "spectra": {"freq": doc["spectra"]["freq"], "unit": "log PSD, мкВ²/Гц, среднее по 10 каналам",
                       "train_class_mean": {c: _r(v) for c, v in doc["spectra"]["train_class_mean_log_psd"].items()},
                       "windows": doc["spectra"]["validation_log_psd"]},
           "source": "HBN EEG Release 3 (Child Mind Institute), адаптация организатора, CC BY-SA 4.0; только train и validation"}
    if signals is not None:
        out["signals"] = {"fs": 125, "channels": doc["data"]["channels"], "unit": "мкВ", "rounding": 0.1,
                          "data": np.round(np.asarray(signals, dtype=np.float64), 1).tolist()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return out


def export_stand_from_results(results_path: Path, module_dir: Path, stand_path: Path) -> dict:
    """Rebuild the stand file from a saved results.json and the validation signals, without refitting."""
    doc = json.loads(Path(results_path).read_text(encoding="utf-8"))
    md = ModuleData(module_dir)
    Xva, _, _, ids_va = load_split(md, "validation")
    if ids_va != [w["id"] for w in doc["windows"]]:
        raise ValueError("validation window order differs from results.json")
    return export_stand(doc, Path(stand_path), Xva)


def _fold(make, X, y, g, person):
    """Fit on all people but one and predict the held-out person."""
    tr = g != person
    m = fit_checked(make(), X[tr], y[tr])
    return person, call_checked(m.predict, X[~tr])


def loso(make, X, y, g, n_jobs: int = N_JOBS) -> dict:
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


def validate(module_dir: Path, out: Path, method: str = DEFAULT_MODEL) -> dict:
    """Validation run; the default method reproduces the submitted pipeline, other model ids run :func:`validate_method`."""
    if method != DEFAULT_MODEL:
        return validate_method(module_dir, out, method)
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
        lo = loso(make, Xtr, ytr, gtr, n_jobs=1 if name.startswith("A_") else N_JOBS)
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


def validate_method(module_dir: Path, out: Path, method: str, n_jobs: int = N_JOBS) -> dict:
    """LOSO and train-to-validation scores of one research model id next to lr_current; saves the train-only model.

    Outputs go to ``out/validation/m21_<method>`` and ``out/models/m21_<method>``,
    so the competition model files of the default run are never replaced. For
    quota models the LOSO quota is applied per held-out person and the
    validation quota over all 45 windows (batch experiment only).
    """
    if method not in MODEL_IDS:
        raise ValueError(f"unknown method {method!r}; choose from {MODEL_IDS}")
    md = ModuleData(module_dir)
    vdir = out / "validation" / f"m21_{method}"
    vdir.mkdir(parents=True, exist_ok=True)
    Xtr, ytr_s, gtr, _ = load_split(md, "train")
    Xva, yva_s, gva, ids_va = load_split(md, "validation")
    ytr, yva = class_index(ytr_s), class_index(yva_s)
    people = sorted(np.unique(gtr))
    spectrum = method in ("spectrum", "spectrum_quota")
    folds = Parallel(n_jobs=n_jobs)(delayed(fold_components)(Xtr[gtr != p], ytr_s[gtr != p], Xtr[gtr == p], spectrum) for p in people)
    loso_comp = _pooled([(np.flatnonzero(gtr == p), c) for p, c in zip(people, folds)], len(ytr))
    val_comp = fold_components(Xtr, ytr_s, Xva, spectrum)
    lp = derive_predictions(loso_comp, gtr)
    vp = derive_predictions(val_comp, np.zeros(len(yva), dtype=int))
    model = fit_checked(make_model(method), Xtr, ytr_s)
    params = save_model(model, method, out / "models" / f"m21_{method}",
                        {"n_train_windows": int(len(ytr)), "channels": list(md.channels(TABLE))})
    report = {"method": method, "info": MODEL_INFO[method], "criterion": selection_criterion(),
              "loso_11_people": {method: class_report(ytr, lp[method]), DEFAULT_MODEL: class_report(ytr, lp[DEFAULT_MODEL])},
              "validation_3_people": {method: class_report(yva, vp[method]), DEFAULT_MODEL: class_report(yva, vp[DEFAULT_MODEL])},
              "quota_batches": {"loso": "one held-out person", "validation": "all 45 windows"} if MODEL_INFO[method]["batch_only"] else None,
              "model": params, "environment": environment()}
    write_json(vdir / "metrics.json", report)
    with open(vdir / "validation_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window_id", "state", "predicted_state", "lr_current_state"])
        for k, t, p, b in zip(ids_va, yva_s, vp[method], vp[DEFAULT_MODEL]):
            w.writerow([k, t, CLASSES[p], CLASSES[b]])
    return {"method": method, "experimental": MODEL_INFO[method]["experimental"], "batch_only": MODEL_INFO[method]["batch_only"],
            "loso_pooled_f1": report["loso_11_people"][method]["f1"], "loso_pooled_acc": report["loso_11_people"][method]["acc"],
            "validation_f1": report["validation_3_people"][method]["f1"], "validation_acc": report["validation_3_people"][method]["acc"],
            "lr_current_loso_f1": report["loso_11_people"][DEFAULT_MODEL]["f1"],
            "lr_current_validation_f1": report["validation_3_people"][DEFAULT_MODEL]["f1"],
            "metrics": str(vdir / "metrics.json"), "model": str(out / "models" / f"m21_{method}" / "model.joblib")}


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


def main(argv=None) -> int:
    """Command line: ``python -m neuroart.m21_states research|stand --module-dir DIR --out DIR [--stand FILE]``."""
    p = argparse.ArgumentParser(prog="neuroart.m21_states")
    p.add_argument("command", choices=["research", "stand"])
    p.add_argument("--module-dir", type=Path, required=True, help="02_Analytics folder")
    p.add_argument("--out", type=Path, required=True, help="result folder outside the repository")
    p.add_argument("--stand", type=Path, help="stand export path, e.g. R/stand/states.json")
    p.add_argument("--jobs", type=int, default=N_JOBS, help="parallel processes")
    a = p.parse_args(argv)
    if a.command == "stand":
        if a.stand is None:
            p.error("stand needs --stand")
        export_stand_from_results(a.out.expanduser().resolve() / "results.json", a.module_dir.expanduser().resolve(), a.stand.expanduser().resolve())
        print(json.dumps({"stand": str(a.stand)}))
        return 0
    doc = research(a.module_dir.expanduser().resolve(), a.out.expanduser().resolve(),
                   a.stand.expanduser().resolve() if a.stand else None, a.jobs)
    print(json.dumps({"results": str(a.out / "results.json"), "seconds": doc["seconds"],
                      "decision": {k: v["recommended_for_single_windows"] for k, v in doc["decision"].items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    from neuroart.m21_states import main as _entry
    sys.exit(_entry())
