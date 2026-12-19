"""Spectral and spatial EEG features shared by the analytics tasks.

All quantities are computed inside a single 2 s window: a one-segment Welch
periodogram with a Hann window (as in the organizer ``common.features``),
relative band powers, trace-normalised shrunk covariances of band-passed
signals and their log-Euclidean tangent-space vectors. Trainable parts
(tangent references) live in :class:`StateFeatures`, so placing it inside a
scikit-learn pipeline keeps every fitted quantity within the training split.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.base import BaseEstimator, TransformerMixin

FS = 125
REL_BANDS = ((1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30.1), (30.1, 40.1))
TANGENT_BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def periodogram(x: np.ndarray):
    """Single-segment Hann periodogram on a 0.5 Hz grid along the last axis."""
    return welch(x, FS, nperseg=250)


def band_powers(x: np.ndarray, bands=REL_BANDS) -> np.ndarray:
    """Absolute band powers in uV^2 (PSD sum times 0.5 Hz), shape (..., channels, bands)."""
    f, p = periodogram(x)
    return np.stack([p[..., (f >= a) & (f < b)].sum(-1) * 0.5 for a, b in bands], -1)


def relative_features(x: np.ndarray) -> np.ndarray:
    """Log relative band powers per channel and log total 1-40 Hz power per channel."""
    bp = band_powers(x)
    tot = bp.sum(-1, keepdims=True)
    return np.concatenate([np.log(bp / tot).reshape(len(x), -1), np.log(tot[..., 0])], 1)


def relative_feature_names(channels) -> list[str]:
    """Names matching :func:`relative_features` columns."""
    names = [f"rel_{a:g}-{b:g}Hz_{c}" for c in channels for a, b in REL_BANDS]
    return names + [f"logtotal_{c}" for c in channels]


def bandpass(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Zero-phase 4th-order Butterworth band-pass inside each window."""
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def covariances(x: np.ndarray, shrink: float = 0.05) -> np.ndarray:
    """Trace-normalised covariance per window, shrunk toward identity."""
    out = []
    for w in x:
        c = np.cov(w)
        c = c / np.trace(c) * len(c)
        out.append((1 - shrink) * c + shrink * np.eye(len(c)))
    return np.stack(out)


def _matfun(c: np.ndarray, fn) -> np.ndarray:
    """Apply a scalar function to the eigenvalues of a symmetric matrix."""
    v, u = eigh(c)
    return (u * fn(v)) @ u.T


class LogEuclideanTangent:
    """Log-Euclidean mean reference and tangent-space vectors of SPD matrices."""

    def fit(self, covs: np.ndarray):
        """Estimate the reference from training matrices only."""
        ref = _matfun(np.mean([_matfun(c, np.log) for c in covs], 0), np.exp)
        self.isqrt_ = _matfun(ref, lambda v: v ** -0.5)
        if not np.isfinite(self.isqrt_).all():
            raise ValueError("non-finite tangent reference")
        return self

    def transform(self, covs: np.ndarray) -> np.ndarray:
        """Upper-triangle vectors of log(ref^-1/2 C ref^-1/2), off-diagonals scaled by sqrt(2)."""
        n = covs.shape[1]
        iu = np.triu_indices(n)
        w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
        out = np.stack([_matfun(self.isqrt_ @ c @ self.isqrt_, np.log)[iu] * w for c in covs])
        if not np.isfinite(out).all():
            raise ValueError("non-finite tangent vectors")
        return out


class StateFeatures(BaseEstimator, TransformerMixin):
    """Raw windows (n, channels, samples) to relative band powers plus filter-bank tangent vectors.

    ``kind`` selects "rel" (relative band powers only) or "rel_fbtan" (both).
    ``drop_channel`` removes one channel index before any computation, for
    channel-exclusion checks.
    """

    def __init__(self, kind: str = "rel_fbtan", shrink: float = 0.05, drop_channel: int | None = None):
        self.kind = kind
        self.shrink = shrink
        self.drop_channel = drop_channel

    def _select(self, X):
        """Apply the optional channel exclusion."""
        X = np.asarray(X, dtype=np.float64)
        if self.drop_channel is None:
            return X
        return np.delete(X, self.drop_channel, axis=1)

    def _covs(self, X):
        """Band-passed covariances for every tangent band."""
        return {k: covariances(bandpass(X, lo, hi), self.shrink) for k, (lo, hi) in TANGENT_BANDS.items()}

    def fit(self, X, y=None):
        """Fit tangent references on the training windows."""
        X = self._select(X)
        self.tangents_ = {}
        if self.kind == "rel_fbtan":
            for k, c in self._covs(X).items():
                self.tangents_[k] = LogEuclideanTangent().fit(c)
        return self

    def transform(self, X):
        """Feature matrix for windows."""
        X = self._select(X)
        parts = [relative_features(X)]
        if self.kind == "rel_fbtan":
            covs = self._covs(X)
            parts += [self.tangents_[k].transform(covs[k]) for k in TANGENT_BANDS]
        out = np.hstack(parts)
        if not np.isfinite(out).all():
            raise ValueError("non-finite features")
        return out

    def feature_names(self, channels) -> list[str]:
        """Column names of :meth:`transform` for the given channel list."""
        ch = list(channels)
        if self.drop_channel is not None:
            ch.pop(self.drop_channel)
        names = relative_feature_names(ch)
        if self.kind == "rel_fbtan":
            iu = np.triu_indices(len(ch))
            for k in TANGENT_BANDS:
                names += [f"tan_{k}_{ch[i]}-{ch[j]}" for i, j in zip(*iu)]
        return names


def index_windows(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Normalised beta/alpha index on ten non-overlapping 2 s windows of the first 20 s.

    Index = sum over channels of beta power [13, 30] Hz divided by the sum of
    alpha power [8, 13) Hz plus 1e-8 uV^2, normalised as
    clip((I - L) / max(H - L, 1e-8), 0, 1) with L, H from scale.json.
    """
    x = np.asarray(x, dtype=np.float64)[:, :2500]
    if x.shape != (10, 2500):
        raise ValueError(f"expected (10, 2500), got {x.shape}")
    w = x.reshape(10, 10, 250).transpose(1, 0, 2)
    f, p = welch(w, FS, nperseg=250)
    beta = p[..., (f >= 13) & (f <= 30)].sum((-1, -2)) * 0.5
    alpha = p[..., (f >= 8) & (f < 13)].sum((-1, -2)) * 0.5
    i = beta / (alpha + 1e-8)
    return np.clip((i - lo) / max(hi - lo, 1e-8), 0, 1)
