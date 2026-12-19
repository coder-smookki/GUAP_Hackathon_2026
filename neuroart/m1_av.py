"""Tasks 1.1 and 1.2: the "Прилив" video and sonification driven by alpha and beta power.

One reference computation per record (the jury formula from the module README)
feeds both the parameter tables and the renderers. Each band is scaled
linearly and positively over the whole 30 s of its own record, without
clipping. Alpha drives the wave amplitude of the main line (``width``, px) and
the chord level (``chord``); beta drives the line brightness (``contrast``,
grey level) and the 880 Hz harmonic (``brightness``). Decorative layers are
kept dimmer than the measured line and outside the marker zone.

Two computation paths give the same numbers. ``method="reference"`` (the
default, used for every submitted file) is the original code. ``method="fast"``
computes the band powers in blocks of 32 windows on a strided view, keeps only
the FFT bins 16:61 (8-30 Hz) and sums them in the same order, so the powers are
bitwise equal to the reference on the open records; the audio uses one
precomputed 4800-sample (0.2 s) period of the 110/165/220/880 Hz carriers and
frame-wise linear envelopes, which differs from the reference by less than
1e-11 and gave the same PCM16 samples on the three open art records. The
research helpers at the end (parity, speed, verify_outputs, research) only
read signals of the open splits and never write into competition outputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import periodogram

from . import media
from .data import FS, ModuleData
from .guard import FinalRun, code_version, environment, now_msk, write_json

METHODS = ("reference", "fast")
CHUNK = 32
WIN, STEP, CENTRE = 250, 5, 125
ALPHA, BETA = (8.0, 13.0), (13.0, 30.0)
W_RANGE = (24.0, 148.0)
C_RANGE = (80.0, 255.0)
CHORD_RANGE = (0.10, 0.50)
BRIGHT_RANGE = (0.02, 0.18)
CHORD_HZ = (110.0, 165.0, 220.0)
HARMONIC_HZ = 880.0
HEADROOM = 0.95
CY, WAVELENGTH = 216.0, 320.0
MEASURE_ROWS, MEASURE_COLS = (48, 392), (32, 672)
MARKER_BOX = (0, 64, 700, 760)
RING_CENTRE = (718.0, 330.0)
FILES = ("visual.mp4", "visual_params.csv", "audio.wav", "audio_params.csv", "neuroart.mp4")


def default_grid(n_samples: int, fs: int = FS) -> np.ndarray:
    """Frame times 0, 0.04, ... covering a signal of n_samples (750 points for 30 s)."""
    return np.arange(int(round(n_samples / fs * media.FPS))) / media.FPS


def _band_sums(f: np.ndarray, psd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Alpha [8,13) and beta [13,30] sums of PSD x 0.5, averaged over channels."""
    a = psd[..., (f >= ALPHA[0]) & (f < ALPHA[1])].sum(-1) * 0.5
    b = psd[..., (f >= BETA[0]) & (f <= BETA[1])].sum(-1) * 0.5
    return a.mean(-1), b.mean(-1)


def _windows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Window starts (step 5) and the stacked 250-sample segments, float64."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < WIN:
        raise ValueError(f"signal shape {x.shape} too short for 250-sample windows")
    starts = np.arange(0, x.shape[1] - WIN + 1, STEP)
    return starts, np.stack([x[:, s:s + WIN] for s in starts])


def check_method(method: str) -> str:
    """Return the method name or raise for an unknown one."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    return method


def band_bins(fs: int = FS) -> tuple[int, int, int]:
    """FFT bins (first alpha, first beta, end of beta) of the 250-sample window; (16, 26, 61) at 125 Hz.

    The fast path needs alpha and beta to be adjacent runs of interior bins, so
    that one slice holds both bands and the one-sided factor 2 applies to all
    of them.
    """
    f = np.fft.rfftfreq(WIN, 1 / fs)
    ia = np.flatnonzero((f >= ALPHA[0]) & (f < ALPHA[1]))
    ib = np.flatnonzero((f >= BETA[0]) & (f <= BETA[1]))
    if ia.size == 0 or ib.size == 0 or ia[-1] + 1 != ib[0] or ia[0] == 0 or ib[-1] >= WIN // 2:
        raise ValueError(f"bands do not form one interior run of bins at fs={fs}")
    if np.any(np.diff(ia) != 1) or np.any(np.diff(ib) != 1):
        raise ValueError("band bins are not contiguous")
    return int(ia[0]), int(ib[0]), int(ib[-1] + 1)


def _reference_powers(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Original path: all windows stacked, full one-sided PSD, boolean band masks."""
    starts, seg = _windows(x)
    win = np.hanning(WIN + 1)[:-1]
    seg = seg - seg.mean(-1, keepdims=True)
    psd = np.abs(np.fft.rfft(seg * win, axis=-1)) ** 2 / (fs * (win ** 2).sum())
    psd[..., 1:-1] *= 2
    a, b = _band_sums(np.fft.rfftfreq(WIN, 1 / fs), psd)
    return starts, a, b


def _blocked_powers(x: np.ndarray, fs: int, chunk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast path: the same arithmetic on blocks of ``chunk`` windows and only the 8-30 Hz bins.

    Windows come from a strided view, so the stacked copy of all windows is
    never made. Mean removal, the Hann window, the PSD scaling, the factor 2,
    the 0.5 Hz bin width and the channel mean are applied in the reference
    order. The band axis is moved to the front before summing, which repeats
    the sequential summation order that boolean-mask indexing gives in the
    reference, so the powers match it bit for bit on the open records.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < WIN:
        raise ValueError(f"signal shape {x.shape} too short for 250-sample windows")
    if chunk < 1:
        raise ValueError("chunk must be positive")
    lo, mid, hi = band_bins(fs)
    win = np.hanning(WIN + 1)[:-1]
    den = fs * (win ** 2).sum()
    view = np.lib.stride_tricks.sliding_window_view(x, WIN, axis=-1)[:, ::STEP].transpose(1, 0, 2)
    a, b = np.empty(len(view)), np.empty(len(view))
    for i in range(0, len(view), chunk):
        seg = view[i:i + chunk]
        seg = seg - seg.mean(-1, keepdims=True)
        spec = np.ascontiguousarray(np.moveaxis(np.fft.rfft(seg * win, axis=-1)[..., lo:hi], -1, 0))
        p = np.abs(spec) ** 2 / den
        p *= 2
        a[i:i + chunk] = (p[:mid - lo].sum(0) * 0.5).mean(-1)
        b[i:i + chunk] = (p[mid - lo:].sum(0) * 0.5).mean(-1)
    return np.arange(len(view)) * STEP, a, b


def window_powers(x: np.ndarray, fs: int = FS, method: str = "reference",
                  chunk: int = CHUNK) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Window starts and per-window alpha and beta power before interpolation."""
    if check_method(method) == "fast":
        return _blocked_powers(x, fs, chunk)
    return _reference_powers(x, fs)


def band_reference(x: np.ndarray, fs: int = FS, grid: np.ndarray | None = None,
                   method: str = "reference") -> tuple[np.ndarray, np.ndarray]:
    """Jury reference alpha and beta power on a time grid (README formula).

    Hann window of 250 samples, step 5, constant detrend, one-sided PSD density,
    band sums times 0.5 Hz, mean over channels, linear interpolation at window
    centres (start + 125 samples) with constant extension at both edges.
    ``method`` chooses the original or the blocked computation (see the module
    docstring); both give the same values.
    """
    starts, a, b = window_powers(x, fs, method)
    centres = (starts + CENTRE) / fs
    g = default_grid(np.shape(x)[1], fs) if grid is None else grid
    return np.interp(g, centres, a), np.interp(g, centres, b)


def independent_reference(x: np.ndarray, fs: int = FS, grid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Second implementation of the reference through scipy.signal.periodogram, used only for checks."""
    starts, seg = _windows(x)
    f, psd = periodogram(seg, fs=fs, window="hann", detrend="constant", scaling="density", axis=-1)
    a, b = _band_sums(f, psd)
    g = default_grid(x.shape[1], fs) if grid is None else grid
    return np.interp(g, (starts + CENTRE) / fs, a), np.interp(g, (starts + CENTRE) / fs, b)


def scale_positive(v: np.ndarray) -> np.ndarray:
    """Positive linear map of one record's band power onto [0, 1] by its own minimum and maximum."""
    v = np.asarray(v, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("band power not finite")
    lo, hi = float(v.min()), float(v.max())
    if hi - lo <= 1e-12 * max(1.0, abs(hi)):
        raise ValueError("zero range of band power; a linear map is undefined")
    return (v - lo) / (hi - lo)


def _lin(u: np.ndarray, rng: tuple[float, float]) -> np.ndarray:
    """Map [0, 1] onto a parameter range."""
    return rng[0] + (rng[1] - rng[0]) * u


def make_params(alpha: np.ndarray, beta: np.ndarray, grid: np.ndarray | None = None) -> dict:
    """The single parameter set used for the CSV tables, the video and the audio."""
    a, b = scale_positive(alpha), scale_positive(beta)
    n = a.size
    return {"time_s": np.arange(n) / media.FPS if grid is None else np.asarray(grid),
            "width": _lin(a, W_RANGE), "contrast": _lin(b, C_RANGE),
            "chord": _lin(a, CHORD_RANGE), "brightness": _lin(b, BRIGHT_RANGE),
            "alpha": np.asarray(alpha, float), "beta": np.asarray(beta, float)}


def write_param_csvs(rid: str, params: dict, folder: Path) -> None:
    """Write visual_params.csv and audio_params.csv with the template headers."""
    for name, cols in (("visual_params.csv", ("width", "contrast")), ("audio_params.csv", ("chord", "brightness"))):
        with open(folder / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["record_id", "time_s", *cols])
            for i, t in enumerate(params["time_s"]):
                w.writerow([rid, f"{t:.2f}", *(f"{params[c][i]:.6f}" for c in cols)])


def read_param_csv(path: Path) -> dict:
    """Read a parameter table back as arrays keyed by column name."""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {k: (np.array([r[k] for r in rows]) if k == "record_id" else np.array([float(r[k]) for r in rows])) for k in rows[0]}


def _font(size: int) -> ImageFont.FreeTypeFont:
    """DejaVu Sans shipped with matplotlib (has Cyrillic glyphs)."""
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)


class TideRenderer:
    """Frame generator for the "Прилив" scene.

    The measured main line is a pure sine of amplitude ``width`` around the
    centre row, white at grey level ``contrast``. Glow, the water body, three
    trailing echo crests and spray particles move with alpha (slow swell) and
    beta (particle speed and jitter) but stay below 45 % of the line level and
    are masked within 7 px of it.
    """

    def __init__(self, params: dict, markers: bool = True, caption: str | None = None,
                 ring: np.ndarray | None = None, seed: int = 7):
        self.p = params
        self.n = len(params["width"])
        self.markers = markers
        self.a = (np.asarray(params["width"]) - W_RANGE[0]) / (W_RANGE[1] - W_RANGE[0])
        self.b = (np.asarray(params["contrast"]) - C_RANGE[0]) / (C_RANGE[1] - C_RANGE[0])
        self.phase = np.cumsum(2 * np.pi * (0.10 + 0.22 * self.a) / media.FPS)
        self.x = np.arange(media.W, dtype=np.float64)
        rows = np.linspace(0, 1, media.H)[:, None]
        self.bg = (np.array([4.0, 8.0, 20.0]) * (1 - rows) + np.array([8.0, 24.0, 42.0]) * rows)[:, None, :] * np.ones((1, media.W, 1))
        rng = np.random.default_rng(seed)
        self.px = rng.uniform(0, media.W, 180)
        self.poff = np.concatenate([-rng.uniform(10, 70, 120), rng.uniform(12, 40, 60)])
        self.pph = rng.uniform(0, 2 * np.pi, 180)
        self.ring = None if ring is None else np.clip(np.asarray(ring, float), 0, 1)
        if self.ring is not None and self.ring.size != self.n:
            raise ValueError("ring series length differs from the number of frames")
        self.caption = None
        if caption:
            img = Image.new("L", (media.W, 40), 0)
            ImageDraw.Draw(img).text((24, 6), caption, fill=255, font=_font(22))
            self.caption = np.asarray(img, dtype=np.float64)[:, :, None] / 255.0

    def main_curve(self, i: int) -> np.ndarray:
        """Row position of the measured line for every column of frame i."""
        return CY + self.p["width"][i] * np.sin(2 * np.pi * self.x / WAVELENGTH + self.phase[i])

    @staticmethod
    def _curve(img, yc, colour, value, sigma, avoid=None, gap=7.0):
        """Max-composite an anti-aliased curve given by row positions yc."""
        slope = np.gradient(yc)
        k = int(np.ceil(np.abs(slope).max() / 2 + 3 * sigma)) + 1
        off = np.arange(-k, k + 1)[:, None]
        rows = np.round(yc)[None, :].astype(int) + off
        cols = np.broadcast_to(np.arange(yc.size), rows.shape)
        d = (rows - yc[None, :]) / np.sqrt(1 + slope[None, :] ** 2)
        val = value * np.exp(-0.5 * (d / sigma) ** 2)
        ok = (rows >= 0) & (rows < img.shape[0])
        if avoid is not None:
            ok &= np.abs(rows - avoid[None, :]) >= gap
        r, c, v = rows[ok], cols[ok], val[ok]
        img[r, c] = np.maximum(img[r, c], v[:, None] * np.asarray(colour)[None, :])

    def frame(self, i: int) -> np.ndarray:
        """Render frame i as uint8 RGB."""
        a, b, c = self.a[i], self.b[i], float(self.p["contrast"][i])
        img = self.bg * (0.85 + 0.35 * a)
        yc = self.main_curve(i)
        below = np.arange(media.H)[:, None] > yc[None, :]
        img = img + below[:, :, None] * (np.array([0.0, 14.0, 24.0]) * (0.7 + 0.3 * a))
        for k, (gain, lag) in enumerate(((0.38, 0.45), (0.28, 0.9), (0.20, 1.35)), start=1):
            ye = CY + 34.0 * k + self.p["width"][i] * 0.8 ** k * np.sin(2 * np.pi * self.x / WAVELENGTH + self.phase[i] - lag)
            self._curve(img, ye, (0.35, 0.85, 1.0), gain * c, 1.3, avoid=yc)
        self._curve(img, yc, (0.55, 0.9, 1.0), 0.22 * c, 5.0)
        t = i / media.FPS
        self.px = (self.px + 0.6 + 7.0 * b) % media.W
        cols = self.px.astype(int)
        jitter = (2.0 + 10.0 * b) * np.sin(self.pph + 2 * np.pi * (0.7 + 2.5 * b) * t)
        prow = np.round(yc[cols] + self.poff + jitter).astype(int)
        keep = (prow >= 1) & (prow < media.H - 1) & (np.abs(prow - yc[cols]) >= 7)
        pv = (0.25 + 0.17 * b) * c
        for dr in (0, 1):
            for dc in (0, 1):
                rr, cc = prow[keep] + dr, np.clip(cols[keep] + dc, 0, media.W - 1)
                img[rr, cc] = np.maximum(img[rr, cc], pv * np.array([1.0, 0.88, 0.7]))
        self._curve(img, yc, (1.0, 1.0, 1.0), c, 1.1)
        if self.ring is not None:
            self._ring(img, self.ring[i])
        if self.caption is not None:
            band = img[392:432]
            img[392:432] = band * (1 - self.caption) + np.array([226.0, 232.0, 242.0]) * self.caption
        r0, r1, c0, c1 = MARKER_BOX
        img[r0:r1, c0:c1] = self.bg[r0:r1, c0:c1]
        if self.markers and i in media.EVENT_FRAMES:
            x0, x1, y0, y1 = media.SQUARE
            img[y0:y1 + 1, x0:x1 + 1] = 255.0
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    def _ring(self, img, v):
        """Theta ring: radius and brightness follow a value in [0, 1]."""
        cx, cy = RING_CENTRE
        rad = 12.0 + 24.0 * v
        y0, y1, x0, x1 = int(cy - 46), int(cy + 46), int(cx - 44), int(min(cx + 46, media.W))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.abs(np.hypot(xx - cx, yy - cy) - rad)
        val = (60.0 + 150.0 * v) * np.exp(-0.5 * (d / 2.2) ** 2)
        img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], val[:, :, None] * np.array([1.0, 0.55, 0.85]))


def render_video(params: dict, path: str | Path, markers: bool = True, caption: str | None = None,
                 ring: np.ndarray | None = None) -> int:
    """Render and encode a video of len(params['width']) frames; returns the frame count."""
    r = TideRenderer(params, markers=markers, caption=caption, ring=ring)
    with media.H264Writer(path) as w:
        for i in range(r.n):
            w.write(r.frame(i))
    return r.n


def _chord_peak() -> float:
    """Peak of the raw 110/165/220 Hz sum over one 1/55 s period on a fine grid."""
    t = np.linspace(0.0, 1.0 / 55.0, 200000, endpoint=False)
    return float(np.abs(sum(np.sin(2 * np.pi * f * t) for f in CHORD_HZ)).max())


CHORD_PEAK = _chord_peak()


def chord_wave(t: np.ndarray) -> np.ndarray:
    """110/165/220 Hz chord normalised to unit peak."""
    return sum(np.sin(2 * np.pi * f * t) for f in CHORD_HZ) / CHORD_PEAK


def carrier_period(freqs=(*CHORD_HZ, HARMONIC_HZ), sr: int = media.SR, fps: int = media.FPS) -> int:
    """Smallest sample count holding whole cycles of every carrier and whole frames (4800 at 24 kHz, 25 fps)."""
    if sr % fps:
        raise ValueError("sample rate is not a whole number of samples per frame")
    n = sr // fps
    for f in freqs:
        if f <= 0 or f != int(f):
            raise ValueError(f"carrier {f} Hz is not a positive whole number")
        n = math.lcm(n, sr // math.gcd(sr, int(f)))
    return n


def frame_envelope(v, spf: int) -> np.ndarray:
    """Per-sample linear envelope of frame values, shape (frames, spf).

    Sample j of frame k is v[k] + (v[k+1] - v[k]) * j / spf; the last frame
    holds v[-1], which equals the constant right edge of ``np.interp``.
    """
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or v.size == 0:
        raise ValueError("envelope needs a non-empty 1-D series")
    ext = np.append(v, v[-1])
    return ext[:-1, None] + np.diff(ext)[:, None] * (np.arange(spf) / spf)


def _mix_reference(params: dict) -> np.ndarray:
    """Original mix: np.interp envelopes times carriers evaluated at every sample time."""
    nf = len(params["chord"])
    n = int(round(nf * media.SR / media.FPS))
    t = np.arange(n) / media.SR
    ft = np.arange(nf) / media.FPS
    env_c = np.interp(t, ft, params["chord"])
    env_b = np.interp(t, ft, params["brightness"])
    chord = chord_wave(t)
    return env_c * chord + env_b * np.sin(2 * np.pi * HARMONIC_HZ * t)


def _mix_periodic(params: dict) -> np.ndarray:
    """Fast mix: one carrier period reused for every 5-frame block, frame-wise envelopes."""
    nf = len(params["chord"])
    spf = media.SR // media.FPS
    per = carrier_period()
    k = per // spf
    blocks = -(-nf // k)
    t = np.arange(per) / media.SR
    chord = chord_wave(t).reshape(k, spf)
    harm = np.sin(2 * np.pi * HARMONIC_HZ * t).reshape(k, spf)
    out = np.zeros(nf * spf)
    for name, carrier in (("chord", chord), ("brightness", harm)):
        v = np.pad(np.asarray(params[name], dtype=np.float64), (0, blocks * k - nf), mode="edge")
        out += (frame_envelope(v, spf).reshape(blocks, k, spf) * carrier).ravel()[:nf * spf]
    return out


def synth_audio(params: dict, markers: bool = True, method: str = "reference") -> np.ndarray:
    """Mono 24 kHz audio: chord level from ``chord``, 880 Hz amplitude from ``brightness``, optional marker tones.

    ``method="fast"`` uses the periodic carriers of :func:`_mix_periodic`.
    """
    y = _mix_periodic(params) if check_method(method) == "fast" else _mix_reference(params)
    n = y.size
    if markers:
        tn = media.tone()
        for e in media.EVENT_TIMES:
            s = int(round(e * media.SR))
            if s + tn.size <= n:
                y[s:s + tn.size] += tn
    peak = float(np.abs(y).max())
    if not np.isfinite(y).all() or peak > HEADROOM:
        raise ValueError(f"audio peak {peak:.3f} exceeds headroom {HEADROOM}")
    return y


def measure_audio_levels(x: np.ndarray, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Chord and 880 Hz amplitudes estimated from the audio at every frame time (2048-sample Hann projection)."""
    n = 2048
    w = np.hanning(n)
    t = np.arange(n) / media.SR
    basis = {f: np.exp(-2j * np.pi * f * t) * w for f in (*CHORD_HZ, HARMONIC_HZ)}
    pad = np.pad(x, (n // 2, n // 2))
    chord, harm = np.empty(n_frames), np.empty(n_frames)
    for k in range(n_frames):
        s = int(round(k * media.SR / media.FPS))
        seg = pad[s:s + n]
        amp = {f: 2 * abs(seg @ v) / w.sum() for f, v in basis.items()}
        chord[k] = sum(amp[f] for f in CHORD_HZ) / 3 * CHORD_PEAK
        harm[k] = amp[HARMONIC_HZ]
    return chord, harm


def _r(u, v) -> float:
    """Pearson correlation."""
    return float(np.corrcoef(np.asarray(u, float), np.asarray(v, float))[0, 1])


def build_record(rid: str, x: np.ndarray, folder: Path, check_dir: Path, method: str = "reference") -> dict:
    """Write the five deliverables of one record and keep the reference for later checks.

    ``method`` selects the band-power and audio path; the independent
    scipy reference used by the checks is always computed.
    """
    folder.mkdir(parents=True, exist_ok=True)
    check_dir.mkdir(parents=True, exist_ok=True)
    alpha, beta = band_reference(x, method=method)
    ia, ib = independent_reference(x)
    params = make_params(alpha, beta)
    np.savez(check_dir / "reference.npz", alpha=alpha, beta=beta, alpha_independent=ia, beta_independent=ib,
             time_s=params["time_s"])
    write_param_csvs(rid, params, folder)
    nframes = render_video(params, folder / "visual.mp4", markers=True)
    wav = media.write_wav(folder / "audio.wav", synth_audio(params, markers=True, method=method))
    media.mux_aac(folder / "visual.mp4", folder / "audio.wav", folder / "neuroart.mp4")
    return {"frames_rendered": nframes, "wav": wav, "method": method}


def check_record(rid: str, folder: Path, check_dir: Path) -> dict:
    """Checks that use only the written files and the saved reference arrays."""
    ref = np.load(check_dir / "reference.npz")
    vis = read_param_csv(folder / "visual_params.csv")
    aud = read_param_csv(folder / "audio_params.csv")
    ia, ib = ref["alpha_independent"], ref["beta_independent"]
    grid_ok = bool(len(vis["time_s"]) == 750 and np.allclose(vis["time_s"], np.arange(750) * 0.04, atol=1e-6))
    r11 = {"width_alpha": _r(vis["width"], ia), "contrast_beta": _r(vis["contrast"], ib)}
    r12 = {"chord_alpha": _r(aud["chord"], ia), "brightness_beta": _r(aud["brightness"], ib)}
    amp, lum = [], []
    for fr in media.iter_gray_frames(folder / "visual.mp4"):
        a, l_ = media.measure_line(fr, MEASURE_ROWS, MEASURE_COLS)
        amp.append(a)
        lum.append(l_)
    amp, lum = np.array(amp), np.array(lum)
    pix = {"frames_decoded": int(amp.size),
           "r_width_pixels": _r(vis["width"], amp) if amp.size == vis["width"].size else None,
           "r_contrast_pixels": _r(vis["contrast"], lum) if lum.size == vis["contrast"].size else None,
           "width_mae_px": float(np.mean(np.abs(amp - vis["width"]))) if amp.size == vis["width"].size else None}
    x, info = media.read_wav(folder / "audio.wav")
    mc, mh = measure_audio_levels(x, len(aud["chord"]))
    audio = {**info, "peak": float(np.abs(x).max()), "clipped": bool(info["int_peak"] >= 32767),
             "r_chord_measured": _r(aud["chord"], mc), "r_brightness_measured": _r(aud["brightness"], mh)}
    sync = media.sync_report(folder / "neuroart.mp4", folder / "audio.wav", folder / "visual.mp4")
    streams = {k: media.stream_info(folder / k) for k in ("visual.mp4", "neuroart.mp4")}
    _figures(rid, folder, check_dir, ref, vis, aud, amp, lum, x)
    np.savez(check_dir / "pixel_audio_measurements.npz", amp=amp, lum=lum, chord=mc, harmonic=mh)
    return {"record_id": rid, "grid_ok": grid_ok, "r_11": r11, "r_12": r12,
            "mean_r_11": float(np.mean(list(r11.values()))), "mean_r_12": float(np.mean(list(r12.values()))),
            "pixels": pix, "audio": audio, "sync": sync, "streams": streams}


def _figures(rid, folder, check_dir, ref, vis, aud, amp, lum, x):
    """Spectrogram and the report figure (frames plus power dynamics on one time axis)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.specgram(x, NFFT=2048, Fs=media.SR, noverlap=1536, cmap="magma", vmin=-120)
    ax.set_ylim(0, 2000)
    for e in media.EVENT_TIMES:
        ax.axvline(e, color="w", lw=0.6, ls="--")
    ax.set_xlabel("время, с")
    ax.set_ylabel("частота, Гц")
    ax.set_title(f"{rid}: спектрограмма audio.wav (метки 1800 Гц на 4, 15, 26 с)")
    fig.tight_layout()
    fig.savefig(check_dir / "spectrogram.png", dpi=110)
    plt.close(fig)
    t = vis["time_s"]
    picks = [int(np.argmin(vis["width"])), int(np.argsort(vis["width"])[len(t) // 2]), int(np.argmax(vis["width"]))]
    frames = {}
    for i, fr in enumerate(media.iter_gray_frames(folder / "visual.mp4")):
        if i in picks:
            frames[i] = fr
    fig = plt.figure(figsize=(11, 6.2))
    for j, i in enumerate(picks):
        axf = fig.add_subplot(2, 3, j + 1)
        axf.imshow(frames.get(i, np.zeros((media.H, media.W))), cmap="gray", vmin=0, vmax=255)
        axf.set_title(f"t = {t[i]:.2f} с, width {vis['width'][i]:.0f} px")
        axf.axis("off")
    axs = fig.add_subplot(2, 1, 2)
    nz = lambda v: (v - v.min()) / (v.max() - v.min())
    axs.plot(t, nz(ref["alpha"]), color="tab:blue", lw=1.2, label="альфа (эталон)")
    axs.plot(t, nz(amp), color="tab:blue", lw=0.8, ls="--", label="ширина по пикселям")
    axs.plot(t, nz(ref["beta"]) + 1.1, color="tab:orange", lw=1.2, label="бета (эталон)")
    axs.plot(t, nz(lum) + 1.1, color="tab:orange", lw=0.8, ls="--", label="яркость линии по пикселям")
    for i in picks:
        axs.axvline(t[i], color="0.5", lw=0.5)
    axs.set_xlabel("время, с")
    axs.set_yticks([])
    axs.legend(loc="upper right", fontsize=8, ncol=2)
    fig.suptitle(f"{rid}: кадры ролика и динамика мощности ритмов на общей шкале времени")
    fig.tight_layout()
    fig.savefig(check_dir / "figure1.png", dpi=110)
    plt.close(fig)


def summarise(checks: list[dict]) -> dict:
    """Task-level r and D as the jury defines them, plus the worst sync and pixel values."""
    m11 = [c["mean_r_11"] for c in checks]
    m12 = [c["mean_r_12"] for c in checks]
    syncs = [c["sync"]["max_abs_ms_all"] for c in checks]
    return {"records": [c["record_id"] for c in checks],
            "r_11": float(np.mean(m11)), "D_11": float(np.mean(np.array(m11) >= 0.5)),
            "r_12": float(np.mean(m12)), "D_12": float(np.mean(np.array(m12) >= 0.5)),
            "max_abs_dt_ms_with_editlist": max(c["sync"]["with_editlist"]["max_abs_ms"] for c in checks),
            "max_abs_dt_ms_ignore_editlist": max(c["sync"]["ignore_editlist"]["max_abs_ms"] for c in checks),
            "max_abs_dt_ms_wav_vs_visual": max(c["sync"]["wav_vs_visual"]["max_abs_ms"] for c in checks),
            "max_abs_dt_ms_all": None if None in syncs else max(syncs),
            "min_pixel_r": min(min(c["pixels"]["r_width_pixels"], c["pixels"]["r_contrast_pixels"]) for c in checks),
            "max_wav_peak": max(c["audio"]["peak"] for c in checks),
            "ffmpeg": media.ffmpeg_version(),
            "sync_provisional": any(c["sync"]["provisional"] for c in checks)}


def validate(module_dir: Path, out: Path, method: str = "reference") -> dict:
    """Build and check demo, train and validation records under <out>/validation/m1.

    ``method`` is "reference" (default, the submitted path) or "fast".
    """
    check_method(method)
    t0 = time.time()
    md = ModuleData(module_dir)
    root = Path(out) / "validation" / "m1"
    checks = []
    for split in ("demo", "train", "validation"):
        for row in md.split_rows("art", split):
            rid = row["record_id"]
            info = build_record(rid, md.load("art", rid), root / rid, root / "checks" / rid, method)
            c = check_record(rid, root / rid, root / "checks" / rid)
            c["split"], c["build"] = split, info
            checks.append(c)
    result = {"mode": "validation", "method": method, "summary": summarise(checks), "records": checks,
              "seconds": round(time.time() - t0, 1)}
    write_json(root / "metrics.json", result)
    return result["summary"] | {"seconds": result["seconds"]}


def final(module_dir: Path, out: Path) -> dict:
    """Single guarded build of the test deliverables; checks afterwards use only written files and saved references."""
    md = ModuleData(module_dir)
    out = Path(out)
    rids = sorted(md.test_ids("art"))
    sub = out / "submission"
    outputs = [sub / rid / f for rid in rids for f in FILES]
    builds = {}
    with FinalRun(out, "m1", [md], outputs):
        for rid in rids:
            builds[rid] = build_record(rid, md.load("art", rid), sub / rid, out / "reports" / "m1" / rid)
    checks = [check_record(rid, sub / rid, out / "reports" / "m1" / rid) for rid in rids]
    result = {"mode": "final", "summary": summarise(checks), "records": checks, "builds": builds}
    write_json(out / "reports" / "m1" / "final_checks.json", result)
    return result["summary"]


VARIATION_PAD = ((1, 1.0), (2, 0.32), (3, 0.12))
VARIATION_BELL = ((880.0, 1.0), (1320.0, 0.42), (1760.0, 0.2), (2640.0, 0.07))
VARIATION_CRITERION = ("Variation accepted if its RMS and its EBU R128 integrated loudness (FFmpeg ebur128) are within "
                       "0.5 dB / 0.5 LU of the original mix without marker tones, its peak stays below the 0.95 headroom "
                       "(no PCM16 clipping), and the chord and 880 Hz levels measured from it correlate with the "
                       "control curves at r >= 0.99.")


def variation_voices(params: dict) -> dict:
    """Listening variation with the same control curves: organ-like pad for alpha, glass bell for beta.

    The pad keeps the 110/165/220 Hz chord and adds its 2nd and 3rd harmonics
    (none reaches 880 Hz); the bell sounds 880 Hz with 1320, 1760 and 2640 Hz
    partials. Each timbre is normalised to unit peak and multiplied by the same
    per-sample envelopes as the original mix (``chord`` and ``brightness``), so
    loudness follows alpha and beta exactly as in the competition track.
    """
    nf = len(params["chord"])
    spf = media.SR // media.FPS
    t = np.arange(nf * spf) / media.SR
    pad = sum(w * np.sin(2 * np.pi * f * k * t + 0.7 * k) for f in CHORD_HZ for k, w in VARIATION_PAD)
    bell = sum(w * np.sin(2 * np.pi * f * t + 1.3 * i) for i, (f, w) in enumerate(VARIATION_BELL))
    one = np.linspace(0.0, 1.0 / 55.0, 200000, endpoint=False)
    pad_peak = float(np.abs(sum(w * np.sin(2 * np.pi * f * k * one + 0.7 * k) for f in CHORD_HZ for k, w in VARIATION_PAD)).max())
    bell_one = np.linspace(0.0, 1.0 / 440.0, 20000, endpoint=False)
    bell_peak = float(np.abs(sum(w * np.sin(2 * np.pi * f * bell_one + 1.3 * i) for i, (f, w) in enumerate(VARIATION_BELL))).max())
    return {"alpha": frame_envelope(params["chord"], spf).ravel() * pad / pad_peak,
            "beta": frame_envelope(params["brightness"], spf).ravel() * bell / bell_peak}


def _rms(y: np.ndarray) -> float:
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(y))))


def write_variation(params: dict, folder: Path, rid: str) -> dict:
    """Write variation.wav, its alpha and beta stems and the original mix without markers, loudness-matched by RMS.

    One gain brings the variation to the RMS of the original mix (reference
    method, no marker tones); the stems use the same gain, so they sum to the
    variation. Nothing outside ``folder`` is written.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    orig = synth_audio(params, markers=False)
    v = variation_voices(params)
    gain = _rms(orig) / _rms(v["alpha"] + v["beta"])
    stems = {k: gain * y for k, y in v.items()}
    mix = stems["alpha"] + stems["beta"]
    files = {"variation": folder / "variation.wav", "alpha": folder / "variation_alpha.wav",
             "beta": folder / "variation_beta.wav", "original": folder / "original_nomarkers.wav"}
    for key, y in (("variation", mix), ("alpha", stems["alpha"]), ("beta", stems["beta"]), ("original", orig)):
        if float(np.abs(y).max()) > HEADROOM:
            raise ValueError(f"{key} peak exceeds headroom {HEADROOM}")
        media.write_wav(files[key], y)
    lufs = {k: media.integrated_loudness(files[k])["lufs"] for k in ("variation", "original")}
    nf = len(params["chord"])
    xv, _ = media.read_wav(files["variation"])
    mc, mh = measure_audio_levels(xv, nf)
    out = {"record_id": rid, "criterion": VARIATION_CRITERION, "gain": gain,
           "rms": {"variation": _rms(mix), "original": _rms(orig)},
           "delta_rms_db": round(20 * math.log10(_rms(mix) / _rms(orig)), 4),
           "lufs": lufs, "delta_lufs": None if None in lufs.values() else round(lufs["variation"] - lufs["original"], 2),
           "peak": round(float(np.abs(mix).max()), 4), "peak_original": round(float(np.abs(orig).max()), 4),
           "r_chord": _r(params["chord"], mc), "r_brightness": _r(params["brightness"], mh),
           "design": {"alpha": "110/165/220 Hz with harmonics 2 and 3 (weights 1, 0.32, 0.12)",
                      "beta": "880 Hz with 1320, 1760, 2640 Hz partials (weights 1, 0.42, 0.2, 0.07)",
                      "envelopes": "same chord and brightness curves as the competition mix"},
           "files": {k: str(p) for k, p in files.items()}}
    out["accepted"] = bool(abs(out["delta_rms_db"]) <= 0.5 and out["delta_lufs"] is not None and abs(out["delta_lufs"]) <= 0.5
                           and out["peak"] < HEADROOM and min(out["r_chord"], out["r_brightness"]) >= 0.99)
    return out

STAGES = ("load", "powers", "params", "audio")


def pipeline(md: ModuleData, rid: str, method: str = "reference",
             stages: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The timed path of one record: load the NPZ, band powers, parameters and the 30 s mix without markers.

    When ``stages`` is a dict, the duration of each stage in ms is appended to
    ``stages[name]`` for the names in :data:`STAGES`.
    """
    t = [time.perf_counter()]
    x = md.load("art", rid)
    t.append(time.perf_counter())
    alpha, beta = band_reference(x, method=method)
    t.append(time.perf_counter())
    params = make_params(alpha, beta)
    t.append(time.perf_counter())
    y = synth_audio(params, markers=False, method=method)
    t.append(time.perf_counter())
    if stages is not None:
        for name, a, b in zip(STAGES, t[:-1], t[1:]):
            stages.setdefault(name, []).append((b - a) * 1e3)
    return alpha, beta, y


def _pcm16(y: np.ndarray) -> np.ndarray:
    """Integer samples exactly as :func:`media.write_wav` stores them."""
    return np.round(np.asarray(y, dtype=np.float64) * 32767).astype("<i2")


def parity(md: ModuleData, rids) -> dict:
    """Reference against fast path per record: powers, parameters, float audio and every PCM16 sample.

    Warnings are recorded inside this call only (nothing is silenced); any
    RuntimeWarning or non-finite value is reported per record.
    """
    rows = []
    for rid in rids:
        x = md.load("art", rid)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ra, rb = band_reference(x)
            fa, fb = band_reference(x, method="fast")
            pr, pf = make_params(ra, rb), make_params(fa, fb)
            row = {"record_id": rid, "windows": int(window_powers(x)[0].size),
                   "power_bitwise_equal": bool(np.array_equal(ra, fa) and np.array_equal(rb, fb)),
                   "max_power_diff": float(max(np.abs(ra - fa).max(), np.abs(rb - fb).max())),
                   "max_rel_power_diff": float(max(np.abs(ra - fa).max() / np.abs(ra).max(),
                                                   np.abs(rb - fb).max() / np.abs(rb).max())),
                   "max_param_diff": float(max(np.abs(pr[k] - pf[k]).max() for k in ("width", "contrast", "chord", "brightness")))}
            for mk in (False, True):
                yr, yf = synth_audio(pr, markers=mk), synth_audio(pf, markers=mk, method="fast")
                key = "markers" if mk else "no_markers"
                row[key] = {"samples": int(yr.size), "max_abs_diff": float(np.abs(yr - yf).max()),
                            "pcm16_diffs": int(np.count_nonzero(_pcm16(yr) != _pcm16(yf))),
                            "finite": bool(np.isfinite(yf).all()), "peak": float(np.abs(yf).max())}
        row["runtime_warnings"] = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
        rows.append(row)
    keys = ("no_markers", "markers")
    return {"records": rows,
            "pcm16_diffs": int(sum(r[k]["pcm16_diffs"] for r in rows for k in keys)),
            "samples": int(sum(r[k]["samples"] for r in rows for k in keys)),
            "samples_per_mode": {k: int(sum(r[k]["samples"] for r in rows)) for k in keys},
            "max_power_diff": float(max(r["max_power_diff"] for r in rows)),
            "power_bitwise_equal": bool(all(r["power_bitwise_equal"] for r in rows)),
            "max_audio_diff": float(max(r[k]["max_abs_diff"] for r in rows for k in keys)),
            "runtime_warnings": int(sum(len(r["runtime_warnings"]) for r in rows))}


def _stats(ms) -> dict:
    """Median, p95 (linear percentile) and count of timings in ms."""
    ms = np.asarray(ms, dtype=np.float64)
    return {"median_ms": round(float(np.median(ms)), 3), "p95_ms": round(float(np.percentile(ms, 95)), 3),
            "n": int(ms.size), "runs_ms": [round(float(v), 3) for v in ms]}


def speed(md: ModuleData, rid: str, pairs: int = 40, warmup: int = 2) -> dict:
    """Alternating paired timings of both methods after warm-up: the whole timed path and the band powers alone."""
    x = md.load("art", rid)
    for _ in range(warmup):
        for m in METHODS:
            pipeline(md, rid, m)
    total = {m: [] for m in METHODS}
    power = {m: [] for m in METHODS}
    stages = {m: {} for m in METHODS}
    for i in range(pairs):
        for m in (METHODS if i % 2 == 0 else METHODS[::-1]):
            t = time.perf_counter()
            pipeline(md, rid, m, stages[m])
            total[m].append((time.perf_counter() - t) * 1e3)
    for i in range(pairs):
        for m in (METHODS if i % 2 == 0 else METHODS[::-1]):
            t = time.perf_counter()
            band_reference(x, method=m)
            power[m].append((time.perf_counter() - t) * 1e3)
    return {"total": {m: _stats(v) for m, v in total.items()}, "power": {m: _stats(v) for m, v in power.items()},
            "stages": {m: {k: _stats(v) for k, v in st.items()} for m, st in stages.items()}}


def peak_memory(module_dir: Path, rid: str, method: str, runs: int = 3) -> dict:
    """Peak resident memory (MiB) of fresh processes that import this module and run :func:`pipeline` once."""
    code = ("import resource, sys\nfrom pathlib import Path\nfrom neuroart import m1_av\nfrom neuroart.data import ModuleData\n"
            "m1_av.pipeline(ModuleData(Path(sys.argv[1])), sys.argv[2], sys.argv[3])\n"
            "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)")
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent.parent), PYTHONDONTWRITEBYTECODE="1")
    vals = []
    for _ in range(runs):
        out = subprocess.run([sys.executable, "-c", code, str(module_dir), rid, check_method(method)],
                             capture_output=True, text=True, check=True, env=env)
        v = int(out.stdout.split()[-1])
        vals.append(v / 2 ** 20 if sys.platform == "darwin" else v / 1024)
    return {"peak_mib": round(float(np.median(vals)), 1), "runs_mib": [round(v, 1) for v in vals], "n": runs}


def device() -> dict:
    """Machine description and load average for the timing records."""
    cpu = platform.processor()
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or cpu
    except OSError:
        pass
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu": cpu, "cores": os.cpu_count(),
            "load_average": [round(v, 2) for v in os.getloadavg()]}


def _header(path: Path) -> list[str]:
    """First CSV row."""
    with open(path, encoding="utf-8-sig") as f:
        return next(csv.reader(f))


def verify_outputs(folder: Path, reference: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Checks of one delivered record folder that read only its five files.

    Tables (rows, grid, headers), decoded frames of visual.mp4 against the
    table (amplitude and line brightness), audio.wav and the AAC track of
    neuroart.mp4 against the table (chord and 880 Hz levels), clipping, and
    flash/tone synchronisation with and without the MP4 edit list. With
    ``reference`` = (alpha, beta) the tables are also correlated with the source.
    """
    folder = Path(folder)
    vis = read_param_csv(folder / "visual_params.csv")
    aud = read_param_csv(folder / "audio_params.csv")
    n = len(vis["time_s"])
    out = {"record_id": str(vis["record_id"][0]),
           "tables": {"rows": int(n), "grid_ok": bool(n == 750 and np.allclose(vis["time_s"], np.arange(750) * 0.04, atol=1e-6)),
                      "headers": {"visual": _header(folder / "visual_params.csv"), "audio": _header(folder / "audio_params.csv")},
                      "ranges": {k: [float(d[k].min()), float(d[k].max())] for d, ks in ((vis, ("width", "contrast")), (aud, ("chord", "brightness"))) for k in ks}}}
    if reference is not None:
        ia, ib = reference
        r11 = {"width_alpha": _r(vis["width"], ia), "contrast_beta": _r(vis["contrast"], ib)}
        r12 = {"chord_alpha": _r(aud["chord"], ia), "brightness_beta": _r(aud["brightness"], ib)}
        out["source"] = {"r_11": r11, "r_12": r12, "mean_r_11": float(np.mean(list(r11.values()))),
                         "mean_r_12": float(np.mean(list(r12.values())))}
    amp, lum = [], []
    for fr in media.iter_gray_frames(folder / "visual.mp4"):
        a, l_ = media.measure_line(fr, MEASURE_ROWS, MEASURE_COLS)
        amp.append(a)
        lum.append(l_)
    amp, lum = np.array(amp), np.array(lum)
    same = amp.size == n
    out["frames"] = {"decoded": int(amp.size), "r_width_pixels": _r(vis["width"], amp) if same else None,
                     "r_contrast_pixels": _r(vis["contrast"], lum) if same else None,
                     "width_mae_px": float(np.mean(np.abs(amp - vis["width"]))) if same else None}
    x, info = media.read_wav(folder / "audio.wav")
    raw = np.round(x * 32767)
    mc, mh = measure_audio_levels(x, n)
    out["wav"] = {**info, "peak": float(np.abs(x).max()), "clipped_samples": int(np.count_nonzero(np.abs(raw) >= 32767)),
                  "r_chord": _r(aud["chord"], mc), "r_brightness": _r(aud["brightness"], mh)}
    y, t0 = media.decode_audio(folder / "neuroart.mp4")
    ya = media.align_to_zero(y, t0, x.size)
    ac, ah = measure_audio_levels(ya, n)
    out["aac"] = {"first_pts": t0, "samples": int(y.size), "peak": float(np.abs(y).max()),
                  "overrange_samples": int(np.count_nonzero(np.abs(y) >= 1.0)),
                  "r_chord": _r(aud["chord"], ac), "r_brightness": _r(aud["brightness"], ah)}
    out["sync"] = media.sync_report(folder / "neuroart.mp4", folder / "audio.wav", folder / "visual.mp4")
    out["streams"] = {k: media.stream_info(folder / k) for k in ("visual.mp4", "neuroart.mp4")}
    out["series"] = {"time_s": vis["time_s"], "width": vis["width"], "width_px": amp, "contrast": vis["contrast"],
                     "contrast_px": lum, "chord": aud["chord"], "chord_wav": mc, "chord_aac": ac,
                     "brightness": aud["brightness"], "brightness_wav": mh, "brightness_aac": ah}
    if reference is not None:
        out["series"].update(alpha=reference[0], beta=reference[1])
    return out


def competitor_record(theirs: Path, ours: Path) -> dict:
    """Another team's delivered record against our table of the same record, decoded only with FFmpeg.

    Our tables are positive linear maps of the jury reference (r = 1.000), so
    r with our columns equals r with the reference power. Synchronisation is
    measured on their MP4/WAV with the same flash crop and 1800 Hz matched filter.
    """
    theirs, ours = Path(theirs), Path(ours)
    tv, ta = read_param_csv(theirs / "visual_params.csv"), read_param_csv(theirs / "audio_params.csv")
    ov, oa = read_param_csv(ours / "visual_params.csv"), read_param_csv(ours / "audio_params.csv")
    r11 = {"width_alpha": _r(tv["width"], ov["width"]), "contrast_beta": _r(tv["contrast"], ov["contrast"])}
    r12 = {"chord_alpha": _r(ta["chord"], oa["chord"]), "brightness_beta": _r(ta["brightness"], oa["brightness"])}
    x, info = media.read_wav(theirs / "audio.wav")
    sync = media.sync_report(theirs / "neuroart.mp4", theirs / "audio.wav", theirs / "visual.mp4")
    return {"record_id": str(tv["record_id"][0]), "rows": int(len(tv["time_s"])), "r_11": r11, "r_12": r12,
            "mean_r_11": float(np.mean(list(r11.values()))), "mean_r_12": float(np.mean(list(r12.values()))),
            "wav": {**info, "peak": float(np.abs(x).max()),
                    "clipped_samples": int(np.count_nonzero(np.abs(np.round(x * 32767)) >= 32767))},
            "streams": {k: media.stream_info(theirs / k) for k in ("visual.mp4", "neuroart.mp4")},
            "sync": {k: sync[k] for k in ("with_editlist", "ignore_editlist", "wav_vs_visual", "edit_lists")}}


def compare_builds(reference_root: Path, other_root: Path) -> dict:
    """File-by-file comparison of two validation builds (<root>/validation/m1/<record>/), e.g. reference vs fast.

    Equal SHA256 means byte-identical deliverables; for WAV files the number of
    differing PCM16 samples is also counted.
    """
    rows = []
    for folder in _record_dirs(Path(reference_root) / "validation" / "m1"):
        twin = Path(other_root) / "validation" / "m1" / folder.name
        row = {"record_id": folder.name, "files": {f: (twin / f).exists() and _sha(folder / f) == _sha(twin / f) for f in FILES}}
        if (twin / "audio.wav").exists():
            a, _ = media.read_wav(folder / "audio.wav")
            b, _ = media.read_wav(twin / "audio.wav")
            row["wav_pcm16_diffs"] = int(np.count_nonzero(_pcm16(a) != _pcm16(b))) if a.size == b.size else None
        rows.append(row)
    return {"records": rows, "identical_files": int(sum(sum(r["files"].values()) for r in rows)),
            "files": int(sum(len(r["files"]) for r in rows))}

CRITERION = ("Fast path accepted if, on every open art record (demo, train, validation): the alpha and beta powers "
             "differ from the reference by at most 1e-12 relative, every PCM16 sample is equal with and without "
             "marker tones, all values are finite and no RuntimeWarning occurs; and the paired median time of the "
             "timed path (NPZ load, powers, parameters, 30 s mix without markers) is lower than the reference. "
             "The reference stays the default for every submitted file.")


def _sha(path: Path) -> str:
    """SHA256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _record_dirs(root: Path) -> list[Path]:
    """Record folders (those holding visual_params.csv) directly under root, sorted."""
    return sorted(p for p in Path(root).iterdir() if (p / "visual_params.csv").exists()) if Path(root).exists() else []


def _corr_row(v: dict, split: str) -> dict:
    """Compact per-record view of :func:`verify_outputs` for the stand."""
    src = v.get("source")
    return {"record_id": v["record_id"], "split": split,
            "r_11_table": src["mean_r_11"] if src else None, "r_12_table": src["mean_r_12"] if src else None,
            "r_width_px": v["frames"]["r_width_pixels"], "r_contrast_px": v["frames"]["r_contrast_pixels"],
            "width_mae_px": v["frames"]["width_mae_px"],
            "r_chord_wav": v["wav"]["r_chord"], "r_brightness_wav": v["wav"]["r_brightness"],
            "r_chord_aac": v["aac"]["r_chord"], "r_brightness_aac": v["aac"]["r_brightness"],
            "wav_peak": v["wav"]["peak"], "clipped_samples": v["wav"]["clipped_samples"],
            "dt_ms": v["sync"]["with_editlist"]["dt_ms"], "dt_ms_no_editlist": v["sync"]["ignore_editlist"]["dt_ms"],
            "dt_ms_wav_vs_video": v["sync"]["wav_vs_visual"]["dt_ms"]}


def research(module_dir: Path, final_root: Path, handin_root: Path, out_dir: Path, stand_path: Path,
             competitors: dict | None = None, reported: Path | None = None, record: str = "304d4d18aa91",
             pairs: int = 40, variation: dict | None = None, fast_build: Path | None = None) -> dict:
    """Speed, parity, output verification and competitor comparison for tasks 1.1 and 1.2.

    Reads only demo, train and validation signals. Competition outputs under
    ``final_root`` and ``handin_root`` and competitor folders are read, never
    written. Writes results.json and table.tsv to ``out_dir`` and the stand
    export to ``stand_path``. ``competitors`` maps a team name to its folder of
    record subfolders; ``reported`` is a JSON list of values quoted from team
    reports, kept apart from the values measured here. ``fast_build`` is an
    output root of ``validate(method="fast")`` compared file by file with the
    reference validation build in ``final_root``.
    """
    module_dir, final_root, handin_root, out_dir = Path(module_dir), Path(final_root), Path(handin_root), Path(out_dir)
    md = ModuleData(module_dir)
    open_rows = [(r["record_id"], s) for s in ("demo", "train", "validation") for r in md.split_rows("art", s)]
    rids = [r for r, _ in open_rows]
    started = now_msk()
    dev_before = device()
    par = parity(md, rids)
    sp = speed(md, record, pairs)
    mem = {m: peak_memory(module_dir, record, m) for m in METHODS}
    dev_after = device()
    val = []
    curves = None
    for rid, split in open_rows:
        ref = independent_reference(md.load("art", rid))
        v = verify_outputs(final_root / "validation" / "m1" / rid, ref)
        v["split"] = split
        series = v.pop("series")
        if rid == record:
            curves = {"record_id": rid, "split": split,
                      "note": "table values, levels measured from decoded frames, WAV and AAC, and the source power",
                      **{k: [round(float(u), 6) for u in arr] for k, arr in series.items()}}
        val.append(v)
    sub = []
    for folder in _record_dirs(handin_root / "submission"):
        v = verify_outputs(folder)
        v.pop("series")
        v["split"] = "submission"
        twin = final_root / "submission" / folder.name
        v["handin_equals_final"] = all(_sha(folder / f) == _sha(twin / f) for f in FILES)
        sub.append(v)
    fc = json.loads((final_root / "reports" / "m1" / "final_checks.json").read_text(encoding="utf-8"))
    final_reported = {"r_11": fc["summary"]["r_11"], "D_11": fc["summary"]["D_11"], "r_12": fc["summary"]["r_12"],
                      "D_12": fc["summary"]["D_12"], "records": {c["record_id"]: {"mean_r_11": c["mean_r_11"], "mean_r_12": c["mean_r_12"]} for c in fc["records"]},
                      "source": str(final_root / "reports" / "m1" / "final_checks.json")}
    allv = val + sub
    m11 = [v["source"]["mean_r_11"] for v in val]
    m12 = [v["source"]["mean_r_12"] for v in val]
    sync = {"ffmpeg": allv[0]["sync"]["ffmpeg"]["version"], "ffmpeg_banner": allv[0]["sync"]["ffmpeg"]["banner"],
            "events_s": list(media.EVENT_TIMES), "uncertainty_ms": allv[0]["sync"]["uncertainty_ms"],
            "max_shift_ms": max(v["sync"]["with_editlist"]["max_abs_ms"] for v in allv),
            "max_shift_ms_no_editlist": max(v["sync"]["ignore_editlist"]["max_abs_ms"] for v in allv),
            "max_shift_ms_wav_vs_video": max(v["sync"]["wav_vs_visual"]["max_abs_ms"] for v in allv),
            "records": [{"record_id": v["record_id"], "split": v["split"], "dt_ms": v["sync"]["with_editlist"]["dt_ms"],
                         "dt_ms_no_editlist": v["sync"]["ignore_editlist"]["dt_ms"],
                         "dt_ms_wav_vs_video": v["sync"]["wav_vs_visual"]["dt_ms"],
                         "edit_lists": v["sync"]["edit_lists"]} for v in allv]}
    corr = {"video_r": float(np.mean(m11)), "audio_r": float(np.mean(m12)),
            "D": float(np.mean((np.array(m11) >= 0.5) & (np.array(m12) >= 0.5))),
            "D_11": float(np.mean(np.array(m11) >= 0.5)), "D_12": float(np.mean(np.array(m12) >= 0.5)),
            "scope": "tables of the open records against the independent scipy reference recomputed now",
            "video_r_decoded_min": min(min(v["frames"]["r_width_pixels"], v["frames"]["r_contrast_pixels"]) for v in allv),
            "audio_r_wav_min": min(min(v["wav"]["r_chord"], v["wav"]["r_brightness"]) for v in allv),
            "audio_r_aac_min": min(min(v["aac"]["r_chord"], v["aac"]["r_brightness"]) for v in allv),
            "clipped_samples": int(sum(v["wav"]["clipped_samples"] for v in allv)),
            "max_wav_peak": max(v["wav"]["peak"] for v in allv),
            "test_reported_by_final_run": final_reported,
            "records": [_corr_row(v, v["split"]) for v in allv]}
    comp_measured, comp_rows = {}, []
    for team, root in (competitors or {}).items():
        recs = [competitor_record(f, handin_root / "submission" / f.name) for f in _record_dirs(root)
                if (handin_root / "submission" / f.name).exists()]
        comp_measured[team] = recs
        if recs:
            comp_rows.append({"team": team, "r_video": float(np.mean([r["mean_r_11"] for r in recs])),
                              "r_audio": float(np.mean([r["mean_r_12"] for r in recs])),
                              "D_video": float(np.mean([r["mean_r_11"] >= 0.5 for r in recs])),
                              "D_audio": float(np.mean([r["mean_r_12"] >= 0.5 for r in recs])),
                              "max_shift_ms": max(r["sync"]["with_editlist"]["max_abs_ms"] for r in recs),
                              "max_shift_ms_no_editlist": max(r["sync"]["ignore_editlist"]["max_abs_ms"] for r in recs),
                              "records": len(recs), "source": "measured",
                              "method": "their CSV against our CSV of the same record (our tables have r = 1.000 with the "
                                        "jury reference); shifts from their MP4 decoded with FFmpeg"})
    if reported is not None and Path(reported).exists():
        comp_rows += json.loads(Path(reported).read_text(encoding="utf-8"))
    ours = {"team": "Прилив", "r_video": final_reported["r_11"], "r_audio": final_reported["r_12"],
            "D_video": final_reported["D_11"], "D_audio": final_reported["D_12"],
            "max_shift_ms": max(v["sync"]["with_editlist"]["max_abs_ms"] for v in sub),
            "max_shift_ms_no_editlist": max(v["sync"]["ignore_editlist"]["max_abs_ms"] for v in sub),
            "records": len(sub), "source": "measured",
            "method": "r from our guarded final run report; shifts re-measured now on the handed-in MP4"}
    before, after = sp["total"]["reference"], sp["total"]["fast"]
    speed_block = {"before": {"median_ms": before["median_ms"], "p95_ms": before["p95_ms"], "peak_mib": mem["reference"]["peak_mib"], "n": before["n"]},
                   "after": {"median_ms": after["median_ms"], "p95_ms": after["p95_ms"], "peak_mib": mem["fast"]["peak_mib"], "n": after["n"]},
                   "device": f"{dev_before['cpu']}, {dev_before['cores']} cores, {dev_before['platform']}",
                   "load_average": {"start": dev_before["load_average"], "end": dev_after["load_average"]},
                   "record": record, "pairs": pairs, "speedup_median": round(before["median_ms"] / after["median_ms"], 3),
                   "speedup_p95": round(before["p95_ms"] / after["p95_ms"], 3),
                   "memory_change_pct": round(100 * (mem["fast"]["peak_mib"] / mem["reference"]["peak_mib"] - 1), 1),
                   "runs_ms": {"before": before["runs_ms"], "after": after["runs_ms"]},
                   "power": {"before": {k: sp["power"]["reference"][k] for k in ("median_ms", "p95_ms", "n")},
                             "after": {k: sp["power"]["fast"][k] for k in ("median_ms", "p95_ms", "n")}},
                   "memory_runs_mib": {"before": mem["reference"]["runs_mib"], "after": mem["fast"]["runs_mib"]},
                   "stages_median_ms": {"before": {k: v["median_ms"] for k, v in sp["stages"]["reference"].items()},
                                        "after": {k: v["median_ms"] for k, v in sp["stages"]["fast"].items()}},
                   "scope": "Python only: NPZ load, band powers, parameters, 30 s mix without marker tones; no network, video or encoding"}
    accepted = bool(par["pcm16_diffs"] == 0 and par["runtime_warnings"] == 0
                    and all(r["max_rel_power_diff"] <= 1e-12 for r in par["records"])
                    and all(r[k]["finite"] for r in par["records"] for k in ("markers", "no_markers"))
                    and after["median_ms"] < before["median_ms"])
    base = media.stream_info(module_dir / "base_validation.mp4") if (module_dir / "base_validation.mp4").exists() else None
    stand = {"generated": now_msk(), "code": code_version(), "criterion": CRITERION, "accepted": accepted,
             "default_method": "reference", "speed": speed_block,
             "parity": {"pcm16_diffs": par["pcm16_diffs"], "samples": par["samples"], "max_power_diff": par["max_power_diff"],
                        "max_audio_diff": par["max_audio_diff"], "power_bitwise_equal": par["power_bitwise_equal"],
                        "runtime_warnings": par["runtime_warnings"],
                        "records": [{"record_id": r["record_id"], "max_power_diff": r["max_power_diff"],
                                     "max_audio_diff": max(r["markers"]["max_abs_diff"], r["no_markers"]["max_abs_diff"]),
                                     "pcm16_diffs": r["markers"]["pcm16_diffs"] + r["no_markers"]["pcm16_diffs"],
                                     "samples": r["markers"]["samples"] + r["no_markers"]["samples"]} for r in par["records"]]},
             "sync": sync, "corr": corr, "competitors": [ours] + comp_rows,
             "base_validation_audio": None if base is None else base["audio_codec"]}
    if variation is not None:
        stand["variation"] = variation
    if curves is not None:
        stand["curves"] = curves
    if fast_build is not None:
        stand["product_path"] = {"compared": [str(final_root / "validation" / "m1"), str(Path(fast_build) / "validation" / "m1")],
                                 **compare_builds(final_root, fast_build)}
    results = {**stand, "started": started, "environment": environment(), "device": {"start": dev_before, "end": dev_after},
               "open_records": open_rows, "parity_detail": par, "speed_detail": sp, "memory_detail": mem,
               "verify": {"validation": val, "submission": sub}, "competitors_measured": comp_measured}
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "results.json", results)
    return refresh_stand(out_dir, stand_path)


STAND_KEYS = ("generated", "code", "criterion", "accepted", "default_method", "speed", "parity", "sync", "corr",
              "competitors", "base_validation_audio", "variation", "curves", "product_path")


def _per_event(records: list[dict], events) -> list[dict]:
    """Largest absolute shift at each event over records, for the main, no-edit-list and WAV-vs-video paths."""
    out = []
    for i, e in enumerate(events):
        row = {"event_s": e, "records": len(records)}
        for key, name in (("dt_ms", "max_shift_ms"), ("dt_ms_no_editlist", "max_shift_ms_no_editlist"),
                          ("dt_ms_wav_vs_video", "max_shift_ms_wav_vs_video")):
            vals = [abs(r[key][i]) for r in records if r.get(key)]
            row[name] = max(vals) if vals else None
        out.append(row)
    return out


def stand_export(results: dict) -> dict:
    """Stand view of results.json: contract fields plus PCM16 counts, per-event shifts, units and versions."""
    out = {k: results[k] for k in STAND_KEYS if k in results}
    if "curves" in out:
        out["curves"] = {k: [round(u, 4) for u in v] if isinstance(v, list) else v for k, v in out["curves"].items()}
    events = results["sync"]["events_s"]
    out["pcm"] = {"diff": results["parity"]["pcm16_diffs"], "total": results["parity"]["samples"],
                  "scope": "all PCM16 samples of the demo, train and validation art records, with and without marker tones"}
    out["sync"] = {**results["sync"], "per_event": _per_event(results["sync"]["records"], events)}
    out["speed"] = {**results["speed"], "units": {"median_ms": "ms", "p95_ms": "ms", "peak_mib": "MiB",
                                                  "n": "timed runs per method (alternating pairs after warm-up)"}}
    comps = []
    for c in results["competitors"]:
        recs = results.get("competitors_measured", {}).get(c["team"]) if c["source"] == "measured" else None
        if recs:
            rows = [{"dt_ms": r["sync"]["with_editlist"]["dt_ms"], "dt_ms_no_editlist": r["sync"]["ignore_editlist"]["dt_ms"],
                     "dt_ms_wav_vs_video": r["sync"]["wav_vs_visual"]["dt_ms"]} for r in recs]
            c = {**c, "per_event": _per_event(rows, events)}
        elif c["team"] == "Прилив" and c["source"] == "measured":
            c = {**c, "per_event": _per_event([r for r in results["sync"]["records"] if r["split"] == "submission"], events)}
        comps.append(c)
    out["competitors"] = comps
    env = results["environment"]
    out["versions"] = {"python": env["python"], "numpy": env["numpy"], "scipy": env["scipy"],
                       "ffmpeg": results["sync"]["ffmpeg"], "ffmpeg_banner": results["sync"]["ffmpeg_banner"]}
    return out


def refresh_stand(out_dir: Path, stand_path: Path) -> dict:
    """Rebuild the stand export and table.tsv from <out_dir>/results.json and store the extra fields back in it."""
    out_dir = Path(out_dir)
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    stand = stand_export(results)
    results.update({k: stand[k] for k in ("pcm", "sync", "speed", "competitors", "versions")})
    write_json(out_dir / "results.json", results)
    write_json(Path(stand_path), stand)
    _write_table(out_dir / "table.tsv", stand, results["parity_detail"])
    return stand


def _dash(v) -> str:
    """A value as text, or "-" when it is missing."""
    return "-" if v is None else str(v)


def _write_table(path: Path, s: dict, par: dict) -> None:
    """Requirement table: requirement, where implemented, what to check, measured result."""
    sp, sy, co = s["speed"], s["sync"], s["corr"]
    rows = [
        ("1.1/1.2 fast band powers: blocks of 32 windows, float64, mean removal, Hann 250, step 5, bins 16:61",
         "neuroart/m1_av.py window_powers(method='fast'), _blocked_powers, band_bins",
         "alpha/beta vs reference on demo, train, validation art records",
         f"bitwise equal: {par['power_bitwise_equal']}; max abs diff {par['max_power_diff']:.3g}"),
        ("1.2 fast mix: 4800-sample carrier period 110/165/220/880 Hz at 24 kHz, frame envelopes",
         "neuroart/m1_av.py synth_audio(method='fast'), _mix_periodic, carrier_period, frame_envelope",
         "every PCM16 sample vs reference, with and without marker tones",
         f"{par['pcm16_diffs']} differences of {par['samples']} samples; max float diff {par['max_audio_diff']:.3g}; RuntimeWarnings {par['runtime_warnings']}"),
        ("speed of the timed path (load, powers, params, mix without markers)", "neuroart/m1_av.py speed, pipeline",
         f"{sp['pairs']} alternating pairs after warm-up on {sp['record']}",
         f"median {sp['before']['median_ms']} -> {sp['after']['median_ms']} ms, p95 {sp['before']['p95_ms']} -> {sp['after']['p95_ms']} ms (x{sp['speedup_median']}); load avg {sp['load_average']['start']}"),
        ("peak memory of a fresh process", "neuroart/m1_av.py peak_memory",
         f"median of {len(sp['memory_runs_mib']['before'])} processes per method",
         f"{sp['before']['peak_mib']} -> {sp['after']['peak_mib']} MiB ({sp['memory_change_pct']}%)"),
        ("old path selectable, reference stays default", "m1_av.validate/build_record/band_reference/synth_audio method=",
         "defaults and final()", f"default {s['default_method']}; final() unchanged; accepted={s['accepted']}"),
        ("tables vs source (open records)", "neuroart/m1_av.py verify_outputs", "r per pair, mean per record, D",
         f"r_11 {co['video_r']:.6f}, r_12 {co['audio_r']:.6f}, D {co['D']:.2f}"),
        ("tables vs source (2 test records)", "final run report final_checks.json (not recomputed: no test signals read)",
         "r_11, r_12, D", f"r_11 {co['test_reported_by_final_run']['r_11']:.6f}, r_12 {co['test_reported_by_final_run']['r_12']:.6f}, D {co['test_reported_by_final_run']['D_11']:.2f}/{co['test_reported_by_final_run']['D_12']:.2f}"),
        ("decoded frames vs table (5 records)", "verify_outputs: media.iter_gray_frames + measure_line",
         "min of r(width, amplitude) and r(contrast, line brightness)", f"min r {co['video_r_decoded_min']:.6f}"),
        ("WAV and AAC vs table, clipping (5 records)", "verify_outputs: measure_audio_levels on audio.wav and decoded AAC",
         "min r over chord and 880 Hz; clipped samples; peak",
         f"WAV min r {co['audio_r_wav_min']:.6f}, AAC min r {co['audio_r_aac_min']:.6f}, clipped {co['clipped_samples']}, max peak {co['max_wav_peak']:.4f}"),
        ("flash/tone sync at 4, 15, 26 s", "media.sync_report via verify_outputs",
         f"FFmpeg {sy['ffmpeg']}, max abs shift over 5 records",
         f"with edit list {sy['max_shift_ms']} ms; ignoring edit list {sy['max_shift_ms_no_editlist']} ms; WAV vs video {sy['max_shift_ms_wav_vs_video']} ms; resolution {sy['uncertainty_ms']} ms"),
        ("base_validation.mp4 audio", "media.stream_info", "audio stream present?", f"audio codec {s['base_validation_audio']} (no audio by design)"),
    ]
    for c in s["competitors"]:
        rv = "-" if c.get("r_video") is None else f"{c['r_video']:.4f}"
        ra = "-" if c.get("r_audio") is None else f"{c['r_audio']:.4f}"
        rows.append((f"competitor {c['team']} ({c['source']})", "research(competitors=..., reported=...)",
                     "r video, r audio, max shift", f"r_video {rv}, r_audio {ra}, max shift {_dash(c.get('max_shift_ms'))} ms, no edit list {_dash(c.get('max_shift_ms_no_editlist'))} ms"))
    if "product_path" in s:
        pp = s["product_path"]
        diffs = [r.get("wav_pcm16_diffs") for r in pp["records"]]
        rows.append(("full product path with method='fast' (video, WAV, mux, checks)",
                     "python -m neuroart m1 --method fast; neuroart/m1_av.py compare_builds",
                     "deliverables of demo, train, validation vs the reference validation build: SHA256, WAV PCM16",
                     f"{pp['identical_files']}/{pp['files']} files byte-identical; WAV PCM16 diffs {diffs}"))
    if "variation" in s:
        v = s["variation"]
        rows.append(("listening variation for 304d4d18aa91", "neuroart/m1_av.py variation_voices, write_variation",
                     "RMS and LUFS vs original mix, clipping", f"dRMS {v['delta_rms_db']} dB, dLUFS {v['delta_lufs']} LU, peak {v['peak']}"))
    with open(path, "w", encoding="utf-8") as f:
        f.write("requirement\twhere implemented\twhat to check\tresult\n")
        for r in rows:
            f.write("\t".join(str(c).replace("\t", " ") for c in r) + "\n")
