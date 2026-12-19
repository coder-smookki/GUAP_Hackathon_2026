"""Tasks 1.1 and 1.2: the "Прилив" video and sonification driven by alpha and beta power.

One reference computation per record (the jury formula from the module README)
feeds both the parameter tables and the renderers. Each band is scaled
linearly and positively over the whole 30 s of its own record, without
clipping. Alpha drives the wave amplitude of the main line (``width``, px) and
the chord level (``chord``); beta drives the line brightness (``contrast``,
grey level) and the 880 Hz harmonic (``brightness``). Decorative layers are
kept dimmer than the measured line and outside the marker zone.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import periodogram

from . import media
from .data import FS, ModuleData
from .guard import FinalRun, write_json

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


def band_reference(x: np.ndarray, fs: int = FS, grid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Jury reference alpha and beta power on a time grid (README formula).

    Hann window of 250 samples, step 5, constant detrend, one-sided PSD density,
    band sums times 0.5 Hz, mean over channels, linear interpolation at window
    centres (start + 125 samples) with constant extension at both edges.
    """
    starts, seg = _windows(x)
    win = np.hanning(WIN + 1)[:-1]
    seg = seg - seg.mean(-1, keepdims=True)
    psd = np.abs(np.fft.rfft(seg * win, axis=-1)) ** 2 / (fs * (win ** 2).sum())
    psd[..., 1:-1] *= 2
    a, b = _band_sums(np.fft.rfftfreq(WIN, 1 / fs), psd)
    centres = (starts + CENTRE) / fs
    g = default_grid(x.shape[1], fs) if grid is None else grid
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


def synth_audio(params: dict, markers: bool = True) -> np.ndarray:
    """Mono 24 kHz audio: chord level from ``chord``, 880 Hz amplitude from ``brightness``, optional marker tones."""
    nf = len(params["chord"])
    n = int(round(nf * media.SR / media.FPS))
    t = np.arange(n) / media.SR
    ft = np.arange(nf) / media.FPS
    env_c = np.interp(t, ft, params["chord"])
    env_b = np.interp(t, ft, params["brightness"])
    chord = chord_wave(t)
    y = env_c * chord + env_b * np.sin(2 * np.pi * HARMONIC_HZ * t)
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


def build_record(rid: str, x: np.ndarray, folder: Path, check_dir: Path) -> dict:
    """Write the five deliverables of one record and keep the reference for later checks."""
    folder.mkdir(parents=True, exist_ok=True)
    check_dir.mkdir(parents=True, exist_ok=True)
    alpha, beta = band_reference(x)
    ia, ib = independent_reference(x)
    params = make_params(alpha, beta)
    np.savez(check_dir / "reference.npz", alpha=alpha, beta=beta, alpha_independent=ia, beta_independent=ib,
             time_s=params["time_s"])
    write_param_csvs(rid, params, folder)
    nframes = render_video(params, folder / "visual.mp4", markers=True)
    wav = media.write_wav(folder / "audio.wav", synth_audio(params, markers=True))
    media.mux_aac(folder / "visual.mp4", folder / "audio.wav", folder / "neuroart.mp4")
    return {"frames_rendered": nframes, "wav": wav}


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


def validate(module_dir: Path, out: Path) -> dict:
    """Build and check demo, train and validation records under <out>/validation/m1."""
    t0 = time.time()
    md = ModuleData(module_dir)
    root = Path(out) / "validation" / "m1"
    checks = []
    for split in ("demo", "train", "validation"):
        for row in md.split_rows("art", split):
            rid = row["record_id"]
            info = build_record(rid, md.load("art", rid), root / rid, root / "checks" / rid)
            c = check_record(rid, root / rid, root / "checks" / rid)
            c["split"], c["build"] = split, info
            checks.append(c)
    result = {"mode": "validation", "summary": summarise(checks), "records": checks, "seconds": round(time.time() - t0, 1)}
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
