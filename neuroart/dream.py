"""Task 3.2 installation video "Второй прилив" driven only by synthetic EEG.

The check batch (index 2) of synthetic.npz supplies windows in their stored
order: rest 0-6, focus 0-6, rest 7-13. Consecutive 2 s windows are joined by a
0.2 s raised-cosine crossfade. Graphics and sound are driven by the alpha and
beta power re-measured from that signal with the module 1 reference, so the
state label only chooses which generator output is played. A ring follows
the relative theta power (4-8 Hz over 1-40 Hz), the most consistent rest/focus
marker in train, smoothed over about 9 s. The caption "Синтетическая ЭЭГ" is
drawn on every frame.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import SEED, media
from .data import FS, ModuleData
from .guard import FinalRun, write_json
from .m1_av import band_reference, make_params, render_video, synth_audio

N_PER_SEGMENT = 7
FADE = 25
SMOOTH_S = 9.0
CAPTION = "Синтетическая ЭЭГ · покой → концентрация → покой"
SEGMENTS = (("rest", slice(0, N_PER_SEGMENT)), ("focus", slice(0, N_PER_SEGMENT)), ("rest", slice(N_PER_SEGMENT, 2 * N_PER_SEGMENT)))


def join_windows(windows: list[np.ndarray], fade: int = FADE) -> tuple[np.ndarray, np.ndarray]:
    """Overlap-add windows with a raised-cosine crossfade; returns signal and window start samples."""
    n = windows[0].shape[1]
    step = n - fade
    total = step * (len(windows) - 1) + n
    out = np.zeros((windows[0].shape[0], total))
    ramp = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
    starts = []
    for i, w in enumerate(windows):
        env = np.ones(n)
        if i > 0:
            env[:fade] = ramp
        if i < len(windows) - 1:
            env[-fade:] = ramp[::-1]
        s = i * step
        out[:, s:s + n] += w * env
        starts.append(s)
    return out, np.array(starts)


def relative_theta(x: np.ndarray, grid: np.ndarray, fs: int = FS) -> np.ndarray:
    """Relative 4-8 Hz power in sliding 2 s Hann windows (step 5), smoothed and interpolated to the grid.

    A window without power in 1-40 Hz (flat channel) contributes 0 instead of 0/0.
    """
    win = np.hanning(251)[:-1]
    starts = np.arange(0, x.shape[1] - 250 + 1, 5)
    seg = np.stack([x[:, s:s + 250] for s in starts])
    seg = seg - seg.mean(-1, keepdims=True)
    p = np.abs(np.fft.rfft(seg * win, axis=-1)) ** 2
    f = np.fft.rfftfreq(250, 1 / fs)
    num = p[..., (f >= 4) & (f < 8)].sum(-1)
    den = p[..., (f >= 1) & (f < 40)].sum(-1)
    rel = np.divide(num, den, out=np.zeros_like(num), where=den > 0).mean(-1)
    k = max(1, int(round(SMOOTH_S * fs / 5)))
    pad = np.pad(rel, (k // 2, k - 1 - k // 2), mode="edge")
    smooth = np.convolve(pad, np.ones(k) / k, mode="valid")
    return np.interp(grid, (starts + 125) / fs, smooth)


def build_signal(synthetic: Path) -> tuple[np.ndarray, list[tuple[str, float, float]], dict]:
    """Concatenated synthetic signal, segment boundaries in seconds and provenance."""
    with np.load(synthetic, allow_pickle=False) as d:
        x = d["x"][2].astype(np.float64)
        states = [str(s) for s in d["states"]]
        seed = int(d["seed"])
    windows = []
    for state, sl in SEGMENTS:
        windows.extend(list(x[states.index(state)][sl]))
    sig, starts = join_windows(windows)
    bounds = []
    i = 0
    for state, sl in SEGMENTS:
        n = sl.stop - sl.start
        t0 = starts[i] / FS
        t1 = (starts[i + n - 1] + 250) / FS
        bounds.append((state, float(t0), float(t1)))
        i += n
    prov = {"synthetic": str(synthetic), "batch": 2, "seed": seed, "windows": [f"{s}[{sl.start}:{sl.stop}]" for s, sl in SEGMENTS]}
    return sig, bounds, prov


def render(synthetic: Path, folder: Path, target: Path) -> dict:
    """Render dream video and audio, mux them and measure per-segment drivers."""
    sig, bounds, prov = build_signal(synthetic)
    alpha, beta = band_reference(sig)
    params = make_params(alpha, beta)
    grid = params["time_s"]
    theta = relative_theta(sig, grid)
    ring = (theta - theta.min()) / max(np.ptp(theta), 1e-12)
    folder.mkdir(parents=True, exist_ok=True)
    vis = folder / "dream_visual.mp4"
    wav = folder / "dream_audio.wav"
    frames = render_video(params, vis, markers=False, caption=CAPTION, ring=ring)
    audio = synth_audio(params, markers=False)
    wav_info = media.write_wav(wav, audio)
    media.mux_aac(vis, wav, target)
    seg = []
    for state, t0, t1 in bounds:
        m = (grid >= t0 + 1.0) & (grid < t1 - 1.0)
        seg.append({"state": state, "t0": round(t0, 3), "t1": round(t1, 3), "ring_mean": float(ring[m].mean()),
                    "rel_theta_mean": float(theta[m].mean()), "alpha_mean": float(alpha[m].mean()), "beta_mean": float(beta[m].mean())})
    info = media.stream_info(target)
    return {"frames": int(frames), "duration_s": round(frames / media.FPS, 2), "segments": seg, "wav": wav_info,
            "stream": info, "provenance": prov, "ffmpeg": media.ffmpeg_version(), "caption": CAPTION}


def _source(out: Path, module_dir: Path) -> Path:
    """synthetic.npz of the final build, or a fresh train-only preview in validation mode."""
    sub = out / "submission" / "synthetic.npz"
    if sub.exists():
        return sub
    from .m32_synth import load_states, make_batches
    md = ModuleData(module_dir)
    x, y, g, _ = load_states(md, "train")
    keep = y != "movie"
    b, _ = make_batches("phase_surrogate", x[keep], y[keep], g[keep], SEED)
    prev = out / "validation" / "dream" / "preview_synthetic.npz"
    prev.parent.mkdir(parents=True, exist_ok=True)
    np.savez(prev, x=b, states=np.array(["rest", "focus"]), fs=np.int64(FS), seed=np.int64(SEED))
    return prev


def validate(module_dir: Path, out: Path) -> dict:
    """Render the dream video into the validation folder."""
    folder = out / "validation" / "dream"
    res = render(_source(out, module_dir), folder, folder / "dream.mp4")
    write_json(folder / "dream_checks.json", res)
    return res


def final(module_dir: Path, out: Path) -> dict:
    """Guarded build of submission/dream.mp4 from submission/synthetic.npz; reads no test data."""
    src = out / "submission" / "synthetic.npz"
    if not src.exists():
        raise FileNotFoundError("run m32 --final first")
    target = out / "submission" / "dream.mp4"
    folder = out / "models" / "dream"
    with FinalRun(out, "dream", [], [target, folder / "dream_checks.json"], seed=SEED):
        res = render(src, folder, target)
        write_json(folder / "dream_checks.json", res)
    return res
