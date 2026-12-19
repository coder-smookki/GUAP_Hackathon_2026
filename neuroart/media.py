"""FFmpeg-based video and audio I/O plus the synchronisation and pixel checks.

Video is written as H.264 768x432 at 25 fps with one B-frame (``-bf 1``): the
40 ms video delay then nearly cancels the 1024-sample AAC priming (42.67 ms at
24 kHz) for decoders that ignore the MP4 edit list, while decoders that honour
it see exact alignment. Every decode-based check can run with and without
``-ignore_editlist 1``.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

W, H, FPS, SR = 768, 432, 25, 24000
SQUARE = (718, 742, 20, 44)
EVENT_TIMES = (4.0, 15.0, 26.0)
EVENT_FRAMES = (100, 375, 650)
TONE_HZ, TONE_S, TONE_AMP = 1800.0, 0.08, 0.23
REQUIRED_FFMPEG = "9.0.2"


def ffmpeg_exe() -> str:
    """Locate ffmpeg: NEUROART_FFMPEG, Homebrew, PATH, then the imageio-ffmpeg binary."""
    env = os.environ.get("NEUROART_FFMPEG")
    if env and Path(env).exists():
        return env
    if Path("/opt/homebrew/bin/ffmpeg").exists():
        return "/opt/homebrew/bin/ffmpeg"
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg_version() -> dict:
    """Path, version number and first banner line of the ffmpeg in use."""
    exe = ffmpeg_exe()
    line = subprocess.run([exe, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    m = re.search(r"ffmpeg version (\S+)", line)
    ver = m.group(1) if m else "unknown"
    return {"path": exe, "version": ver, "banner": line, "matches_required": ver == REQUIRED_FFMPEG}


def tone() -> np.ndarray:
    """The 80 ms sin^2-windowed 1800 Hz marker tone of amplitude 0.23."""
    n = int(round(TONE_S * SR))
    t = np.arange(n) / SR
    return TONE_AMP * np.sin(np.pi * t / TONE_S) ** 2 * np.sin(2 * np.pi * TONE_HZ * t)


class H264Writer:
    """Streaming RGB24 to H.264 (libx264, -bf 1, yuv420p, 25 fps) writer."""

    def __init__(self, path: str | Path, width: int = W, height: int = H, fps: int = FPS, crf: int = 16):
        self.path = Path(path)
        self.shape = (height, width, 3)
        self.count = 0
        cmd = [ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-bf", "1", "-preset", "veryfast", "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-r", str(fps), str(self.path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        """Append one uint8 frame of shape (height, width, 3)."""
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"frame {frame.shape} {frame.dtype}, expected {self.shape} uint8")
        self.proc.stdin.write(frame.tobytes())
        self.count += 1

    def close(self) -> None:
        """Finish encoding and raise on ffmpeg failure."""
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}: {err}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.proc.kill()
        return False


def write_wav(path: str | Path, samples: np.ndarray, sr: int = SR) -> dict:
    """Write mono PCM16; raise if any sample would clip. Returns peak and sample count."""
    x = np.asarray(samples, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("audio not finite")
    peak = float(np.abs(x).max())
    if peak >= 1.0:
        raise ValueError(f"audio would clip, peak {peak:.4f}")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.round(x * 32767).astype("<i2").tobytes())
    return {"peak": peak, "samples": int(x.size)}


def read_wav(path: str | Path) -> tuple[np.ndarray, dict]:
    """Read a PCM16 WAV as float in [-1, 1] with its format fields."""
    with wave.open(str(path)) as w:
        info = {"channels": w.getnchannels(), "sampwidth": w.getsampwidth(), "rate": w.getframerate(), "frames": w.getnframes()}
        raw = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    return raw.astype(np.float64) / 32767, info | {"int_peak": int(np.abs(raw.astype(int)).max()) if raw.size else 0}


def mux_aac(video: str | Path, wav: str | Path, out: str | Path, bitrate: str = "160k") -> None:
    """Copy the H.264 stream and add the WAV as AAC."""
    cmd = [ffmpeg_exe(), "-y", "-v", "error", "-i", str(video), "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", bitrate, str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"mux failed: {r.stderr}")


def stream_info(path: str | Path) -> dict:
    """Codec names, frame size and audio rate parsed from ffmpeg's input banner."""
    s = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    v = re.search(r"Video: (\w+).*?, (\d+)x(\d+)", s)
    a = re.search(r"Audio: (\w+).*?, (\d+) Hz, (\w+)", s)
    fps = re.search(r"([\d.]+) fps", s)
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", s)
    return {"video_codec": v.group(1) if v else None, "size": f"{v.group(2)}x{v.group(3)}" if v else None,
            "fps": float(fps.group(1)) if fps else None,
            "audio_codec": a.group(1) if a else None, "audio_rate": int(a.group(2)) if a else None,
            "audio_layout": a.group(3) if a else None,
            "duration": int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)) if dur else None}


def edit_lists(path: str | Path) -> list[str]:
    """Edit-list lines reported by the MP4 demuxer at trace level."""
    s = subprocess.run([ffmpeg_exe(), "-v", "trace", "-i", str(path)], capture_output=True).stderr.decode(errors="replace")
    return re.findall(r"edit list \d+ - media time: [^\n]*", s)


def _inopts(ignore_editlist: bool) -> list[str]:
    """Demuxer options for the two decode modes."""
    return ["-ignore_editlist", "1"] if ignore_editlist else []


def flash_times(path: str | Path, ignore_editlist: bool = False) -> dict:
    """Frame timestamps whose marker square is bright, plus the decoded frame count."""
    x0, x1, y0, y1 = SQUARE
    cmd = [ffmpeg_exe(), *_inopts(ignore_editlist), "-i", str(path), "-an", "-vf",
           f"crop={x1 - x0}:{y1 - y0}:{x0}:{y0},showinfo", "-f", "rawvideo", "-pix_fmt", "gray", "-fps_mode", "passthrough", "-"]
    r = subprocess.run(cmd, capture_output=True)
    pts = [float(m) for m in re.findall(r"pts_time:([-\d.]+)", r.stderr.decode(errors="replace"))]
    lum = np.frombuffer(r.stdout, np.uint8).reshape(-1, (x1 - x0) * (y1 - y0)).mean(1)
    idx = np.flatnonzero(lum > 128)
    return {"times": [pts[i] for i in idx], "frames": idx.tolist(), "n_frames": int(lum.size), "first_pts": pts[0] if pts else None}


def _onsets(x: np.ndarray, t0: float, events=EVENT_TIMES) -> list[float]:
    """Matched-filter onset of the marker tone near each nominal event."""
    tn = tone()
    c = np.correlate(x, tn, "valid")
    out = []
    for e in events:
        lo = max(0, int((e - t0 - 0.3) * SR))
        hi = min(c.size, int((e - t0 + 0.3) * SR))
        out.append(t0 + (lo + int(np.argmax(c[lo:hi]))) / SR)
    return out


def tone_onsets_mp4(path: str | Path, ignore_editlist: bool = False, events=EVENT_TIMES) -> dict:
    """Decode the audio track and locate the marker tones in presentation time."""
    cmd = [ffmpeg_exe(), *_inopts(ignore_editlist), "-i", str(path), "-vn", "-af", "ashowinfo", "-f", "s16le",
           "-ac", "1", "-ar", str(SR), "-"]
    r = subprocess.run(cmd, capture_output=True)
    pts = [float(m) for m in re.findall(r"pts_time:([-\d.]+)", r.stderr.decode(errors="replace"))]
    x = np.frombuffer(r.stdout, "<i2").astype(np.float64) / 32767
    t0 = pts[0] if pts else 0.0
    return {"onsets": _onsets(x, t0, events), "first_pts": t0, "samples": int(x.size), "peak": float(np.abs(x).max())}


def decode_audio(path: str | Path, ignore_editlist: bool = False, sr: int = SR) -> tuple[np.ndarray, float]:
    """Decoded mono audio of a media file as float in [-1, 1] and the presentation time of its first sample."""
    cmd = [ffmpeg_exe(), *_inopts(ignore_editlist), "-i", str(path), "-vn", "-af", "ashowinfo", "-f", "s16le",
           "-ac", "1", "-ar", str(sr), "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"audio decode failed for {path}: {r.stderr.decode(errors='replace')[-400:]}")
    pts = re.findall(r"pts_time:([-\d.]+)", r.stderr.decode(errors="replace"))
    return np.frombuffer(r.stdout, "<i2").astype(np.float64) / 32767, float(pts[0]) if pts else 0.0


def align_to_zero(x: np.ndarray, t0: float, n: int, sr: int = SR) -> np.ndarray:
    """Samples placed on a time axis that starts at 0 s, zero-padded or cut to length n."""
    k = int(round(t0 * sr))
    y = np.concatenate([np.zeros(k), x]) if k >= 0 else x[-k:]
    return np.pad(y, (0, max(0, n - y.size)))[:n]


def integrated_loudness(path: str | Path) -> dict:
    """EBU R128 integrated loudness (LUFS) and sample peak (dBFS) from FFmpeg's ebur128 filter."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=sample",
                        "-f", "null", "-"], capture_output=True, text=True)
    tail = r.stderr[r.stderr.rfind("Summary:"):] if "Summary:" in r.stderr else ""
    i = re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", tail)
    pk = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", tail)
    to_f = lambda m: None if m is None or "inf" in m.group(1) else float(m.group(1))
    return {"lufs": to_f(i), "sample_peak_dbfs": to_f(pk), "filter": "ebur128=peak=sample"}


def tone_onsets_wav(path: str | Path, events=EVENT_TIMES) -> list[float]:
    """Locate the marker tones in a WAV file (time zero at its first sample)."""
    x, _ = read_wav(path)
    return _onsets(x, 0.0, events)


def max_offset_ms(audio_times, video_times) -> dict:
    """Per-event audio minus video offsets in ms and their maximum absolute value."""
    if len(audio_times) != len(video_times):
        return {"dt_ms": None, "max_abs_ms": None, "error": f"{len(audio_times)} tones vs {len(video_times)} flashes"}
    dt = [1000.0 * (a - v) for a, v in zip(audio_times, video_times)]
    return {"dt_ms": [round(d, 3) for d in dt], "max_abs_ms": round(max(abs(d) for d in dt), 3)}


def sync_report(neuroart_mp4: Path, wav: Path, visual_mp4: Path) -> dict:
    """Sync of tone and flash in the muxed file with and without edit lists, and WAV vs video frames."""
    out = {"ffmpeg": ffmpeg_version(), "edit_lists": edit_lists(neuroart_mp4),
           "uncertainty_ms": round(1000.0 / SR, 3),
           "note": "audio onset resolved to one sample; video event time is the frame timestamp (frames last 40 ms)"}
    for mode, ign in (("with_editlist", False), ("ignore_editlist", True)):
        fl = flash_times(neuroart_mp4, ign)
        au = tone_onsets_mp4(neuroart_mp4, ign)
        out[mode] = {"flash_frames": fl["frames"], "flash_times": fl["times"], "tone_onsets": [round(t, 5) for t in au["onsets"]],
                     **max_offset_ms(au["onsets"], fl["times"])}
    fl = flash_times(visual_mp4, False)
    out["wav_vs_visual"] = {"flash_frames": fl["frames"], **max_offset_ms(tone_onsets_wav(wav), fl["times"])}
    vals = [out[k]["max_abs_ms"] for k in ("with_editlist", "ignore_editlist", "wav_vs_visual")]
    out["max_abs_ms_all"] = None if None in vals else max(vals)
    out["provisional"] = not out["ffmpeg"]["matches_required"]
    return out


def iter_gray_frames(path: str | Path, width: int = W, height: int = H):
    """Yield decoded luma frames (height x width uint8) without loading the whole video."""
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(path), "-an", "-f", "rawvideo", "-pix_fmt", "gray", "-fps_mode", "passthrough", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = width * height
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width)
    finally:
        proc.stdout.close()
        proc.wait()


def measure_line(frame: np.ndarray, rows: tuple[int, int], cols: tuple[int, int]) -> tuple[float, float]:
    """Amplitude (half peak-to-peak in px) and peak brightness of the brightest curve in a region.

    Each column's brightest row is refined to sub-pixel precision with a
    three-point parabola; the amplitude is half the range of these positions and
    the brightness is the median parabola peak over columns.
    """
    r0, r1 = rows
    c0, c1 = cols
    a = frame[r0:r1, c0:c1].astype(np.float64)
    k = np.clip(a.argmax(0), 1, a.shape[0] - 2)
    j = np.arange(a.shape[1])
    ym, y0, yp = a[k - 1, j], a[k, j], a[k + 1, j]
    den = ym - 2 * y0 + yp
    off = np.where(np.abs(den) > 1e-9, 0.5 * (ym - yp) / np.where(np.abs(den) > 1e-9, den, 1.0), 0.0)
    off = np.clip(off, -0.5, 0.5)
    pos = r0 + k + off
    peak = y0 - 0.25 * (ym - yp) * off
    return float((pos.max() - pos.min()) / 2.0), float(np.median(peak))
