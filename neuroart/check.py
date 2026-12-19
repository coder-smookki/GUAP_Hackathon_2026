"""Offline checker of the submission folder against the organizer formats.

It reads only the produced files, the organizer CSV templates and metadata
tables, never the test signals. Media files are probed with ffprobe; models are
loaded back with joblib; manifests written by the final-run guard are compared
with the current file hashes.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import wave
import zipfile
from pathlib import Path

import numpy as np

from .guard import sha256

STATES3 = {"rest", "focus", "movie"}


def _rows(p: Path) -> list[dict]:
    """Read CSV rows."""
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _header(p: Path) -> list[str]:
    """Read the CSV header."""
    with open(p, encoding="utf-8-sig") as f:
        return next(csv.reader(f))


def _ffprobe() -> str | None:
    """Locate ffprobe next to the preferred ffmpeg."""
    for cand in ("/opt/homebrew/bin/ffprobe", shutil.which("ffprobe")):
        if cand and Path(cand).exists():
            return cand
    return None


def probe(path: Path) -> dict | None:
    """Return ffprobe stream information or None when ffprobe is unavailable."""
    exe = _ffprobe()
    if exe is None:
        return None
    r = subprocess.run([exe, "-v", "error", "-count_frames", "-show_entries",
                        "stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_frames,sample_rate,channels:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": r.stderr.strip()[:300]}
    return json.loads(r.stdout)


class Report:
    """Collects check results per task."""

    def __init__(self):
        self.items: dict[str, list[str]] = {}
        self.notes: dict[str, list[str]] = {}

    def need(self, task: str, cond: bool, msg: str) -> None:
        """Record a failed condition."""
        self.items.setdefault(task, [])
        if not cond:
            self.items[task].append(msg)

    def note(self, task: str, msg: str) -> None:
        """Record an informational note."""
        self.notes.setdefault(task, []).append(msg)

    def as_dict(self) -> dict:
        """Summary with per-task status."""
        names = list(dict.fromkeys([*self.items, *self.notes]))
        tasks = {t: {"ok": not self.items.get(t), "problems": self.items.get(t, []), "notes": self.notes.get(t, [])} for t in names}
        return {"ok": all(v["ok"] for v in tasks.values()), "tasks": tasks}


def _check_video(rep: Report, task: str, p: Path, need_audio: bool, frames: int | None) -> None:
    """Probe one MP4 for H.264 768x432 25 fps and optional AAC audio."""
    info = probe(p)
    if info is None:
        rep.note(task, f"{p.name}: ffprobe unavailable, media not decoded")
        return
    if "error" in info:
        rep.need(task, False, f"{p}: not decodable: {info['error']}")
        return
    streams = info.get("streams", [])
    v = [s for s in streams if s.get("codec_type") == "video"]
    a = [s for s in streams if s.get("codec_type") == "audio"]
    rep.need(task, len(v) == 1 and v[0].get("codec_name") == "h264", f"{p.name}: expected one H.264 video stream")
    if v:
        rep.need(task, (v[0].get("width"), v[0].get("height")) == (768, 432), f"{p.name}: size {v[0].get('width')}x{v[0].get('height')}")
        rep.need(task, v[0].get("r_frame_rate") == "25/1", f"{p.name}: frame rate {v[0].get('r_frame_rate')}")
        if frames is not None:
            rep.need(task, int(v[0].get("nb_read_frames", -1)) == frames, f"{p.name}: {v[0].get('nb_read_frames')} frames, expected {frames}")
    if need_audio:
        rep.need(task, len(a) == 1 and a[0].get("codec_name") == "aac", f"{p.name}: expected one AAC audio stream")


def check_m1(rep: Report, sub: Path, m1: Path) -> None:
    """1.1 and 1.2 per test record folder."""
    task = "1.1+1.2"
    tests = [r["record_id"] for r in _rows(m1 / "art.csv") if r["split"] == "test"]
    tmpl = {"visual_params.csv": ("width", "contrast"), "audio_params.csv": ("chord", "brightness")}
    for rid in tests:
        d = sub / rid
        for name, cols in tmpl.items():
            p = d / name
            rep.need(task, p.exists(), f"missing {p}")
            if not p.exists():
                continue
            rep.need(task, _header(p) == _header(m1 / "templates" / name), f"{p} header differs from template")
            rs = _rows(p)
            rep.need(task, len(rs) == 750, f"{p}: {len(rs)} rows")
            rep.need(task, all(r["record_id"] == rid for r in rs), f"{p}: wrong record_id")
            t = np.array([float(r["time_s"]) for r in rs])
            rep.need(task, len(t) == 750 and np.allclose(t, np.arange(750) * 0.04, atol=1e-6), f"{p}: time grid")
            for c in cols:
                v = np.array([float(r[c]) for r in rs])
                rep.need(task, np.isfinite(v).all() and np.ptp(v) > 0, f"{p}: {c} not finite or constant")
        wp = d / "audio.wav"
        rep.need(task, wp.exists(), f"missing {wp}")
        if wp.exists():
            with wave.open(str(wp)) as w:
                fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
                a = np.frombuffer(w.readframes(w.getnframes()), "<i2")
            rep.need(task, fmt == (1, 2, 24000, 720000), f"{wp}: format {fmt}")
            peak = float(np.abs(a.astype(np.int32)).max()) / 32768
            rep.need(task, peak < 0.999, f"{wp}: clipping, peak {peak:.4f}")
            rep.note(task, f"{rid} WAV peak {peak:.4f}")
        for name, aud in (("visual.mp4", False), ("neuroart.mp4", True)):
            p = d / name
            rep.need(task, p.exists(), f"missing {p}")
            if p.exists():
                _check_video(rep, task, p, aud, 750)


def check_21(rep: Report, sub: Path, models: Path, m2: Path) -> None:
    """2.1 states.csv and model."""
    task = "2.1"
    p = sub / "states.csv"
    rep.need(task, p.exists(), f"missing {p}")
    if p.exists():
        t = m2 / "templates" / "states.csv"
        rep.need(task, _header(p) == _header(t), "states.csv header differs")
        rs = _rows(p)
        rep.need(task, [r["window_id"] for r in rs] == [r["window_id"] for r in _rows(t)], "states.csv window_id order or set differs")
        rep.need(task, len({r["window_id"] for r in rs}) == 60, "states.csv ids not unique")
        rep.need(task, all(r["predicted_state"] in STATES3 for r in rs), "states.csv label outside rest/focus/movie")
        rep.note(task, f"label counts {dict(sorted({s: sum(r['predicted_state'] == s for r in rs) for s in STATES3}.items()))}")
    _check_models(rep, task, models / "m21")


def check_22(rep: Report, sub: Path, models: Path, m2: Path) -> None:
    """2.2 forecast.csv and parameters."""
    task = "2.2"
    p = sub / "forecast.csv"
    rep.need(task, p.exists(), f"missing {p}")
    if p.exists():
        t = m2 / "templates" / "forecast.csv"
        rep.need(task, _header(p) == _header(t), "forecast.csv header differs")
        rs = _rows(p)
        keys = [(r["query_id"], r["horizon_s"]) for r in rs]
        rep.need(task, keys == [(r["query_id"], r["horizon_s"]) for r in _rows(t)], "forecast.csv keys differ from template")
        rep.need(task, len(set(keys)) == 14, "forecast.csv pairs not unique")
        v = [float(r["predicted_index"]) for r in rs]
        rep.need(task, all(math.isfinite(x) and 0 <= x <= 1 for x in v), "predicted_index outside [0,1]")
    _check_models(rep, task, models / "m22")


def check_31(rep: Report, sub: Path, models: Path, m3: Path) -> None:
    """3.1 identity.csv and retrieval.csv."""
    task = "3.1"
    arc = _rows(m3 / "archive.csv")
    gal = {r["id"]: r["subject"] for r in arc if r["split"] == "test" and r["role"] == "gallery"}
    p = sub / "identity.csv"
    rep.need(task, p.exists(), f"missing {p}")
    if p.exists():
        t = m3 / "templates" / "identity.csv"
        rep.need(task, _header(p) == _header(t), "identity.csv header differs")
        rs = _rows(p)
        rep.need(task, [r["query_id"] for r in rs] == [r["query_id"] for r in _rows(t)], "identity.csv query order differs")
        rep.need(task, all(r["predicted_subject"] in set(gal.values()) for r in rs), "identity.csv subject outside test gallery")
    p = sub / "retrieval.csv"
    rep.need(task, p.exists(), f"missing {p}")
    if p.exists():
        t = m3 / "templates" / "retrieval.csv"
        rep.need(task, _header(p) == _header(t), "retrieval.csv header differs")
        rs = _rows(p)
        rep.need(task, [(r["query_id"], r["rank"]) for r in rs] == [(r["query_id"], r["rank"]) for r in _rows(t)], "retrieval.csv query/rank order differs")
        by: dict[str, list[dict]] = {}
        for r in rs:
            by.setdefault(r["query_id"], []).append(r)
        for q, lst in by.items():
            ids = [r["archive_id"] for r in lst]
            s = [float(r["similarity"]) for r in lst]
            rep.need(task, len(set(ids)) == 10 and all(i in gal for i in ids), f"{q}: ids not 10 distinct test gallery windows")
            rep.need(task, all(math.isfinite(x) for x in s) and all(a >= b for a, b in zip(s, s[1:])), f"{q}: similarity not finite non-increasing")
    _check_models(rep, task, models / "m31")


def check_32(rep: Report, sub: Path, models: Path, m3: Path) -> None:
    """3.2 synthetic.npz, synthetic.csv and dream.mp4."""
    task = "3.2"
    p = sub / "synthetic.npz"
    rep.need(task, p.exists(), f"missing {p}")
    if p.exists():
        with np.load(p, allow_pickle=False) as d:
            rep.need(task, {"x", "states", "fs", "channels", "seed"} <= set(d.files), f"synthetic.npz keys {d.files}")
            x = d["x"]
            rep.need(task, x.dtype == np.float32 and x.shape == (3, 2, 55, 10, 250), f"x {x.dtype} {x.shape}")
            rep.need(task, bool(np.isfinite(x).all()), "x not finite")
            rep.need(task, [str(s) for s in d["states"]] == ["rest", "focus"], "states order")
            rep.need(task, int(d["fs"]) == 125, "fs")
            st = _rows(m3 / "states.csv")[0]["window_id"]
            with np.load(m3 / "data" / f"{st}.npz", allow_pickle=False) as ref:
                rep.need(task, [str(c) for c in d["channels"]] == [str(c) for c in ref["channels"]], "channels differ from states scheme")
            flat = x.reshape(-1, 10, 250)
            dup = len({hash(w.tobytes()) for w in flat}) != len(flat)
            rep.need(task, not dup, "duplicate synthetic windows")
    p = sub / "synthetic.csv"
    if p.exists():
        rep.need(task, _header(p) == _header(m3 / "templates" / "synthetic.csv"), "synthetic.csv header differs")
    else:
        rep.note(task, "synthetic.csv absent (optional)")
    p = sub / "dream.mp4"
    rep.need(task, p.exists(), f"missing {p}")
    if p.exists():
        _check_video(rep, task, p, True, None)
    _check_models(rep, task, models / "m32")


def _check_models(rep: Report, task: str, folder: Path) -> None:
    """Every joblib file in the model folder loads; JSON parameter files parse."""
    if not folder.exists():
        rep.need(task, False, f"missing model folder {folder}")
        return
    import joblib
    files = sorted(folder.glob("*"))
    rep.need(task, bool(files), f"empty model folder {folder}")
    for f in files:
        try:
            if f.suffix == ".joblib":
                joblib.load(f)
            elif f.suffix == ".json":
                json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            rep.need(task, False, f"{f.name} does not load: {e!r}")


def check_manifests(rep: Report, out: Path) -> None:
    """Compare manifest hashes of final runs with current files."""
    for m in sorted((out / "manifests").glob("*.json")):
        rec = json.loads(m.read_text(encoding="utf-8"))
        for path, digest in rec.get("outputs", {}).items():
            ok = Path(path).exists() and sha256(Path(path)) == digest
            rep.need("manifests", ok, f"{m.stem}: {path} changed or missing since the final run")
        rep.note("manifests", f"{m.stem}: finished {rec.get('finished')}, test signals read {rec.get('test_signals_read')}")


def check_report(rep: Report, out: Path) -> None:
    """The Word report exists, opens as a ZIP and has no template brackets left."""
    docs = sorted(d for d in (out / "report").glob("*.docx") if not d.name.startswith("~$")) if (out / "report").exists() else []
    if not docs:
        rep.note("report", "no report/*.docx yet")
        return
    for d in docs:
        try:
            with zipfile.ZipFile(d) as z:
                xml = z.read("word/document.xml").decode("utf-8", "ignore")
            rep.note("report", f"{d.name}: {xml.count('[')} '[' characters left")
        except Exception as e:
            rep.need("report", False, f"{d.name}: not a valid DOCX: {e!r}")


def check_submission(out: Path, m1: Path | None, m2: Path | None, m3: Path | None) -> dict:
    """Run all checks for which module folders are given."""
    out = Path(out).resolve()
    sub, models = out / "submission", out / "models"
    rep = Report()
    if m1:
        check_m1(rep, sub, Path(m1).expanduser().resolve())
    if m2:
        check_21(rep, sub, models, Path(m2).expanduser().resolve())
        check_22(rep, sub, models, Path(m2).expanduser().resolve())
    if m3:
        check_31(rep, sub, models, Path(m3).expanduser().resolve())
        check_32(rep, sub, models, Path(m3).expanduser().resolve())
    check_manifests(rep, out)
    check_report(rep, out)
    return rep.as_dict()
