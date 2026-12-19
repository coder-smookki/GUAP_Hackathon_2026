"""Offline checker of the submission folder against the organizer formats.

It reads only the produced files, the organizer CSV templates and metadata
tables, never the test signals. Media files are probed with ffprobe; models are
loaded back with joblib; manifests written by the final-run guard are compared
with the current file hashes.

Two modes exist. The default intermediate check reports a missing or unfilled
Word report only as a note. The hand-in readiness check (``ready=True``, CLI
``check --ready``) turns a missing report, unfilled template fields, a draft
mark, missing module folders, missing final-run manifests and repeated final
runs into errors. The report is read with the standard library only: text runs
are joined inside each paragraph and each table cell before searching, Word
lock files (``~$*.docx``) are skipped, and template slots such as
``[НЕ ЗАПОЛНЕНО: ФИО]`` are told apart from ordinary brackets such as
``[8, 13) Гц`` or a citation ``[1]``.
"""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
import wave
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from .guard import sha256

STATES3 = {"rest", "focus", "movie"}
FINAL_TASKS = ("m1", "m21", "m22", "m31", "m32", "dream")

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_TEXT_PARTS = re.compile(r"word/(document|header\d*|footer\d*|footnotes|endnotes)\.xml")
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))
_MARKERS_ANYCASE = re.compile(r"не\s*заполнено|удалите\s+эту\s+подсказку", re.IGNORECASE)
_MARKERS_UPPER = re.compile(r"ЗАПОЛНИТ[ЬЕ]|ВСТАВИТЬ|ЧЕРНОВИК")
_SLOT = re.compile(r"\[([^\[\]]{0,300})\]")
_SLOT_WORDS = re.compile(
    r"^\s*(не\s*заполнено|заполн|укажите|опишите|вставьте|сформулируйте|сопоставьте|объясните|покажите|"
    r"подведите|предложите|введите|впишите|напишите|добавьте|приложите|название|фио|ф\.\s*и\.\s*о|фамилия|"
    r"имя\b|группа|номер\s+группы|вклад|подпись|место\s+для|team\s+name|name\b|insert|your\b)", re.IGNORECASE)
_SLOT_ANYWHERE = re.compile(r"\bФИО\b|заполн", re.IGNORECASE)
_EMPTY_QUOTES = re.compile(r"«[\s_.…]*»")
_FILL_LINE = re.compile(r"_{4,}")
_FIELD_LABEL = (r"название\s+команды|команда|ф\.?\s*и\.?\s*о\.?|участник(?:\s*№?\s*\d)?|учебная\s+группа|группа|"
                r"индивидуальный\s+вклад|вклад(?:\s+в\s+работу)?|совместная\s+работа|общие\s+этапы")
_EMPTY_FIELD = re.compile(rf"^\s*({_FIELD_LABEL})\s*[:：]\s*[_.…\s-]*$", re.IGNORECASE)
_TABLE_LABEL = re.compile(rf"^\s*({_FIELD_LABEL})\s*:?\s*$", re.IGNORECASE)
_TEAM_HEADER = re.compile(r"участник|\bф\.?\s*и\.?\s*о\b|групп|вклад", re.IGNORECASE)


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


def _manifest_dir(out: Path) -> Path:
    """Manifest folder of an output root (``manifests``) or of a hand-in copy (``records/manifests``)."""
    for cand in (out / "manifests", out / "records" / "manifests"):
        if cand.is_dir():
            return cand
    return out / "manifests"


def _local_output(out: Path, recorded: str) -> Path:
    """Path to hash for one manifest output.

    Inside the original output root the recorded path is used. For a copy (a
    hand-in folder) the file under the copy's ``submission/`` or ``models/`` is
    used, so a file missing from the copy is reported even when the original
    still exists.
    """
    p = Path(recorded)
    if p.resolve().is_relative_to(Path(out).resolve()):
        return p
    parts = p.parts
    idx = [i for i, part in enumerate(parts) if part in ("submission", "models")]
    return Path(out).joinpath(*parts[idx[-1]:]) if idx else p


def check_manifests(rep: Report, out: Path, ready: bool = False) -> None:
    """Compare manifest hashes of final runs with current files.

    Output paths recorded in a manifest are absolute; when the checked folder
    holds a copy (a hand-in folder), the copy under ``submission/`` or
    ``models/`` is compared instead. In readiness mode every final task must
    have a manifest and exactly one successful entry in ``test_access.jsonl``.
    """
    mdir = _manifest_dir(out)
    found = sorted(mdir.glob("*.json")) if mdir.is_dir() else []
    for m in found:
        rec = json.loads(m.read_text(encoding="utf-8"))
        for path, digest in rec.get("outputs", {}).items():
            local = _local_output(out, path)
            ok = local.exists() and sha256(local) == digest
            rep.need("manifests", ok, f"{m.stem}: {local} changed or missing since the final run")
        rep.note("manifests", f"{m.stem}: finished {rec.get('finished')}, test signals read {rec.get('test_signals_read')}, code {rec.get('environment', {}).get('code')}")
    if not ready:
        return
    have = {m.stem for m in found}
    for task in FINAL_TASKS:
        rep.need("manifests", task in have, f"{task}: no final-run manifest in {mdir}")
    log = next((p for p in (out / "test_access.jsonl", out / "records" / "test_access.jsonl") if p.exists()), None)
    rep.need("manifests", log is not None, "test_access.jsonl not found")
    if log is None:
        return
    runs: dict[str, int] = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("ok"):
                runs[rec.get("task")] = runs.get(rec.get("task"), 0) + 1
    for task in FINAL_TASKS:
        rep.need("manifests", runs.get(task, 0) == 1, f"{task}: {runs.get(task, 0)} successful final runs in {log.name}, expected 1")


def _clean(text: str) -> str:
    """Normalise spaces and drop invisible characters Word may insert between letters."""
    return re.sub(r"[ \t\u00a0\u2007\u202f]+", " ", text.translate(_INVISIBLE)).strip()


def _paragraph_text(el) -> str:
    """Join all text runs of one paragraph, without text of nested text boxes."""
    parts: list[str] = []

    def walk(node) -> None:
        """Collect visible text in document order."""
        for child in node:
            tag = child.tag
            if tag in (_W + "p", _W + "txbxContent"):
                continue
            if tag == _W + "t":
                parts.append(child.text or "")
            elif tag in (_W + "tab", _W + "br", _W + "cr"):
                parts.append(" ")
            elif tag == _W + "noBreakHyphen":
                parts.append("-")
            else:
                walk(child)

    walk(el)
    return _clean("".join(parts))


def _collect(node, texts: list[str], tables: list[list[list[str | None]]]) -> None:
    """Gather paragraph texts, joined table cell texts and table grids below one XML node.

    A cell that continues a vertical merge is stored as ``None`` in the grid.
    """
    for child in node:
        if child.tag == _W + "p":
            texts.append(_paragraph_text(child))
            for box in child.iter(_W + "txbxContent"):
                _collect(box, texts, tables)
        elif child.tag == _W + "tbl":
            grid = []
            for tr in child.findall(_W + "tr"):
                row = []
                for tc in tr.findall(_W + "tc"):
                    inner: list[str] = []
                    _collect(tc, inner, tables)
                    cell = _clean(" ".join(t for t in inner if t))
                    merge = tc.find(f"{_W}tcPr/{_W}vMerge")
                    continued = merge is not None and merge.get(_W + "val", "continue") == "continue"
                    row.append(None if continued and not cell else cell)
                    texts.append(cell)
                grid.append(row)
            tables.append(grid)
        else:
            _collect(child, texts, tables)


def read_docx(path: Path) -> dict:
    """Read a DOCX with the standard library.

    Returns ``texts`` (one string per paragraph and per table cell, runs
    joined), ``tables`` (rows of cell texts) and ``placeholder_controls`` (Word
    content controls still showing their placeholder text). Body, headers,
    footers, footnotes and endnotes are read.
    """
    texts: list[str] = []
    tables: list[list[list[str | None]]] = []
    controls = 0
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if _TEXT_PARTS.fullmatch(n)]
        if "word/document.xml" not in names:
            raise KeyError("word/document.xml missing")
        for name in sorted(names, key=lambda n: n != "word/document.xml"):
            root = ElementTree.fromstring(z.read(name))
            _collect(root, texts, tables)
            controls += sum(1 for pr in root.iter(_W + "sdtPr") if pr.find(_W + "showingPlcHdr") is not None)
    return {"texts": texts, "tables": tables, "placeholder_controls": controls}


def _slot_is_placeholder(content: str) -> bool:
    """True for template slots like ``[ФИО]`` or ``[...]``, false for intervals, units and citations."""
    bare = re.sub(r"[\s._…\-–—]", "", content)
    if not bare:
        return True
    return bool(_SLOT_WORDS.match(content) or _SLOT_ANYWHERE.search(content))


def report_problems(doc: dict) -> list[str]:
    """List unfilled fields found in the text read by :func:`read_docx`, one entry per paragraph, cell or table row."""
    found: list[str] = []
    for text in doc["texts"]:
        if not text:
            continue
        hits = [m.group(0) for m in _MARKERS_ANYCASE.finditer(text)]
        hits += [m.group(0) for m in _MARKERS_UPPER.finditer(text)]
        hits += [f"[{m.group(1)}]" for m in _SLOT.finditer(text) if _slot_is_placeholder(m.group(1))]
        if _EMPTY_QUOTES.search(text):
            hits.append("empty «»")
        if _FILL_LINE.search(text):
            hits.append("blank ____ line")
        m = _EMPTY_FIELD.match(text)
        if m:
            hits.append(f"empty field '{m.group(1)}'")
        if hits:
            found.append(f"{'; '.join(h[:60] for h in dict.fromkeys(hits))} in: {text[:120]}")
    for grid in doc["tables"]:
        if not grid:
            continue
        header = [c or "" for c in grid[0]]
        if any(_TEAM_HEADER.search(c) for c in header) and len(grid) > 1:
            for i, row in enumerate(grid[1:], start=2):
                if all(c == "" for c in row):
                    found.append(f"team table row {i} is empty (header: {' | '.join(header)})")
                    continue
                for j, cell in enumerate(row):
                    if cell == "" and j < len(header) and header[j]:
                        found.append(f"team table row {i}: empty cell under '{header[j]}'")
        for row in grid:
            if len(row) >= 2 and row[0] and _TABLE_LABEL.match(row[0]) and all(c == "" for c in row[1:]):
                found.append(f"empty field '{row[0]}' in a table")
    if doc["placeholder_controls"]:
        found.append(f"{doc['placeholder_controls']} Word content controls still show placeholder text")
    return found


def check_report(rep: Report, out: Path, ready: bool = False) -> None:
    """Check the Word report in ``out/report``.

    Intermediate mode (default): a missing DOCX and unfilled fields are notes.
    Readiness mode: exactly one DOCX must exist and it must have no template
    slots, no ``НЕ ЗАПОЛНЕНО``/``ЗАПОЛНИТЬ`` markers, no draft mark and no empty
    team fields. A file that is not a valid DOCX is an error in both modes.
    """
    folder = out / "report"
    docs = sorted(d for d in folder.glob("*.docx") if not d.name.startswith("~$")) if folder.is_dir() else []
    flag = (lambda msg: rep.need("report", False, msg)) if ready else (lambda msg: rep.note("report", msg))
    if not docs:
        flag(f"no report DOCX in {folder}")
        return
    if ready and len(docs) > 1:
        flag(f"expected one report DOCX, found {len(docs)}: {[d.name for d in docs]}")
    for d in docs:
        try:
            doc = read_docx(d)
        except Exception as e:
            rep.need("report", False, f"{d.name}: not a valid DOCX: {e!r}")
            continue
        problems = report_problems(doc)
        rep.note("report", f"{d.name}: {len(problems)} unfilled fields or template marks")
        for msg in problems:
            flag(f"{d.name}: {msg}")
        pdf = d.with_suffix(".pdf")
        if not pdf.exists():
            rep.note("report", f"{d.name}: no PDF copy {pdf.name}")
        elif pdf.stat().st_mtime < d.stat().st_mtime:
            rep.note("report", f"{pdf.name} is older than {d.name}; export the PDF again")


def check_submission(out: Path, m1: Path | None, m2: Path | None, m3: Path | None, ready: bool = False) -> dict:
    """Run all checks for which module folders are given.

    ``ready=False`` is the intermediate check. ``ready=True`` is the hand-in
    readiness check: all three module folders are required, and report and
    manifest gaps become errors.
    """
    out = Path(out).resolve()
    sub, models = out / "submission", out / "models"
    rep = Report()
    if ready:
        for name, folder in (("m1", m1), ("m2", m2), ("m3", m3)):
            rep.need("ready", folder is not None, f"--{name} module folder is required for the readiness check")
    if m1:
        check_m1(rep, sub, Path(m1).expanduser().resolve())
    if m2:
        check_21(rep, sub, models, Path(m2).expanduser().resolve())
        check_22(rep, sub, models, Path(m2).expanduser().resolve())
    if m3:
        check_31(rep, sub, models, Path(m3).expanduser().resolve())
        check_32(rep, sub, models, Path(m3).expanduser().resolve())
    check_manifests(rep, out, ready)
    check_report(rep, out, ready)
    result = rep.as_dict()
    result["mode"] = "ready" if ready else "intermediate"
    return result
