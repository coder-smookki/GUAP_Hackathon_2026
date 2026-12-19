"""Tests of the Word report check and the hand-in readiness mode on generated DOCX files.

Every DOCX is built here with ``zipfile`` from a few lines of WordprocessingML,
so no organizer data and no real report are needed.
"""
from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from neuroart.check import FINAL_TASKS, Report, check_manifests, check_report, check_submission, read_docx, report_problems
from neuroart.guard import sha256

NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
CONTENT_TYPES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                 '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                 '<Default Extension="xml" ContentType="application/xml"/>'
                 '<Override PartName="/word/document.xml" '
                 'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>')


def para(*runs: str) -> str:
    """One paragraph whose text is split into the given runs, with proofing marks between them."""
    body = '<w:proofErr w:type="spellStart"/>'.join(f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{r}</w:t></w:r>' for r in runs)
    return f"<w:p>{body}</w:p>"


def table(rows: list[list[str]]) -> str:
    """A table; each cell is either plain text or ready paragraph XML starting with ``<w:p>``."""
    out = []
    for row in rows:
        cells = "".join(f"<w:tc>{c if c.startswith('<w:p>') else para(c) if c else '<w:p/>'}</w:tc>" for c in row)
        out.append(f"<w:tr>{cells}</w:tr>")
    return f"<w:tbl>{''.join(out)}</w:tbl>"


def make_docx(path: Path, body: str, parts: dict[str, str] | None = None) -> Path:
    """Write a minimal DOCX with the given body XML and optional extra XML parts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("word/document.xml", f'<?xml version="1.0" encoding="UTF-8"?><w:document {NS}><w:body>{body}</w:body></w:document>')
        for name, xml in (parts or {}).items():
            z.writestr(name, xml)
    return path


FILLED = (para("Команда «Тестовая команда»")
          + table([["Участник", "Учебная группа", "Вклад в работу"],
                   ["Иванов Иван Иванович", "1234", "Модуль 1"],
                   ["Петров Пётр Петрович", "1235", "Модули 2 и 3"]])
          + para("Совместно: проверка разбиений и подготовка защиты."))


def problems(body: str, parts: dict[str, str] | None = None) -> list[str]:
    """Problems found in a generated DOCX."""
    with tempfile.TemporaryDirectory() as t:
        return report_problems(read_docx(make_docx(Path(t) / "r.docx", body, parts)))


class PlaceholderTest(unittest.TestCase):
    """Real template slots are found, ordinary brackets are not."""

    def test_filled_report_is_clean(self):
        self.assertEqual(problems(FILLED), [])

    def test_marker_split_across_runs(self):
        found = problems(para("Команда «[НЕ ЗАПОЛ", "НЕНО: назв", "ание команды]»"))
        self.assertEqual(len(found), 1)
        self.assertIn("НЕ ЗАПОЛНЕНО", found[0])

    def test_upper_marker_split_across_runs(self):
        self.assertEqual(len(problems(para("Помощь при разработке: ЗАПОЛ", "НИТЬ после ответа"))), 1)

    def test_slot_split_inside_table_cell(self):
        cell = para("[Ф", "ИО]")
        found = problems(table([["Участник", "Учебная группа"], [cell, "1234"]]))
        self.assertEqual(len(found), 1)
        self.assertIn("[ФИО]", found[0])

    def test_slot_split_across_paragraphs_of_one_cell(self):
        cell = para("[название") + para("команды]")
        self.assertEqual(len(problems(table([["Команда", cell]]))), 1)

    def test_template_slots(self):
        for text in ("Команда «[название]»", "[Укажите, какие этапы команда выполнила совместно.]",
                     "[...]", "[ ]", "[…]", "[Вставьте рисунок и подпись.]", "[ФИО участника]"):
            self.assertEqual(len(problems(para(text))), 1, text)

    def test_legitimate_brackets(self):
        text = ("Сумма по [8, 13) Гц для альфа и [13, 30] Гц для бета, окно [0, 20) с, "
                "по данным [1] и [2, с. 5], единицы [мкВ²], см. [Wang et al., 2022].")
        self.assertEqual(problems(para(text)), [])

    def test_lowercase_prose_is_not_a_marker(self):
        self.assertEqual(problems(para("В отличие от черновика, здесь нужно заполнить таблицу признаков.")), [])

    def test_draft_mark(self):
        self.assertEqual(len(problems(para("ЧЕРНОВИК: поля команды не подтверждены"))), 1)

    def test_empty_labelled_fields(self):
        for text in ("ФИО: ________", "Команда:", "Учебная группа: ...", "Команда «»"):
            self.assertEqual(len(problems(para(text))), 1, text)

    def test_empty_team_table(self):
        found = problems(table([["Участник", "Учебная группа", "Вклад в работу"], ["", "", ""], ["Иванов И. И.", "", "Модуль 1"]]))
        self.assertEqual(len(found), 2)
        self.assertIn("row 2 is empty", found[0])
        self.assertIn("'Учебная группа'", found[1])

    def test_empty_value_in_label_table(self):
        self.assertEqual(len(problems(table([["Название команды", ""], ["Итог", "готово"]]))), 1)

    def test_vertical_merge_is_not_empty(self):
        merged = '<w:p/>'
        body = (f"<w:tbl><w:tr><w:tc>{para('Участник')}</w:tc><w:tc>{para('Вклад в работу')}</w:tc></w:tr>"
                f"<w:tr><w:tc>{para('Иванов И. И.')}</w:tc><w:tc><w:tcPr><w:vMerge w:val=\"restart\"/></w:tcPr>{para('Все модули')}</w:tc></w:tr>"
                f"<w:tr><w:tc>{para('Петров П. П.')}</w:tc><w:tc><w:tcPr><w:vMerge/></w:tcPr>{merged}</w:tc></w:tr></w:tbl>")
        self.assertEqual(problems(body), [])

    def test_header_part_is_read(self):
        header = f'<w:hdr {NS}>{para("[НЕ ЗАПОЛНЕНО: название команды]")}</w:hdr>'
        self.assertEqual(len(problems(FILLED, {"word/header1.xml": header})), 1)

    def test_content_control_placeholder(self):
        sdt = ('<w:sdt><w:sdtPr><w:showingPlcHdr/></w:sdtPr><w:sdtContent>'
               + para("Место для ввода текста.") + '</w:sdtContent></w:sdt>')
        self.assertEqual(len(problems(FILLED + sdt)), 1)


class ReportModeTest(unittest.TestCase):
    """Missing or unfilled report: note in the intermediate check, error in the readiness check."""

    def _run(self, out: Path, ready: bool) -> dict:
        """Run only the report check."""
        rep = Report()
        check_report(rep, out, ready)
        return rep.as_dict()["tasks"]["report"]

    def test_missing_report(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            loose = self._run(out, False)
            self.assertTrue(loose["ok"])
            self.assertTrue(any("no report DOCX" in n for n in loose["notes"]))
            strict = self._run(out, True)
            self.assertFalse(strict["ok"])
            self.assertTrue(any("no report DOCX" in p for p in strict["problems"]))

    def test_unfilled_report(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            make_docx(out / "report" / "r.docx", para("Команда «[НЕ ЗАПОЛНЕНО: название команды]»") + FILLED)
            self.assertTrue(self._run(out, False)["ok"])
            strict = self._run(out, True)
            self.assertFalse(strict["ok"])
            self.assertEqual(len(strict["problems"]), 1)

    def test_filled_report_with_word_lock_file(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            make_docx(out / "report" / "r.docx", FILLED)
            (out / "report" / "~$r.docx").write_bytes(b"\x00 lock file, not a zip")
            res = self._run(out, True)
            self.assertTrue(res["ok"], res)
            self.assertTrue(any("r.docx: 0 unfilled" in n for n in res["notes"]))

    def test_only_lock_file_counts_as_missing(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            (out / "report").mkdir()
            (out / "report" / "~$r.docx").write_bytes(b"lock")
            self.assertFalse(self._run(out, True)["ok"])

    def test_broken_docx_is_an_error_in_both_modes(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            (out / "report").mkdir()
            (out / "report" / "r.docx").write_bytes(b"not a zip")
            self.assertFalse(self._run(out, False)["ok"])
            self.assertFalse(self._run(out, True)["ok"])

    def test_two_reports_in_ready_mode(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            make_docx(out / "report" / "a.docx", FILLED)
            make_docx(out / "report" / "b.docx", FILLED)
            self.assertTrue(self._run(out, False)["ok"])
            self.assertFalse(self._run(out, True)["ok"])

    def test_ready_requires_module_folders(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            make_docx(out / "report" / "r.docx", FILLED)
            loose = check_submission(out, None, None, None)
            self.assertTrue(loose["ok"], loose)
            self.assertEqual(loose["mode"], "intermediate")
            strict = check_submission(out, None, None, None, ready=True)
            self.assertFalse(strict["ok"])
            self.assertEqual(len(strict["tasks"]["ready"]["problems"]), 3)


class ManifestReadyTest(unittest.TestCase):
    """Readiness needs one manifest and one successful final run per task; copies are hashed in place."""

    def _final_root(self, root: Path, runs: dict[str, int]) -> Path:
        """Artificial output root with one output file per task and the given number of successful runs."""
        out = root / "final"
        lines = []
        for task in FINAL_TASKS:
            f = out / "submission" / f"{task}.txt"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(task)
            rec = {"task": task, "ok": True, "finished": "2026-01-01T00:00:00+03:00", "test_signals_read": 0,
                   "environment": {"code": "0" * 40}, "outputs": {str(f.resolve()): sha256(f)}}
            (out / "manifests").mkdir(parents=True, exist_ok=True)
            (out / "manifests" / f"{task}.json").write_text(json.dumps(rec))
            lines += [json.dumps({"task": task, "ok": True})] * runs.get(task, 1)
        lines.append(json.dumps({"task": "m21", "ok": False, "error": "artificial failure"}))
        (out / "test_access.jsonl").write_text("\n".join(lines) + "\n")
        return out

    def _manifests(self, out: Path, ready: bool) -> dict:
        """Run only the manifest check."""
        rep = Report()
        check_manifests(rep, out, ready)
        return rep.as_dict()["tasks"]["manifests"]

    def test_complete_root(self):
        with tempfile.TemporaryDirectory() as t:
            out = self._final_root(Path(t), {})
            res = self._manifests(out, True)
            self.assertTrue(res["ok"], res)

    def test_repeated_final_run(self):
        with tempfile.TemporaryDirectory() as t:
            out = self._final_root(Path(t), {"m21": 2})
            self.assertTrue(self._manifests(out, False)["ok"])
            res = self._manifests(out, True)
            self.assertFalse(res["ok"])
            self.assertEqual(res["problems"], ["m21: 2 successful final runs in test_access.jsonl, expected 1"])

    def test_missing_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            out = self._final_root(Path(t), {})
            (out / "manifests" / "dream.json").unlink()
            res = self._manifests(out, True)
            self.assertFalse(res["ok"])
            self.assertTrue(any(p.startswith("dream: no final-run manifest") for p in res["problems"]))

    def test_handin_copy_is_checked_not_the_original(self):
        with tempfile.TemporaryDirectory() as t:
            out = self._final_root(Path(t), {})
            copy = Path(t) / "handin"
            (copy / "records").mkdir(parents=True)
            (copy / "records" / "manifests").mkdir()
            for m in (out / "manifests").glob("*.json"):
                (copy / "records" / "manifests" / m.name).write_text(m.read_text())
            (copy / "records" / "test_access.jsonl").write_text((out / "test_access.jsonl").read_text())
            (copy / "submission").mkdir()
            for f in (out / "submission").iterdir():
                (copy / "submission" / f.name).write_text(f.read_text())
            self.assertTrue(self._manifests(copy, True)["ok"])
            (copy / "submission" / "m31.txt").write_text("changed")
            res = self._manifests(copy, True)
            self.assertFalse(res["ok"])
            self.assertIn(str(copy / "submission" / "m31.txt"), res["problems"][0])
            (copy / "submission" / "m31.txt").unlink()
            res = self._manifests(copy, True)
            self.assertFalse(res["ok"])
            self.assertIn(str(copy / "submission" / "m31.txt"), res["problems"][0])
            self.assertTrue((out / "submission" / "m31.txt").exists())


if __name__ == "__main__":
    unittest.main()
