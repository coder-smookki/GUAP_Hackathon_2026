"""Source rules: documentation only through docstrings, no line comments or task markers."""
from __future__ import annotations

import ast
import tokenize
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = sorted([*ROOT.glob("neuroart/*.py"), *ROOT.glob("tests/*.py")])


class StyleTest(unittest.TestCase):
    """Every Python source follows the documentation rules."""

    def test_no_line_comments(self):
        for path in SOURCES:
            with open(path, "rb") as f:
                comments = [t for t in tokenize.tokenize(f.readline) if t.type == tokenize.COMMENT]
            self.assertEqual(comments, [], f"{path.name} has comments at lines {[c.start[0] for c in comments]}")

    def test_no_todo(self):
        for path in SOURCES:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("TO" + "DO", text, path.name)
            self.assertNotIn("FIX" + "ME", text, path.name)

    def test_docstrings(self):
        for path in SOURCES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            self.assertIsNotNone(ast.get_docstring(tree), f"{path.name} lacks a module docstring")
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("test"):
                    if node.name.startswith("__") and node.name.endswith("__"):
                        continue
                    if isinstance(node, ast.FunctionDef) and node.name.startswith("_") and len(node.body) <= 2:
                        continue
                    self.assertIsNotNone(ast.get_docstring(node), f"{path.name}:{node.lineno} {node.name} lacks a docstring")


if __name__ == "__main__":
    unittest.main()
