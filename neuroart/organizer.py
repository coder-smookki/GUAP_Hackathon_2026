"""Access to the organizer's shared model code without import-name clashes.

Modules 2 and 3 each ship a ``common.py``. It is loaded from an explicit path
under a module-specific name, so the two copies and the organizer ``starter.py``
never shadow each other or this package.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType



def load_common(module_dir: str | Path) -> ModuleType:
    """Import ``common.py`` of the given module folder under a unique name."""
    path = Path(module_dir).resolve() / "common.py"
    tag = hashlib.sha256(str(path).encode()).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(f"organizer_common_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "features") or not hasattr(mod, "model"):
        raise ImportError(f"{path} lacks features() or model()")
    return mod


def common_digest(module_dir: str | Path) -> str:
    """SHA256 of the organizer ``common.py`` for run records."""
    return hashlib.sha256((Path(module_dir).resolve() / "common.py").read_bytes()).hexdigest()
