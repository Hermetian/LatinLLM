"""
Guards that requirements.txt stays in sync with what the scripts actually import.

The bug this pins: ``pandas`` and ``huggingface_hub`` were imported by
``prepare_dataset.py`` but absent from requirements.txt, so a fresh
``pip install -r requirements.txt`` followed by ``prepare_dataset.py`` crashed
with ``ModuleNotFoundError``. Rather than hard-code a dependency list (which
silently rots), this AST-scans every script for its third-party imports —
including the lazy imports nested inside functions — and asserts each is
declared. Add a new third-party import to a script and forget requirements.txt,
and this test fails.
"""

import ast
import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"


def _normalize(name: str) -> str:
    """Distribution/​import names compare case-insensitively with - == _."""
    return name.lower().replace("-", "_")


def _declared_packages() -> set:
    """Top-level package names declared in requirements.txt (specifiers stripped)."""
    names = set()
    for raw in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()  # drop comments
        if not line:
            continue
        # "pandas>=1.5.0", "foo[extra]==1.0", "bar~=2" -> "pandas"/"foo"/"bar".
        name = re.split(r"[<>=!~;\[ ]", line, maxsplit=1)[0].strip()
        if name:
            names.add(_normalize(name))
    return names


def _imported_thirdparty_packages() -> set:
    """Top-level modules imported anywhere under scripts/, minus stdlib & local."""
    local_modules = {p.stem for p in SCRIPTS_DIR.glob("*.py")}
    stdlib = set(sys.stdlib_module_names)

    imported = set()
    for path in SCRIPTS_DIR.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])

    return {_normalize(m) for m in imported - local_modules - stdlib}


def test_every_thirdparty_import_is_declared():
    """No script may import a third-party package that requirements.txt omits."""
    declared = _declared_packages()
    imported = _imported_thirdparty_packages()
    missing = imported - declared
    assert not missing, (
        "scripts/ import third-party packages not in requirements.txt: "
        f"{sorted(missing)} (declared: {sorted(declared)})"
    )


def test_pandas_and_hf_hub_are_declared():
    """Targeted regression pin for the specific install-crash bug that was fixed."""
    declared = _declared_packages()
    assert "pandas" in declared
    assert "huggingface_hub" in declared


def test_scan_finds_the_lazy_imports():
    """Sanity-check the scanner sees imports nested inside functions (e.g. the
    lazy ``import pandas`` in prepare_dataset.download_dataset), not just
    module-level ones — otherwise the sync guard above would be hollow."""
    imported = _imported_thirdparty_packages()
    assert "pandas" in imported
    assert "huggingface_hub" in imported
