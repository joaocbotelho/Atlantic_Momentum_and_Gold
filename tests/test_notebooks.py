"""The committed notebooks must be exactly what tools/build_notebook.py
produces from the current engine code (so notebook and app never diverge)."""
import sys
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_notebook  # noqa: E402


@pytest.mark.parametrize("name", list(build_notebook.NOTEBOOKS))
def test_notebook_is_up_to_date(name):
    committed = nbformat.read(ROOT / "notebooks" / name, as_version=4)
    fresh = build_notebook.build(name)
    committed_src = [c.source for c in committed.cells]
    fresh_src = [c.source for c in fresh.cells]
    assert committed_src == fresh_src, (
        f"{name} is out of date: run `python tools/build_notebook.py`"
    )


@pytest.mark.parametrize("name", list(build_notebook.NOTEBOOKS))
def test_engine_cells_match_engine_files(name):
    nb = build_notebook.build(name)
    for cell in nb.cells:
        if cell.source.startswith("%%writefile psi_top5/"):
            first, _, body = cell.source.partition("\n")
            path = ROOT / first.split()[1]
            assert body == path.read_text(encoding="utf-8"), path
