"""Tests for ``scripts/10_make_paper_figures.py``.

Sprint 11 cleanup: pre-Sprint-11 byte-equality, v95 archive, fig_3a,
and fig_3d coverage has been removed. Crypto stamping was stripped
from the paper-artifact tree; the dataset itself is the only
crypto-signed surface in the repository.

What's left here: smoke tests that the script's argparse surface
and figure-builder dispatch table are intact, and that the no-emit
mode does not write to disk.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCRIPT = _REPO_ROOT / "scripts" / "10_make_paper_figures.py"


def test_script_exists() -> None:
    assert _SCRIPT.is_file()


def test_help_lists_known_figures() -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    out = result.stdout
    assert "--skip-fig-1" in out
    assert "--skip-fig-2" in out
    assert "--skip-fig-2-sup" in out


@pytest.mark.parametrize(
    "deleted_flag",
    [
        "--skip-3a",
        "--skip-3d",
        "--skip-3d-v95",
        "--skip-v95",
        "--check-bit-equality",
    ],
)
def test_deleted_flags_rejected(deleted_flag: str) -> None:
    """Sprint 11 cleanup deleted these CLI flags. Argparse should
    reject them as unknown.
    """
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), deleted_flag],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "unrecognized arguments" in result.stderr


def test_no_emit_does_not_touch_output_dir(tmp_path: Path) -> None:
    """--no-emit walks inputs but does not write."""
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    # Minimal input: an empty per_attack_metrics directory so the
    # source-record builder records the directory's presence without
    # erroring on JSON parsing.
    (in_dir / "per_attack_metrics").mkdir()
    out_dir = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--no-emit",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    # We pin the rc to 0; --no-emit is the safe path.
    assert result.returncode == 0, result.stderr
    # out_dir should not exist (no writes performed).
    assert not out_dir.exists() or not any(out_dir.iterdir())


def test_module_exposes_known_figure_builders() -> None:
    """The script's figure-builder dispatch table should expose
    ``make_fig_1``, ``make_fig_2``, ``make_fig_2_supplementary``
    (and the Phase 8 stubs ``make_fig_3b`` / ``make_fig_3c``), and
    should NOT expose the deleted pre-Sprint-11 ``make_fig_3a*``
    / ``make_fig_3d*`` builders.
    """
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("driver_10", _SCRIPT)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "make_fig_1")
        assert hasattr(mod, "make_fig_2")
        assert hasattr(mod, "make_fig_2_supplementary")
        assert hasattr(mod, "make_fig_3b")
        assert hasattr(mod, "make_fig_3c")
        for deleted in (
            "make_fig_3a_v95",
            "make_fig_3d_v95",
            "make_fig_3d",
        ):
            assert not hasattr(mod, deleted), f"script still exposes deleted symbol {deleted}"
    finally:
        import contextlib

        with contextlib.suppress(ValueError):
            sys.path.remove(str(_REPO_ROOT / "scripts"))
