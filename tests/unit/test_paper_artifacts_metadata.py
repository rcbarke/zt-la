"""Unit tests for scripts/11_make_paper_artifacts.py::_build_metadata.

These tests pin the filename-resolution contract of the metadata
builder. The on-disk ``tables_metadata.json::files`` block records
each artifact under its actual on-disk filename (e.g.
``discussion_metrics.json``), NOT the emit-pipeline dict key (e.g.
``discussion_metrics``). The G8 acceptance gate
(``scripts/infra/validate_asr.sh``) resolves the names in this block
against the actual artifacts on disk, so a mismatch produces the
diagnostic ``G8 FAIL: metadata names discussion_metrics but file is
absent`` -- which is exactly how the Sprint-10-Phase-D-bundle-v1
defect surfaced on the workstation.

Test organization
-----------------
* ``test_single_file_string_sha_records_real_filename`` -- the
  regression test for the v1 defect. Builds a synthetic emit_results
  matching the discussion_metrics shape, calls _build_metadata,
  asserts the ``.json`` extension lands in the files block.
* ``test_multi_file_dict_sha_records_real_filenames`` -- matches the
  dataset_description shape. Pinned for symmetry with the single-file
  case.
* ``test_object_result_records_real_filenames`` -- matches the
  TableEmitResult shape (the table_1/2/3 emit results). Pinned for
  symmetry.
* ``test_every_recorded_filename_has_extension`` -- the broad
  property test: every key in the emitted files block must contain
  a ``.`` (a filename without an extension is the bug shape).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# The driver script's filename starts with a digit, which makes it
# impossible to import via the standard ``import`` mechanism. Use
# ``importlib.util.spec_from_file_location`` to load it under a
# python-identifier-safe alias.
_DRIVER_PATH = _REPO_ROOT / "scripts" / "11_make_paper_artifacts.py"
_spec = importlib.util.spec_from_file_location("_phase_c_driver_for_metadata_tests", _DRIVER_PATH)
assert _spec is not None and _spec.loader is not None
_driver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_driver)

_build_metadata = _driver._build_metadata


@pytest.fixture
def release_block() -> dict[str, Any]:
    return {
        "manifest_sha256": "0" * 64,
        "short_sha": "024cef5d5033",
        "sweep_name": "v1",
        "schema_version": "1.4",
        "n_scenarios": 13443,
        "frozen_at": "2026-05-15T00:00:00Z",
    }


def test_single_file_string_sha_records_real_filename(
    tmp_path: Path, release_block: dict[str, Any]
) -> None:
    """Regression test for the Sprint 10 Phase D defect.

    When an emit_results entry has a single-file dict shape -- a
    ``path`` field plus a string ``sha256`` -- the metadata must
    record the on-disk filename (from the ``path``), not the
    emit-pipeline dict key.

    Pre-fix behavior: ``files["discussion_metrics"]`` (no extension);
    G8 reports ``metadata names discussion_metrics but file is absent``.

    Post-fix behavior: ``files["discussion_metrics.json"]`` (the
    actual on-disk filename); G8 resolves it correctly.
    """
    dm_path = tmp_path / "discussion_metrics.json"
    dm_path.write_text("{}", encoding="utf-8")
    emit_results: dict[str, Any] = {
        "discussion_metrics": {
            "path": dm_path,
            "sha256": "a" * 64,
        }
    }

    md = _build_metadata(
        emit_results=emit_results,
        release_block=release_block,
        seed=19,
        schema_version="p4s10.v1",
    )

    files = md["files"]
    assert "discussion_metrics.json" in files, (
        f"metadata did not record the .json extension; got keys: "
        f"{sorted(files.keys())}. This is the Sprint 10 Phase D bundle v1 "
        f"defect that produced 'G8 FAIL: metadata names discussion_metrics "
        f"but file is absent' on the workstation."
    )
    assert "discussion_metrics" not in files, (
        "metadata recorded the bare dict key as a filename; this would "
        "fail G8 because no file named 'discussion_metrics' (without "
        ".json) exists on disk"
    )
    assert files["discussion_metrics.json"]["sha256"] == "a" * 64


def test_multi_file_dict_sha_records_real_filenames(
    tmp_path: Path, release_block: dict[str, Any]
) -> None:
    """Multi-file dict-sha shape (dataset_description / axes_table).

    The pre-fix code already handled this branch correctly via
    ``result["paths"][fmt]``; this test pins the contract so a future
    refactor cannot regress it.
    """
    desc_tex = tmp_path / "dataset_description.tex"
    desc_md = tmp_path / "dataset_description.md"
    axes_csv = tmp_path / "dataset_axes_table.csv"
    for p in (desc_tex, desc_md, axes_csv):
        p.write_text("placeholder", encoding="utf-8")

    emit_results: dict[str, Any] = {
        "dataset_description": {
            "paths": {
                "tex": desc_tex,
                "md": desc_md,
                "axes_csv": axes_csv,
            },
            "sha256": {
                "tex": "b" * 64,
                "md": "c" * 64,
                "axes_csv": "d" * 64,
            },
            "n_axes": 10,
        }
    }
    md = _build_metadata(
        emit_results=emit_results,
        release_block=release_block,
        seed=19,
        schema_version="p4s10.v1",
    )
    files = md["files"]
    assert "dataset_description.tex" in files
    assert "dataset_description.md" in files
    assert "dataset_axes_table.csv" in files
    # The dict-key form must NOT appear -- only the resolved filenames.
    assert "dataset_description.tex" in files
    assert "tex" not in files
    assert "md" not in files
    assert files["dataset_description.tex"]["sha256"] == "b" * 64
    assert files["dataset_axes_table.csv"]["sha256"] == "d" * 64


def test_object_result_records_real_filenames(
    release_block: dict[str, Any],
) -> None:
    """TableEmitResult-shaped results (the table_1/2/3 emit results).

    These have a ``stem`` attribute (e.g. ``table_1_attack_success_
    contrasts``) and a ``sha256`` dict keyed by format. The metadata
    builder synthesizes the filename as ``{stem}.{fmt}``.
    """

    class _FakeTableEmitResult:
        def __init__(self, stem: str, sha256: dict[str, str]) -> None:
            self.stem = stem
            self.sha256 = sha256
            self.n_rows = 70  # mirror the real TableEmitResult shape

    emit_results: dict[str, Any] = {
        "table_1": _FakeTableEmitResult(
            stem="table_1_attack_success_contrasts",
            sha256={"csv": "e" * 64, "tex": "f" * 64, "md": "1" * 64},
        ),
    }
    md = _build_metadata(
        emit_results=emit_results,
        release_block=release_block,
        seed=19,
        schema_version="p4s10.v1",
    )
    files = md["files"]
    assert "table_1_attack_success_contrasts.csv" in files
    assert "table_1_attack_success_contrasts.tex" in files
    assert "table_1_attack_success_contrasts.md" in files
    assert files["table_1_attack_success_contrasts.csv"]["sha256"] == "e" * 64


def test_every_recorded_filename_has_extension(
    tmp_path: Path, release_block: dict[str, Any]
) -> None:
    """Broad property test: every key in the files block must contain
    a ``.`` (i.e. be a real filename with an extension).

    The Sprint 10 Phase D bundle v1 defect violated this property by
    recording ``discussion_metrics`` (no extension) as a filename.
    This test pins the property so any future emit_results shape
    that produces a bare-key entry surfaces here as a unit-test
    failure rather than as a G8 runtime failure on the workstation.

    The synthetic emit_results below combines all three shapes
    (object result, single-file dict, multi-file dict) into one
    pipeline run -- the same combination the real Phase C driver
    produces.
    """

    class _FakeTableEmitResult:
        def __init__(self, stem: str, sha256: dict[str, str]) -> None:
            self.stem = stem
            self.sha256 = sha256

    dm_path = tmp_path / "discussion_metrics.json"
    desc_tex = tmp_path / "dataset_description.tex"
    for p in (dm_path, desc_tex):
        p.write_text("placeholder", encoding="utf-8")

    emit_results: dict[str, Any] = {
        "table_1": _FakeTableEmitResult(
            stem="table_1_attack_success_contrasts",
            sha256={"csv": "a" * 64, "tex": "b" * 64, "md": "c" * 64},
        ),
        "table_2": _FakeTableEmitResult(
            stem="table_2_multiue_jain_fairness",
            sha256={"csv": "d" * 64, "tex": "e" * 64, "md": "f" * 64},
        ),
        "table_3": _FakeTableEmitResult(
            stem="table_3_rue_waste_across_threats",
            sha256={"csv": "1" * 64, "tex": "2" * 64, "md": "3" * 64},
        ),
        "dataset_description": {
            "paths": {"tex": desc_tex},
            "sha256": {"tex": "4" * 64},
        },
        "discussion_metrics": {
            "path": dm_path,
            "sha256": "5" * 64,
        },
    }
    md = _build_metadata(
        emit_results=emit_results,
        release_block=release_block,
        seed=19,
        schema_version="p4s10.v1",
    )
    files = md["files"]
    bare_keys = [k for k in files if "." not in k]
    assert not bare_keys, (
        f"the following metadata keys are bare names without "
        f"extensions: {bare_keys}. Each must be the actual on-disk "
        f"filename (e.g. 'discussion_metrics.json') so the G8 gate "
        f"can resolve it against the workstation tree."
    )


def test_files_block_is_sorted(tmp_path: Path, release_block: dict[str, Any]) -> None:
    """The files block is sorted by key so the metadata serializes
    byte-stably across runs. This is a byte-equality property the
    G9 acceptance gate relies on.
    """
    dm_path = tmp_path / "discussion_metrics.json"
    dm_path.write_text("{}", encoding="utf-8")
    emit_results: dict[str, Any] = {
        # Deliberately disorder the emit_results so we can verify the
        # sorter does its job. Python dicts preserve insertion order
        # since 3.7, so without an explicit sort the files block would
        # appear in insertion order.
        "zzz_late": {"path": tmp_path / "zzz_late.txt", "sha256": "1" * 64},
        "aaa_early": {"path": tmp_path / "aaa_early.txt", "sha256": "2" * 64},
    }
    md = _build_metadata(
        emit_results=emit_results,
        release_block=release_block,
        seed=19,
        schema_version="p4s10.v1",
    )
    keys = list(md["files"].keys())
    assert keys == sorted(keys), f"files block not sorted: {keys}"
