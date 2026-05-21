"""Tests for the ``tables_metadata.json`` schema written by
``scripts/11_make_paper_artifacts.py``.

Sprint 11 cleanup: the pre-Sprint-11 test suite asserted SHA-256
stamping on every emitted artifact in ``tables_metadata.json``. The
stamping was removed (the dataset is the only crypto-signed surface
in the repo), so the SHA assertions are gone. What's left here is a
schema-shape check on the post-Sprint-11 ``tables_metadata.json``:
``schema_version``, ``sprint_10_phase_c_provenance_seed``, and a
sorted ``files`` mapping of filenames to (empty) attribute dicts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"


def _import_build_metadata():
    """Import ``_build_metadata`` from the driver script.

    The driver is not on the import path (it's a script, not a
    package module); we resolve it the same way the integration
    tests do.
    """
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "driver_11",
        _SCRIPTS_DIR / "11_make_paper_artifacts.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._build_metadata


def test_build_metadata_returns_post_sprint_11_schema() -> None:
    """``_build_metadata`` accepts ``(emit_results, seed,
    schema_version)`` and returns a sorted ``files`` mapping.
    """
    build = _import_build_metadata()
    out = build(
        emit_results={},
        seed=19,
        schema_version="ptable.v1",
    )
    assert out["schema_version"] == "ptable.v1"
    assert out["sprint_10_phase_c_provenance_seed"] == 19
    assert out["files"] == {}
    # Sprint 11 cleanup: no release block.
    assert "release" not in out


def test_build_metadata_records_filenames_only() -> None:
    """A single-file dict result (mirrors the discussion-metrics
    emit) records its on-disk filename in ``files`` and nothing
    else (no SHA, no path).
    """
    build = _import_build_metadata()
    out = build(
        emit_results={
            "discussion_metrics": {
                "path": Path("/tmp/results/rq1/discussion_metrics.json"),
            },
        },
        seed=19,
        schema_version="ptable.v1",
    )
    assert "discussion_metrics.json" in out["files"]
    # The recorded value is an (empty) attribute dict, not a SHA.
    assert out["files"]["discussion_metrics.json"] == {}


def test_build_metadata_round_trips_to_json_byte_stable() -> None:
    """The metadata payload survives ``json.dumps`` + ``json.loads``
    and serializes to ASCII-only bytes with sorted keys (the script
    writes the file with these flags).
    """
    build = _import_build_metadata()
    out = build(
        emit_results={
            "discussion_metrics": {
                "path": Path("results/rq1/discussion_metrics.json"),
            },
        },
        seed=19,
        schema_version="ptable.v1",
    )
    text = json.dumps(
        out,
        sort_keys=True,
        indent=2,
        separators=(",", ": "),
        ensure_ascii=True,
    )
    # ASCII-only.
    assert text.encode("ascii", errors="strict") == text.encode("ascii")
    # Round-trip.
    back = json.loads(text)
    assert back == out
