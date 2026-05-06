"""Phase 3 Sprint 7 -- manifest format unit tests.

Pins the v1 manifest schema as a contract: any change to the
shape of ``_write_manifest``'s output, the per-scenario summary
returned by ``_run_one_scenario``, or the new fields added in
Sprint 7 (``manifest_format_version``, ``shard_sha256``,
``slot_count``, ``scenario_tuple``) must update both this test
and ``check_dataset.py``'s ``load_manifest`` validator.

Tests work by calling ``_write_manifest`` against a hand-rolled
list of summaries (no live runner needed) and inspecting the
resulting JSON.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

_GENERATOR_PATH = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
_spec = importlib.util.spec_from_file_location("_generate_wheatley_csi", _GENERATOR_PATH)
assert _spec is not None and _spec.loader is not None
_gen_mod = importlib.util.module_from_spec(_spec)
# Register in sys.modules BEFORE exec_module so @dataclass-decorated
# classes can resolve their __module__ during class-body execution
# (CPython's dataclass machinery looks up cls.__module__ in
# sys.modules at decoration time; without this we crash with
# ``AttributeError: 'NoneType' object has no attribute '__dict__'``).
sys.modules["_generate_wheatley_csi"] = _gen_mod
_spec.loader.exec_module(_gen_mod)


def _summary(
    *,
    scenario_id: str,
    tier: str = "B",
    channel: str = "awgn",
    attack: str = "null",
    baseline: str = "olla",
    seed: int = 0,
    shard_sha256: str | None = "0" * 64,
) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "tier": tier,
        "online_eligible": True,
        "shard_path": f"/tmp/{scenario_id}.h5",
        "provenance_path": f"/tmp/{scenario_id}.provenance.json",
        "n_records": 200,
        "slot_count": 200,
        "wall_clock_seconds": 1.5,
        "shard_sha256": shard_sha256,
        "scenario_tuple": {
            "channel": channel,
            "attack": attack,
            "strength_field": "shift_db",
            "strength_value": 0.0,
            "baseline": baseline,
            "traffic": "urllc_low_rate_udp",
            "mobility": "stationary",
            "seed": seed,
        },
        "error": None,
    }


class TestManifestFormatV1:
    def test_top_level_keys_pinned(self, tmp_path: Path) -> None:
        out = _gen_mod._write_manifest(
            [_summary(scenario_id="s0")],
            output_root=tmp_path,
            sweep_name="t",
            git_hash="d34db33f",
            versions={"sionna": "2.0.1"},
        )
        manifest = json.loads(out.read_text(encoding="utf-8"))
        # Sprint 7 -- manifest_format_version is the new top-level
        # field that distinguishes the manifest cadence from the
        # per-record HDF5 schema_version.
        assert manifest["manifest_format_version"] == "v1"
        assert "schema_version" in manifest
        assert manifest["sweep_name"] == "t"
        assert manifest["git_commit"] == "d34db33f"
        assert manifest["n_scenarios"] == 1
        assert "versions" in manifest
        assert "scenarios" in manifest

    def test_per_scenario_keys_pinned(self, tmp_path: Path) -> None:
        out = _gen_mod._write_manifest(
            [_summary(scenario_id="s0")],
            output_root=tmp_path,
            sweep_name="t",
            git_hash="x",
            versions={},
        )
        manifest = json.loads(out.read_text(encoding="utf-8"))
        entry = manifest["scenarios"][0]
        # Sprint 5 fields that must remain.
        for k in (
            "scenario_id",
            "tier",
            "online_eligible",
            "shard_path",
            "provenance_path",
            "n_records",
            "wall_clock_seconds",
            "error",
        ):
            assert k in entry, f"missing legacy field: {k}"
        # Sprint 7 fields that must be present.
        for k in ("shard_sha256", "slot_count", "scenario_tuple"):
            assert k in entry, f"missing Sprint 7 field: {k}"

    def test_scenario_tuple_axes_pinned(self, tmp_path: Path) -> None:
        out = _gen_mod._write_manifest(
            [_summary(scenario_id="s0")],
            output_root=tmp_path,
            sweep_name="t",
            git_hash="x",
            versions={},
        )
        manifest = json.loads(out.read_text(encoding="utf-8"))
        tup = manifest["scenarios"][0]["scenario_tuple"]
        for k in (
            "channel",
            "attack",
            "strength_field",
            "strength_value",
            "baseline",
            "traffic",
            "mobility",
            "seed",
        ):
            assert k in tup, f"scenario_tuple missing axis: {k}"

    def test_scenarios_sorted_by_scenario_id(self, tmp_path: Path) -> None:
        # Insert in reverse order; expect output sorted ascending.
        summaries = [
            _summary(scenario_id="s2"),
            _summary(scenario_id="s0"),
            _summary(scenario_id="s1"),
        ]
        out = _gen_mod._write_manifest(
            summaries,
            output_root=tmp_path,
            sweep_name="t",
            git_hash="x",
            versions={},
        )
        manifest = json.loads(out.read_text(encoding="utf-8"))
        ids = [e["scenario_id"] for e in manifest["scenarios"]]
        assert ids == ["s0", "s1", "s2"]

    def test_two_writes_byte_equal(self, tmp_path: Path) -> None:
        # Bit-equality contract: two consecutive writes of the
        # same summary list produce byte-equal manifests.
        summaries = [_summary(scenario_id="s0"), _summary(scenario_id="s1")]
        first = tmp_path / "first" / "manifest.json"
        second = tmp_path / "second" / "manifest.json"
        _gen_mod._write_manifest(
            summaries,
            output_root=first.parent,
            sweep_name="t",
            git_hash="x",
            versions={"sionna": "2.0.1"},
        )
        _gen_mod._write_manifest(
            summaries,
            output_root=second.parent,
            sweep_name="t",
            git_hash="x",
            versions={"sionna": "2.0.1"},
        )
        assert first.read_bytes() == second.read_bytes()


class TestSha256Helper:
    def test_streaming_hash_matches_full_read(self, tmp_path: Path) -> None:
        import hashlib

        path = tmp_path / "x.bin"
        payload = b"abc" * 1024
        path.write_bytes(payload)
        expected = hashlib.sha256(payload).hexdigest()
        assert _gen_mod._sha256_of_file(path) == expected

    def test_chunk_size_does_not_affect_digest(self, tmp_path: Path) -> None:
        import hashlib

        path = tmp_path / "y.bin"
        payload = b"\x01\x02\x03" * 5000
        path.write_bytes(payload)
        expected = hashlib.sha256(payload).hexdigest()
        assert _gen_mod._sha256_of_file(path, chunk_size=17) == expected
        assert _gen_mod._sha256_of_file(path, chunk_size=1 << 20) == expected
