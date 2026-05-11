"""Sprint 7-RCA-B2 unit tests -- scenario_id uniqueness assertions.

Covers two complementary defenses against the B2 silent-collision
failure mode:

1. The manifest writer in ``scripts/01_generate_wheatley_csi.py``
   raises ``RuntimeError`` if any ``scenario_id`` appears more than
   once in the summaries list. This is fail-fast at generation
   time; a future formatter regression would crash the run rather
   than corrupt the manifest.

2. The new ``gate_h_scenario_id_uniqueness`` in
   ``scripts/infra/check_dataset.py`` is the post-hoc audit gate.
   Any v1 release that ships with duplicate ``scenario_id`` values
   fails gate (h) and downstream consumers are halted.

These tests do NOT require torch / Sionna / h5py -- they exercise
pure-Python control flow over synthetic manifest dicts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Tests run with repo's src/ and scripts/ on sys.path via the
# project's conftest.py; this fallback supports direct invocation.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))


# ---------------------------------------------------------------------------
# Manifest-writer duplicate detection
# ---------------------------------------------------------------------------


def _import_generate_module():
    """Import ``scripts/01_generate_wheatley_csi.py`` as a module.

    The leading digit in the filename means a plain ``import`` is
    not legal. We load it via importlib.

    Critical: we must register the module in ``sys.modules`` BEFORE
    calling ``exec_module``. Otherwise ``@dataclass(frozen=True)``
    in the script fails when it tries to evaluate string annotations
    -- ``dataclasses._is_type`` looks up the module in
    ``sys.modules`` and gets ``None``, raising
    ``AttributeError: 'NoneType' object has no attribute '__dict__'``.
    See cpython lib/dataclasses.py:712 for the load-bearing line.
    """
    import importlib.util

    script_path = REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
    spec = importlib.util.spec_from_file_location(
        "_gen_module",
        script_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # The script imports torch and other heavy deps at module-top;
    # the manifest writer is just JSON, so the import side-effects
    # are unwanted for this test. Skip if the import fails on a
    # CI environment without torch.
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        sys.modules.pop(spec.name, None)
        pytest.skip(f"cannot import 01_generate_wheatley_csi: {exc}")
    return module


@pytest.fixture
def gen_module():
    return _import_generate_module()


class TestManifestWriterDuplicateDetection:
    """The manifest writer must raise on duplicate scenario_ids."""

    def _summary(self, sid: str, **extras) -> dict:
        """Build a minimal summary dict that mirrors what
        ``run_scenario`` returns to the manifest aggregator."""
        return {
            "scenario_id": sid,
            "tier": "B",
            "online_eligible": True,
            "shard_path": f"shards/{sid}.h5",
            "provenance_path": f"shards/{sid}.provenance.json",
            "n_records": 200,
            "slot_count": 200,
            "wall_clock_seconds": 1.0,
            "shard_sha256": "0" * 64,
            "scenario_tuple": {
                "channel": "awgn",
                "attack": "over_report",
                "strength_field": "strength_db",
                "strength_value": 9.0,
                "baseline": "olla",
                "traffic": "urllc_low_rate_udp",
                "mobility": "stationary",
                "seed": 0,
                "num_ues": 1,
                "allocator": None,
            },
            "error": None,
            **extras,
        }

    def test_unique_ids_pass(self, gen_module, tmp_path: Path) -> None:
        summaries = [
            self._summary("sid_a"),
            self._summary("sid_b"),
            self._summary("sid_c"),
        ]
        # Should not raise. The function is module-private (leading
        # underscore) but stable -- it has been the manifest writer
        # since Sprint 7 and is unit-tested here directly.
        path = gen_module._write_manifest(
            summaries,
            output_root=tmp_path,
            sweep_name="test",
            git_hash="0" * 40,
            versions={},
        )
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["n_scenarios"] == 3

    def test_duplicate_ids_raise(self, gen_module, tmp_path: Path) -> None:
        summaries = [
            self._summary("sid_dup"),
            self._summary("sid_dup"),  # same id -- the B2 failure mode
            self._summary("sid_unique"),
        ]
        with pytest.raises(RuntimeError, match="duplicate scenario_id"):
            gen_module._write_manifest(
                summaries,
                output_root=tmp_path,
                sweep_name="test",
                git_hash="0" * 40,
                versions={},
            )

    def test_triple_collision_raise(self, gen_module, tmp_path: Path) -> None:
        """The exact B2 signature: three entries sharing one ID."""
        summaries = [
            self._summary("p_flip_0p1__seed_0"),
            self._summary("p_flip_0p1__seed_0"),
            self._summary("p_flip_0p1__seed_0"),
            self._summary("p_flip_0p1__seed_1"),
        ]
        with pytest.raises(RuntimeError):
            gen_module._write_manifest(
                summaries,
                output_root=tmp_path,
                sweep_name="test",
                git_hash="0" * 40,
                versions={},
            )


# ---------------------------------------------------------------------------
# gate_h_scenario_id_uniqueness
# ---------------------------------------------------------------------------


def _import_check_dataset_module():
    """Import scripts/infra/check_dataset.py without going through
    package init (which may pull in heavy deps).

    See :func:`_import_generate_module` for why the sys.modules
    registration is required before ``exec_module``.
    """
    import importlib.util

    path = REPO_ROOT / "scripts" / "infra" / "check_dataset.py"
    spec = importlib.util.spec_from_file_location("_check_dataset", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        sys.modules.pop(spec.name, None)
        pytest.skip(f"cannot import check_dataset: {exc}")
    return module


@pytest.fixture
def check_dataset_module():
    return _import_check_dataset_module()


class TestGateH:
    """Gate (h) reports pass when every scenario_id is unique and
    fail otherwise, with a duplicate-group listing in the details
    payload."""

    def _entry(self, sid: str, **tuple_extras) -> dict:
        return {
            "scenario_id": sid,
            "tier": "B",
            "shard_path": f"shards/{sid}.h5",
            "shard_sha256": "0" * 64,
            "scenario_tuple": {
                "channel": "awgn",
                "attack": "over_report",
                "strength_field": "strength_db",
                "strength_value": 9.0,
                "baseline": "olla",
                "traffic": "urllc_low_rate_udp",
                "mobility": "stationary",
                "seed": 0,
                "num_ues": 1,
                "allocator": None,
                **tuple_extras,
            },
            "error": None,
        }

    def test_all_unique_passes(self, check_dataset_module) -> None:
        manifest = {
            "scenarios": [self._entry(f"sid_{i}") for i in range(5)],
        }
        result = check_dataset_module.gate_h_scenario_id_uniqueness(
            manifest,
            manifest_dir=Path("/tmp"),
        )
        assert result.passed is True
        assert result.details["n_total"] == 5
        assert result.details["n_unique"] == 5
        assert result.details["duplicate_groups"] == []

    def test_one_duplicate_pair_fails(self, check_dataset_module) -> None:
        manifest = {
            "scenarios": [
                self._entry("sid_a"),
                self._entry("sid_a", strength_value=15.0),
                self._entry("sid_b"),
            ],
        }
        result = check_dataset_module.gate_h_scenario_id_uniqueness(
            manifest,
            manifest_dir=Path("/tmp"),
        )
        assert result.passed is False
        assert len(result.details["duplicate_groups"]) == 1
        dup = result.details["duplicate_groups"][0]
        assert dup["scenario_id"] == "sid_a"
        assert dup["n_duplicates"] == 2

    def test_b2_signature_three_way_collision(self, check_dataset_module) -> None:
        """The exact pattern the v1 release exhibited: three entries
        sharing one scenario_id, all pointing to the same shard
        path."""
        sid = (
            "tierA__ch_awgn__atk_harq_tamper__p_flip_0_1__bl_olla__"
            "tr_urllc_low_rate_udp__mob_stationary__seed_0"
        )
        manifest = {
            "scenarios": [
                self._entry(
                    sid, attack="harq_tamper", strength_field="p_flip", strength_value=0.05
                ),
                self._entry(
                    sid, attack="harq_tamper", strength_field="p_flip", strength_value=0.10
                ),
                self._entry(
                    sid, attack="harq_tamper", strength_field="p_flip", strength_value=0.15
                ),
            ],
        }
        result = check_dataset_module.gate_h_scenario_id_uniqueness(
            manifest,
            manifest_dir=Path("/tmp"),
        )
        assert result.passed is False
        dup = result.details["duplicate_groups"][0]
        assert dup["n_duplicates"] == 3
        # The duplicate detail must surface the strength values so a
        # human reading the report can trace it to a formatter bug.
        strengths = sorted(float(t.get("strength_value", 0.0)) for t in dup["tuples"])
        assert strengths == [0.05, 0.10, 0.15]

    def test_empty_manifest_passes(self, check_dataset_module) -> None:
        result = check_dataset_module.gate_h_scenario_id_uniqueness(
            {"scenarios": []},
            manifest_dir=Path("/tmp"),
        )
        assert result.passed is True
        assert result.details["n_total"] == 0


# ---------------------------------------------------------------------------
# Integration: the formatter fix prevents the manifest writer from
# raising on the v1 harq_tamper grid
# ---------------------------------------------------------------------------


class TestEndToEndFormatterAndWriter:
    """Build a manifest with the post-fix formatter applied to the
    full v1 harq_tamper grid; the writer must accept it. This is
    the regression contract that ties Pass 1 (formatter) to Pass 7
    (writer assertion)."""

    def test_v1_harq_grid_writes_cleanly(self, gen_module, tmp_path: Path) -> None:
        from harness.sweep import scenario_id

        # Five seeds, six strengths, two baselines = 60 ids.
        summaries = []
        for bl in ("olla", "salad"):
            for v in (0.0, 0.05, 0.10, 0.15, 0.25, 0.50):
                for seed in range(5):
                    sid = scenario_id(
                        tier="B",
                        channel="awgn",
                        attack="harq_tamper",
                        strength_field="p_flip",
                        strength_value=v,
                        baseline=bl,
                        traffic="urllc_low_rate_udp",
                        mobility="stationary",
                        seed=seed,
                    )
                    summaries.append(
                        {
                            "scenario_id": sid,
                            "tier": "B",
                            "online_eligible": True,
                            "shard_path": f"shards/{sid}.h5",
                            "provenance_path": f"shards/{sid}.provenance.json",
                            "n_records": 200,
                            "slot_count": 200,
                            "wall_clock_seconds": 1.0,
                            "shard_sha256": "0" * 64,
                            "scenario_tuple": {
                                "channel": "awgn",
                                "attack": "harq_tamper",
                                "strength_field": "p_flip",
                                "strength_value": float(v),
                                "baseline": bl,
                                "traffic": "urllc_low_rate_udp",
                                "mobility": "stationary",
                                "seed": int(seed),
                                "num_ues": 1,
                                "allocator": None,
                            },
                            "error": None,
                        }
                    )
        # Should not raise.
        path = gen_module._write_manifest(
            summaries,
            output_root=tmp_path,
            sweep_name="test_v1_harq",
            git_hash="0" * 40,
            versions={},
        )
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["n_scenarios"] == 60


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
