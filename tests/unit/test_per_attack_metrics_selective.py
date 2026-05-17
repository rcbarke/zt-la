"""Phase 4 Sprint 10 Phase D.1.a -- per_attack_metrics selective MIMO tests.

These tests pin the contract that
:func:`attacks.impact.per_attack_metrics.compute_per_cell_metrics_selective_multiue`
mirrors the Sprint 10 Phase C
:func:`attacks.impact.rue_emitter.compute_per_cell_rue_selective_multiue`
pattern for the ``urban_canyon_multiue_mimo`` channel:

1. The selective per-UE iterator pairs an attacked shard with the
   same-attack ``strength=0`` no-op anchor (NOT the
   ``attack="null"`` leg, which the MIMO selective block does not
   materialize).
2. Per-seed aggregation is the arithmetic mean of per-UE metric
   values across the ``selective_target_ue_id`` shards present for
   that seed.
3. The returned :class:`PerCellMetrics` carries
   ``allocator`` and ``selective_aggregation = "mean_over_target_ue_id"``
   on every selective row; canonical (non-MIMO) cells retain
   ``allocator is None``.
4. The schema version is bumped to ``p4s10.v1``.

The tests build a tiny in-memory frozen release in ``tmp_path`` to
exercise the iterator and aggregator without h5py / LFS
dependencies. The grammar mirrors the Sprint 1 synthetic-fixture
pattern but uses a hand-built HDF5 writer local to this module so
the regression test stays self-contained.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Reach into ``src/`` directly so the test does not require an
# editable install of the project.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

h5py = pytest.importorskip("h5py", reason="h5py is required for synthetic shard fixtures")

from attacks.impact.per_attack_metrics import (  # noqa: E402
    _TABLE_SCHEMA_VERSION,
    PerCellMetrics,
    _enumerate_selective_multiue_axes_per_attack,
    compute_per_cell_metrics,
    compute_per_cell_metrics_selective_multiue,
    emit_per_attack_metrics_table,
)
from attacks.impact.replay import FrozenRelease  # noqa: E402

# ---------------------------------------------------------------------------
# Local synthetic-release helpers
# ---------------------------------------------------------------------------


def _write_synth_shard(
    shard_path: Path,
    *,
    n_slots: int,
    mcs_value: int = 27,
    is_dl_ratio: float = 0.7,
    decoded_value: bool = True,
) -> None:
    """Write a minimal HDF5 shard with the columns the Sprint 2
    per-attack-metrics path reads.

    Columns covered: ``mcs``, ``num_prb``, ``num_data_symbols``,
    ``code_rate``, ``is_dl_slot``, ``decoded``, ``num_allocated_re``,
    ``rank``, ``urllc_packet_present``, ``urllc_deadline_met``.
    """
    is_dl = np.zeros(n_slots, dtype=np.uint8)
    is_dl[: int(is_dl_ratio * n_slots)] = 1
    num_re_per_dl_slot = 273 * 12 * 11
    num_allocated_re = np.where(is_dl.astype(bool), num_re_per_dl_slot, 0).astype(np.int64)

    decoded = np.full(n_slots, bool(decoded_value), dtype=bool)

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(shard_path, "w") as f:
        f.create_dataset("mcs", data=np.full(n_slots, mcs_value, dtype=np.int64))
        f.create_dataset("num_prb", data=np.full(n_slots, 273, dtype=np.int64))
        f.create_dataset("num_data_symbols", data=np.full(n_slots, 11, dtype=np.int64))
        f.create_dataset("code_rate", data=np.full(n_slots, 0.92578, dtype=np.float64))
        f.create_dataset("is_dl_slot", data=is_dl)
        f.create_dataset("decoded", data=decoded)
        f.create_dataset("num_allocated_re", data=num_allocated_re)
        f.create_dataset("rank", data=np.full(n_slots, 2, dtype=np.int64))
        f.create_dataset("urllc_packet_present", data=np.zeros(n_slots, dtype=bool))
        f.create_dataset("urllc_deadline_met", data=np.zeros(n_slots, dtype=bool))


def _build_selective_release(
    tmp_path: Path,
    *,
    attack: str = "ri_inflate",
    baseline: str = "olla",
    strength_field: str = "strength",
    attacked_strength: float = 3.0,
    null_strength: float = 0.0,
    allocators: tuple[str, ...] = ("pf", "round_robin"),
    target_ue_ids: tuple[int, ...] = (0, 1, 2, 3),
    seeds: tuple[int, ...] = (0, 1),
    n_slots: int = 50,
) -> FrozenRelease:
    """Build an in-memory :class:`FrozenRelease` carrying selective
    multi-UE MIMO scenarios at two strength points (no-op +
    attacked) so the selective metrics path has a paired structure
    to walk.

    The release skips the formal freeze ceremony (we do not need a
    SHA-stamped manifest for the Sprint 10 selective tests). The
    :class:`FrozenRelease` carries an in-memory manifest dict, a
    real ``manifest_dir`` so ``resolve_shard_path`` works, and the
    minimal release fingerprint fields.
    """
    manifest_dir = tmp_path / "v1"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    scenarios: list[dict[str, Any]] = []
    for allocator in allocators:
        for ue_id in target_ue_ids:
            for seed in seeds:
                for strength in (null_strength, attacked_strength):
                    fname = (
                        f"tierA__ch_urban_canyon_multiue_mimo__atk_{attack}__"
                        f"bl_{baseline}__alloc_{allocator}__ue_{ue_id}__"
                        f"str_{strength:.0f}__seed_{seed}.h5"
                    )
                    shard_path = manifest_dir / fname
                    _write_synth_shard(shard_path, n_slots=n_slots)
                    scenario_id = fname[: -len(".h5")]
                    scenarios.append(
                        {
                            "scenario_id": scenario_id,
                            "shard_path": shard_path.name,
                            "tier": "A",
                            "scenario_tuple": {
                                "channel": "urban_canyon_multiue_mimo",
                                "attack": attack,
                                "baseline": baseline,
                                "seed": seed,
                                "strength_field": strength_field,
                                "strength_value": float(strength),
                                "num_ues": 4,
                                "allocator": allocator,
                                "selective_target_ue_id": int(ue_id),
                            },
                            "error": None,
                        }
                    )
    manifest = {
        "manifest_format_version": "1.0",
        "schema_version": "1.4",
        "sweep_name": "p4s10_d1a_test",
        "git_commit": "0" * 40,
        "n_scenarios": len(scenarios),
        "scenarios": scenarios,
    }
    manifest_path = manifest_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")

    return FrozenRelease(
        release_path=Path(""),
        manifest_path=manifest_path,
        manifest_dir=manifest_dir,
        manifest_sha256="0" * 64,
        short_sha="0" * 12,
        sweep_name="p4s10_d1a_test",
        schema_version="1.4",
        git_commit="0" * 40,
        n_scenarios=len(scenarios),
        frozen_at="2026-01-01T00:00:00Z",
        manifest=manifest,
        release_payload=None,
    )


# ---------------------------------------------------------------------------
# Schema version invariant
# ---------------------------------------------------------------------------


class TestSchemaVersion:
    def test_schema_version_is_p4s10_v1(self) -> None:
        assert _TABLE_SCHEMA_VERSION == "p4s10.v1"

    def test_per_cell_metrics_dataclass_has_allocator_field(self) -> None:
        cell = PerCellMetrics(
            channel="x",
            attack="y",
            baseline="z",
            strength_field="",
            strength_value=0.0,
            n_seeds=0,
        )
        d = asdict(cell)
        assert "allocator" in d
        assert "selective_aggregation" in d
        # Defaults preserve byte-equivalence on non-MIMO rows.
        assert d["allocator"] is None
        assert d["selective_aggregation"] is None


# ---------------------------------------------------------------------------
# Axis enumerator
# ---------------------------------------------------------------------------


class TestSelectiveAxisEnumerator:
    def test_enumerates_only_selective_shards(self, tmp_path: Path) -> None:
        release = _build_selective_release(tmp_path)
        axes = _enumerate_selective_multiue_axes_per_attack(release, tier="A")

        # Expect (channel, attack, baseline, allocator, strength_field, strength_value)
        # tuples, one per (allocator, strength) point. With 2 allocators x
        # 2 strengths (0.0 + 3.0) the axis cube has 4 entries.
        assert len(axes) == 4
        for axis in axes:
            assert axis[0] == "urban_canyon_multiue_mimo"
            assert axis[1] == "ri_inflate"
            assert axis[2] == "olla"
            assert axis[3] in ("pf", "round_robin")
            assert axis[4] == "strength"
            assert axis[5] in (0.0, 3.0)

    def test_excludes_non_selective_shards(self, tmp_path: Path) -> None:
        """A lockstep multi-UE shard (selective_target_ue_id is None)
        must not appear in the selective axis enumeration.
        """
        release = _build_selective_release(tmp_path)
        # Tamper one entry to look like a lockstep shard.
        release.manifest["scenarios"][0]["scenario_tuple"]["selective_target_ue_id"] = None
        axes = _enumerate_selective_multiue_axes_per_attack(release, tier="A")
        # The cube cardinality is unchanged because the lockstep
        # entry was for an (allocator, strength) that other
        # selective entries still cover.
        assert len(axes) == 4


# ---------------------------------------------------------------------------
# compute_per_cell_metrics_selective_multiue contract
# ---------------------------------------------------------------------------


class TestSelectiveComputeContract:
    def test_returns_allocator_keyed_record(self, tmp_path: Path) -> None:
        release = _build_selective_release(tmp_path)
        cell = compute_per_cell_metrics_selective_multiue(
            release,
            channel="urban_canyon_multiue_mimo",
            attack="ri_inflate",
            baseline="olla",
            allocator="pf",
            strength_field="strength",
            strength_value=3.0,
        )
        assert cell.allocator == "pf"
        assert cell.selective_aggregation == "mean_over_target_ue_id"
        # 2 seeds in the synthetic release; both seeds have 4 UEs
        # paired with the no-op anchor, so n_seeds == 2.
        assert cell.n_seeds == 2
        # decoded=True on every slot in the synthetic shards so
        # empirical_bler == 0.
        assert cell.bler_mean == 0.0

    def test_null_attack_raises(self, tmp_path: Path) -> None:
        release = _build_selective_release(tmp_path)
        with pytest.raises(ValueError, match="non-null attack"):
            compute_per_cell_metrics_selective_multiue(
                release,
                channel="urban_canyon_multiue_mimo",
                attack="null",
                baseline="olla",
                allocator="pf",
                strength_field="strength",
                strength_value=3.0,
            )

    def test_empty_cell_returns_zero_seeds(self, tmp_path: Path) -> None:
        """A cell with no matching shards (wrong allocator, say)
        returns an n_seeds=0 record with NaN means, matching the
        Sprint 10 Phase C rue_emitter graceful-degradation
        contract.
        """
        release = _build_selective_release(tmp_path, allocators=("pf",))
        cell = compute_per_cell_metrics_selective_multiue(
            release,
            channel="urban_canyon_multiue_mimo",
            attack="ri_inflate",
            baseline="olla",
            allocator="round_robin",  # not materialized
            strength_field="strength",
            strength_value=3.0,
        )
        assert cell.n_seeds == 0
        assert np.isnan(cell.bler_mean)
        assert cell.allocator == "round_robin"
        assert cell.selective_aggregation == "mean_over_target_ue_id"

    def test_canonical_path_preserves_allocator_none(self, tmp_path: Path) -> None:
        """The canonical (non-selective) entry point
        :func:`compute_per_cell_metrics` must still emit
        ``allocator is None`` so the 6-tuple by_cell map can
        differentiate single-UE from MIMO selective rows.
        """
        # Build a single-UE-shaped release that compute_per_cell_metrics
        # can walk.
        manifest_dir = tmp_path / "v1_canonical"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        scenarios: list[dict[str, Any]] = []
        for seed in (0, 1):
            for attack, strength in (("null", 0.0), ("over_report", 9.0)):
                fname = f"tierB__ch_awgn__atk_{attack}__bl_olla__seed_{seed}.h5"
                shard_path = manifest_dir / fname
                _write_synth_shard(shard_path, n_slots=50)
                scenarios.append(
                    {
                        "scenario_id": fname[: -len(".h5")],
                        "shard_path": fname,
                        "tier": "B",
                        "scenario_tuple": {
                            "channel": "awgn",
                            "attack": attack,
                            "baseline": "olla",
                            "seed": seed,
                            "strength_field": "strength_db",
                            "strength_value": strength,
                        },
                        "error": None,
                    }
                )
        manifest = {
            "manifest_format_version": "1.0",
            "schema_version": "1.4",
            "sweep_name": "p4s10_d1a_canonical",
            "git_commit": "0" * 40,
            "n_scenarios": len(scenarios),
            "scenarios": scenarios,
        }
        (manifest_dir / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8"
        )
        release = FrozenRelease(
            release_path=Path(""),
            manifest_path=manifest_dir / "manifest.json",
            manifest_dir=manifest_dir,
            manifest_sha256="0" * 64,
            short_sha="0" * 12,
            sweep_name="p4s10_d1a_canonical",
            schema_version="1.4",
            git_commit="0" * 40,
            n_scenarios=len(scenarios),
            frozen_at="2026-01-01T00:00:00Z",
            manifest=manifest,
            release_payload=None,
        )

        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            strength_field="strength_db",
            strength_value=9.0,
        )
        assert cell.allocator is None
        assert cell.selective_aggregation is None
        # 2 seeds paired -> n_seeds == 2
        assert cell.n_seeds == 2


# ---------------------------------------------------------------------------
# Emit interleaving
# ---------------------------------------------------------------------------


class TestEmitInterleaving:
    def test_selective_rows_interleave_with_canonical(self, tmp_path: Path) -> None:
        """The emit walks both axis enumerators and produces one
        JSON file per (channel, family, baseline) triple covering
        BOTH canonical and selective rows. On the synthetic MIMO
        release there are no canonical (non-selective) cells, so
        the triple file emits with only selective rows.
        """
        release = _build_selective_release(tmp_path)
        out_root = tmp_path / "out"
        emitted = emit_per_attack_metrics_table(release, output_dir=out_root)

        # Expect one file per (channel, family, baseline) triple.
        # urban_canyon_multiue_mimo + spatial_harq + olla -> 1 file.
        triple_files = [p for k, p in emitted.items() if k != "index"]
        assert len(triple_files) == 1

        payload = json.loads(triple_files[0].read_text(encoding="utf-8"))
        assert payload["schema_version"] == "p4s10.v1"
        assert payload["channel"] == "urban_canyon_multiue_mimo"
        assert payload["attack_family"] == "spatial_harq"

        # Both allocators present, no-op anchor excluded.
        # 2 allocators x 1 attacked strength = 2 cells.
        cells = payload["cells"]
        assert len(cells) == 2
        allocators = sorted(c["allocator"] for c in cells)
        assert allocators == ["pf", "round_robin"]
        for cell in cells:
            assert cell["selective_aggregation"] == "mean_over_target_ue_id"
            # 2 seeds materialized; both pair successfully.
            assert cell["n_seeds"] == 2

    def test_emit_excludes_no_op_anchor(self, tmp_path: Path) -> None:
        """The selective emit drops strength=0 rows because Table 1
        only reads attacked strengths; the no-op anchor is the
        internal null reference, not a row the table consumes.
        """
        release = _build_selective_release(tmp_path)
        out_root = tmp_path / "out_no_op"
        emit_per_attack_metrics_table(release, output_dir=out_root)
        out_dir = out_root / "per_attack_metrics"
        # Find the MIMO file.
        for fname in out_dir.iterdir():
            if "urban_canyon_multiue_mimo" in fname.name:
                payload = json.loads(fname.read_text(encoding="utf-8"))
                strengths = sorted({c["strength_value"] for c in payload["cells"]})
                # 0.0 must not appear.
                assert 0.0 not in strengths
                assert 3.0 in strengths
                return
        pytest.fail("MIMO per-attack-metrics file not emitted")
