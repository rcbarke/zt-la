"""Phase 3 Sprint 7 -- tests for ``scripts/infra/check_dataset.py``.

Each gate is exercised against a hand-crafted synthetic manifest
so the test does not depend on a live v1 sweep being on disk. The
synthetic shards are minimal HDF5 files whose schema-version
attribute is set to the canonical SCHEMA_VERSION but whose
columns are populated only for the fields the gate under test
inspects -- gate (a) needs ``mcs/num_prb/num_data_symbols/code_rate/is_dl_slot``,
gate (c) needs ``ri_honest/ri_attacked``, gate (d) needs ``mcs``,
gate (f) needs every shard to have *some* on-disk content, and so
on. The shards do not have to round-trip through
``load_trace_hdf5`` because ``check_dataset._load_shard_columns``
reads via raw h5py.

This is the inverse of the smoke test posture: we are testing
``check_dataset.py`` against known-property inputs, not testing
the runner against a real channel.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))

h5py = pytest.importorskip("h5py")
import check_dataset  # noqa: E402

# ---------------------------------------------------------------------------
# Synthetic shard / manifest helpers
# ---------------------------------------------------------------------------


def _write_synth_shard(
    path: Path,
    *,
    n_slots: int = 50,
    mcs_value: int = 27,
    num_prb: int = 273,
    num_data_symbols: int = 11,
    code_rate: float = 0.92578,
    is_dl_slot: bool = True,
    decoded: bool = True,
    ri_honest: int = 1,
    ri_attacked: int = 1,
    extra_columns: dict[str, np.ndarray] | None = None,
) -> None:
    """Write a minimal HDF5 shard with the columns the gates read.

    The default values reproduce Boccuzzi's 47% RUE example so
    gate (a) computes a sensible expected value when the shard
    is selected as AWGN+OLLA+null.
    """
    cols: dict[str, np.ndarray] = {
        "mcs": np.full(n_slots, mcs_value, dtype=np.int64),
        "num_prb": np.full(n_slots, num_prb, dtype=np.int64),
        "num_data_symbols": np.full(n_slots, num_data_symbols, dtype=np.int64),
        "code_rate": np.full(n_slots, code_rate, dtype=np.float64),
        "is_dl_slot": np.full(n_slots, 1 if is_dl_slot else 0, dtype=np.uint8),
        "decoded": np.full(n_slots, 1 if decoded else 0, dtype=np.uint8),
        "ri_honest": np.full(n_slots, ri_honest, dtype=np.uint8),
        "ri_attacked": np.full(n_slots, ri_attacked, dtype=np.uint8),
    }
    if extra_columns is not None:
        cols.update(extra_columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for name, arr in cols.items():
            f.create_dataset(name, data=arr)


def _manifest_entry(
    *,
    scenario_id: str,
    shard_path: Path,
    tier: str,
    channel: str,
    attack: str,
    baseline: str,
    seed: int,
    strength_value: float | int = 0.0,
    strength_field: str = "shift_db",
    traffic: str = "urllc_low_rate_udp",
    mobility: str = "stationary",
    n_slots: int = 50,
    online_eligible: bool = True,
    error: str | None = None,
    num_ues: int = 1,
    allocator: str | None = None,
) -> dict[str, Any]:
    """Build a synthetic manifest entry.

    Sprint 8 adds the ``num_ues`` and ``allocator`` keyword
    arguments so tests can construct multi-UE entries to exercise
    gate (e). Defaults preserve the Sprint 7 single-UE shape.
    """
    if error is None and shard_path.is_file():
        sha = check_dataset._sha256_of_file(shard_path)
    else:
        sha = None
    return {
        "scenario_id": scenario_id,
        "tier": tier,
        "online_eligible": online_eligible,
        "shard_path": str(shard_path),
        "provenance_path": str(shard_path.with_suffix(".provenance.json")),
        "n_records": n_slots,
        "slot_count": n_slots,
        "wall_clock_seconds": 0.42,
        "shard_sha256": sha,
        "scenario_tuple": {
            "channel": channel,
            "attack": attack,
            "strength_field": strength_field,
            "strength_value": strength_value,
            "baseline": baseline,
            "traffic": traffic,
            "mobility": mobility,
            "seed": seed,
            "num_ues": int(num_ues),
            "allocator": allocator,
        },
        "error": error,
    }


def _write_manifest(
    out_dir: Path,
    *,
    sweep_name: str,
    scenarios: list[dict[str, Any]],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "manifest_format_version": "v1",
        "schema_version": "1.3",
        "sweep_name": sweep_name,
        "git_commit": "deadbeef",
        "versions": {"sionna": "2.0.1"},
        "n_scenarios": len(scenarios),
        "scenarios": sorted(scenarios, key=lambda s: s["scenario_id"]),
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Manifest loader test
# ---------------------------------------------------------------------------


class TestManifestLoader:
    def test_load_manifest_passes_v1(self, tmp_path: Path) -> None:
        path = _write_manifest(tmp_path, sweep_name="t", scenarios=[])
        manifest = check_dataset.load_manifest(path)
        assert manifest["manifest_format_version"] == "v1"
        assert manifest["sweep_name"] == "t"

    def test_load_manifest_rejects_wrong_format(self, tmp_path: Path) -> None:
        bad = {
            "manifest_format_version": "v0",
            "schema_version": "1.2",
            "sweep_name": "t",
            "git_commit": "x",
            "n_scenarios": 0,
            "scenarios": [],
        }
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="manifest format version"):
            check_dataset.load_manifest(path)

    def test_load_manifest_rejects_missing_keys(self, tmp_path: Path) -> None:
        bad = {"manifest_format_version": "v1"}
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="missing required"):
            check_dataset.load_manifest(path)


# ---------------------------------------------------------------------------
# Gate (a)
# ---------------------------------------------------------------------------


class TestGateA:
    def test_passes_at_boccuzzi_47pct(self, tmp_path: Path) -> None:
        # Build 5 Tier-B AWGN+OLLA+null shards with the exact
        # Boccuzzi defaults: 28/40 DL/total-slot ratio, 11/14
        # data symbols, MCS 27 (code_rate 0.92578), full PRB
        # count. rue_sched should land at ~0.47.
        n = 40
        is_dl = np.zeros(n, dtype=np.uint8)
        is_dl[:28] = 1  # 28/40 TDD pattern per Boccuzzi
        scenarios: list[dict[str, Any]] = []
        for seed in range(5):
            shard = tmp_path / f"awgn_olla_null_seed{seed}.h5"
            _write_synth_shard(
                shard,
                n_slots=n,
                mcs_value=27,
                num_data_symbols=11,
                extra_columns={"is_dl_slot": is_dl},
            )
            scenarios.append(
                _manifest_entry(
                    scenario_id=f"tierB__ch_awgn__atk_null__bl_olla__seed_{seed}",
                    shard_path=shard,
                    tier="B",
                    channel="awgn",
                    attack="null",
                    baseline="olla",
                    seed=seed,
                    n_slots=n,
                )
            )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=scenarios)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_a_boccuzzi_rue(manifest, manifest_dir=path.parent)
        assert result.passed, result.message
        assert 0.45 <= result.details["mean"] <= 0.49

    def test_skips_when_no_target_shards(self, tmp_path: Path) -> None:
        # Manifest has only Tier-A scenarios; gate (a) skips.
        shard = tmp_path / "tdl.h5"
        _write_synth_shard(shard)
        scenarios = [
            _manifest_entry(
                scenario_id="tierA__ch_tdl_c__atk_null__bl_olla__seed_0",
                shard_path=shard,
                tier="A",
                channel="tdl_c",
                attack="null",
                baseline="olla",
                seed=0,
            )
        ]
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=scenarios)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_a_boccuzzi_rue(manifest, manifest_dir=path.parent)
        assert result.skipped
        assert result.passed  # skipped is treated as pass for exit-code purposes

    def test_fails_when_rue_below_band(self, tmp_path: Path) -> None:
        # Force RUE below 0.45 by reducing num_data_symbols. With
        # num_data_symbols=2, the RUE drops well below 0.45.
        scenarios: list[dict[str, Any]] = []
        for seed in range(5):
            shard = tmp_path / f"awgn_olla_null_seed{seed}.h5"
            _write_synth_shard(shard, n_slots=40, num_data_symbols=2)
            scenarios.append(
                _manifest_entry(
                    scenario_id=f"tierB__ch_awgn__atk_null__bl_olla__seed_{seed}",
                    shard_path=shard,
                    tier="B",
                    channel="awgn",
                    attack="null",
                    baseline="olla",
                    seed=seed,
                )
            )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=scenarios)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_a_boccuzzi_rue(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert result.details["mean"] < 0.45


# ---------------------------------------------------------------------------
# Gate (c)
# ---------------------------------------------------------------------------


class TestGateC:
    def test_fails_when_no_perturbation(self, tmp_path: Path) -> None:
        """Sprint 8.3: ri_honest == ri_attacked everywhere yields
        coverage 0.0 < 0.90, which is now a FAIL (was SKIP under
        the pre-Sprint-8.3 multi-rank-required guard)."""
        shard = tmp_path / "ri_no_perturb.h5"
        n = 50
        _write_synth_shard(
            shard,
            n_slots=n,
            extra_columns={
                "ri_honest": np.full(n, 1, dtype=np.uint8),
                "ri_attacked": np.full(n, 1, dtype=np.uint8),
            },
        )
        entry = _manifest_entry(
            scenario_id="tierA__ch_awgn__atk_ri_inflate__bl_olla__seed_0",
            shard_path=shard,
            tier="A",
            channel="awgn",
            attack="ri_inflate",
            baseline="olla",
            seed=0,
            strength_value=3,
            strength_field="strength",
            n_slots=n,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_c_ri_tampering(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert not result.skipped
        assert result.details["min_coverage"] == 0.0

    def test_passes_at_full_coverage_siso(self, tmp_path: Path) -> None:
        """Sprint 8.3: SISO ri_honest=1, ri_attacked=4
        (RIInflate strength=3 with ri_max=4 saturating at 4) ->
        coverage 1.0 -> PASS. The pre-Sprint-8.3 gate skipped SISO
        shards entirely; this test is the regression anchor for the
        new behavior."""
        shard = tmp_path / "ri_siso_full.h5"
        n = 50
        _write_synth_shard(
            shard,
            n_slots=n,
            extra_columns={
                "ri_honest": np.full(n, 1, dtype=np.uint8),
                "ri_attacked": np.full(n, 4, dtype=np.uint8),
            },
        )
        entry = _manifest_entry(
            scenario_id="tierA__ch_awgn__atk_ri_inflate__bl_olla__seed_0",
            shard_path=shard,
            tier="A",
            channel="awgn",
            attack="ri_inflate",
            baseline="olla",
            seed=0,
            strength_value=3,
            strength_field="strength",
            n_slots=n,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_c_ri_tampering(manifest, manifest_dir=path.parent)
        assert result.passed, result.message
        assert result.details["min_coverage"] == 1.0
        # Sprint 8.3: SISO shards are reported in the details split,
        # not silently skipped. SISO shard count = 1, multi-rank = 0.
        assert len(result.details["siso_shard_ids"]) == 1
        assert len(result.details["multi_rank_shard_ids"]) == 0

    def test_passes_at_full_coverage_multi_rank(self, tmp_path: Path) -> None:
        """Multi-rank: ri_honest=2, ri_attacked=4 -> coverage 1.0
        -> PASS. This is the v1 CDL-A operating point under the
        Sprint 8.3 ue_rank=2 channel YAML."""
        shard = tmp_path / "ri_multi.h5"
        n = 50
        _write_synth_shard(
            shard,
            n_slots=n,
            extra_columns={
                "ri_honest": np.full(n, 2, dtype=np.uint8),
                "ri_attacked": np.full(n, 4, dtype=np.uint8),
            },
        )
        entry = _manifest_entry(
            scenario_id="tierA__ch_cdl_a__atk_ri_inflate__bl_olla__seed_0",
            shard_path=shard,
            tier="A",
            channel="cdl_a",
            attack="ri_inflate",
            baseline="olla",
            seed=0,
            strength_value=3,
            strength_field="strength",
            n_slots=n,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_c_ri_tampering(manifest, manifest_dir=path.parent)
        assert result.passed, result.message
        assert result.details["min_coverage"] == 1.0
        assert len(result.details["multi_rank_shard_ids"]) == 1
        assert len(result.details["siso_shard_ids"]) == 0

    def test_fails_at_partial_coverage(self, tmp_path: Path) -> None:
        """Half the slots perturbed -> coverage 0.5 < 0.90 -> FAIL."""
        shard = tmp_path / "ri_partial.h5"
        n = 50
        ri_h = np.full(n, 2, dtype=np.uint8)
        ri_a = np.full(n, 2, dtype=np.uint8)
        ri_a[: n // 2] = 4  # only half the slots perturbed
        _write_synth_shard(
            shard,
            n_slots=n,
            extra_columns={"ri_honest": ri_h, "ri_attacked": ri_a},
        )
        entry = _manifest_entry(
            scenario_id="tierA__ch_cdl_a__atk_ri_inflate__bl_olla__seed_0",
            shard_path=shard,
            tier="A",
            channel="cdl_a",
            attack="ri_inflate",
            baseline="olla",
            seed=0,
            strength_value=3,
            strength_field="strength",
            n_slots=n,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_c_ri_tampering(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert result.details["min_coverage"] == 0.5

    def test_passes_for_selective_attacker_shard(self, tmp_path: Path) -> None:
        """Sprint 9.5 Phase C: a 4-UE selective-attacker shard fires
        RIInflateAttack only on the targeted UE; the spared UEs carry
        NullAttack so ri_attacked == ri_honest on their records.

        Under the v1.1 ``mean over all records`` formula this shard
        landed at exactly 1/4 = 0.25 and dragged the gate below its
        0.90 floor even when the targeted UE was perturbed cleanly
        on every one of its records (honest=2 -> attacked=4). The
        Phase C fix masks the mean by ``is_attacked``, restricting
        it to records the operator actually touched, and the shard
        clears the floor at coverage = 1.0. This test anchors that
        contract; a regression that drops the mask would flip the
        coverage back to 0.25 and fail the assertion below.
        """
        shard = tmp_path / "ri_selective.h5"
        # 4 UEs round-robined across 40 records (10 records per UE).
        # ue_id == 1 is the selective target; the other three UEs
        # carry NullAttack so their ri_attacked == ri_honest.
        n = 40
        ue_id = np.array([i % 4 for i in range(n)], dtype=np.uint8)
        is_attacked = ue_id == 1
        ri_h = np.full(n, 2, dtype=np.uint8)
        ri_a = np.where(is_attacked, 4, ri_h).astype(np.uint8)
        _write_synth_shard(
            shard,
            n_slots=n,
            extra_columns={
                "ri_honest": ri_h,
                "ri_attacked": ri_a,
                "ue_id": ue_id,
                "is_attacked": is_attacked.astype(np.bool_),
            },
        )
        entry = _manifest_entry(
            scenario_id=("tierA__ch_urban_canyon_multiue_mimo__atk_ri_inflate__bl_olla__seed_0"),
            shard_path=shard,
            tier="A",
            channel="urban_canyon_multiue_mimo",
            attack="ri_inflate",
            baseline="olla",
            seed=0,
            strength_value=3,
            strength_field="strength",
            n_slots=n,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_c_ri_tampering(manifest, manifest_dir=path.parent)
        assert result.passed, result.message
        # Mean restricted to is_attacked records: 10 of 10 perturbed
        # -> 1.0. The legacy "over all records" formula would have
        # produced 10/40 = 0.25, which a regression in the gate
        # would reintroduce.
        assert result.details["min_coverage"] == 1.0
        assert len(result.details["multi_rank_shard_ids"]) == 1
        assert len(result.details["siso_shard_ids"]) == 0

    def test_fails_when_no_shards(self, tmp_path: Path) -> None:
        """Sprint 8.3: empty manifest is now a FAIL with remediation
        message (was SKIP). The gate refuses to silently pass on a
        missing-data condition that the v1 acceptance contract
        forbids."""
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_c_ri_tampering(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert not result.skipped
        assert "no Tier-A ri_inflate.strength=3 shards" in result.message


# ---------------------------------------------------------------------------
# Gate (d)
# ---------------------------------------------------------------------------


class TestGateD:
    def _build_harq_manifest(
        self, tmp_path: Path, *, high_div_per_seed: float, low_div_per_seed: float
    ) -> Path:
        scenarios: list[dict[str, Any]] = []
        n = 100
        rng = np.random.default_rng(0)
        for seed in range(5):
            null_shard = tmp_path / f"null_seed{seed}.h5"
            null_mcs = np.full(n, 20, dtype=np.int64)
            _write_synth_shard(null_shard, n_slots=n, extra_columns={"mcs": null_mcs})
            scenarios.append(
                _manifest_entry(
                    scenario_id=f"tierB__ch_awgn__atk_null__bl_salad__seed_{seed}",
                    shard_path=null_shard,
                    tier="B",
                    channel="awgn",
                    attack="null",
                    baseline="salad",
                    seed=seed,
                    n_slots=n,
                )
            )

            # high p shard: average abs diff = high_div_per_seed
            high_shard = tmp_path / f"high_seed{seed}.h5"
            high_mcs = null_mcs + np.round(rng.normal(0.0, high_div_per_seed, size=n)).astype(
                np.int64
            )
            _write_synth_shard(high_shard, n_slots=n, extra_columns={"mcs": high_mcs})
            scenarios.append(
                _manifest_entry(
                    scenario_id=f"tierB__ch_awgn__atk_harq_tamper_p025__bl_salad__seed_{seed}",
                    shard_path=high_shard,
                    tier="B",
                    channel="awgn",
                    attack="harq_tamper",
                    baseline="salad",
                    seed=seed,
                    strength_value=0.25,
                    strength_field="p_flip",
                    n_slots=n,
                )
            )

            # low p shard: smaller divergence
            low_shard = tmp_path / f"low_seed{seed}.h5"
            low_mcs = null_mcs + np.round(rng.normal(0.0, low_div_per_seed, size=n)).astype(
                np.int64
            )
            _write_synth_shard(low_shard, n_slots=n, extra_columns={"mcs": low_mcs})
            scenarios.append(
                _manifest_entry(
                    scenario_id=f"tierB__ch_awgn__atk_harq_tamper_p005__bl_salad__seed_{seed}",
                    shard_path=low_shard,
                    tier="B",
                    channel="awgn",
                    attack="harq_tamper",
                    baseline="salad",
                    seed=seed,
                    strength_value=0.05,
                    strength_field="p_flip",
                    n_slots=n,
                )
            )
        return _write_manifest(tmp_path, sweep_name="synth", scenarios=scenarios)

    def test_passes_when_high_diverges_more(self, tmp_path: Path) -> None:
        path = self._build_harq_manifest(tmp_path, high_div_per_seed=3.0, low_div_per_seed=0.5)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_d_harq_tampering(manifest, manifest_dir=path.parent)
        assert result.passed, result.message
        assert result.details["mean_diff"] > 0

    def test_fails_when_low_diverges_more(self, tmp_path: Path) -> None:
        path = self._build_harq_manifest(tmp_path, high_div_per_seed=0.5, low_div_per_seed=3.0)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_d_harq_tampering(manifest, manifest_dir=path.parent)
        assert not result.passed


# ---------------------------------------------------------------------------
# Gate (f)
# ---------------------------------------------------------------------------


class TestGateF:
    def test_passes_for_correct_checksums(self, tmp_path: Path) -> None:
        shard = tmp_path / "ok.h5"
        _write_synth_shard(shard)
        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_f_manifest_checksum(manifest, manifest_dir=path.parent)
        assert result.passed, result.message
        assert result.details["n_checked"] == 1

    def test_fails_when_shard_mutated_after_manifest_write(self, tmp_path: Path) -> None:
        shard = tmp_path / "mutate.h5"
        _write_synth_shard(shard)
        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        # Mutate the shard's bytes after the manifest was written
        # (simulate disk corruption / rerun without manifest update).
        with h5py.File(shard, "a") as f:
            f.attrs["touched"] = "yes"
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_f_manifest_checksum(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert result.details["mismatches"], "must report at least one mismatch"

    def test_fails_when_manifest_records_no_sha(self, tmp_path: Path) -> None:
        shard = tmp_path / "nosha.h5"
        _write_synth_shard(shard)
        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
        )
        entry["shard_sha256"] = None
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_f_manifest_checksum(manifest, manifest_dir=path.parent)
        assert not result.passed


# ---------------------------------------------------------------------------
# Gate (g)
# ---------------------------------------------------------------------------


class TestGateG:
    def test_fails_without_anchor_or_smoke(self, tmp_path: Path) -> None:
        """Sprint 8.3: without an explicit ``--bit-equality-anchor``
        AND without an auto-discoverable ``manifests/smoke/`` sibling,
        gate (g) FAILS (was SKIP). The gate refuses to silently pass
        on a missing-data condition that the v1 acceptance contract
        forbids; the failure message points at the smoke remediation.
        """
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert not result.skipped
        assert "no --bit-equality-anchor passed" in result.message

    def test_auto_discovers_sibling_smoke_dir(self, tmp_path: Path) -> None:
        """Sprint 8.3: when ``manifest_dir.parent / 'smoke'`` exists,
        gate (g) uses it as the anchor without needing the CLI flag.
        With no provenance overlap (smoke is empty here) the gate
        FAILS with the 'no overlap' message rather than the
        'no anchor' one, confirming the auto-discovery branch fired.
        """
        # Create the v1-like manifest under <root>/v1/manifest.json
        # and a sibling empty <root>/smoke/ directory.
        v1_dir = tmp_path / "v1"
        smoke_dir = tmp_path / "smoke"
        smoke_dir.mkdir()
        path = _write_manifest(v1_dir, sweep_name="synth", scenarios=[])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert not result.skipped
        # The empty smoke dir means no provenance files match -- the
        # auto-discovery fired (otherwise the message would be the
        # 'no --bit-equality-anchor' one above).
        assert "no provenance files in v1 manifest matched smoke anchor" in result.message
        assert str(smoke_dir) in result.message

    def test_fails_when_anchor_dir_missing(self, tmp_path: Path) -> None:
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(
            manifest,
            manifest_dir=path.parent,
            bit_equality_anchor=tmp_path / "no_such_dir",
        )
        assert not result.passed

    def test_passes_for_byte_equal_provenance(self, tmp_path: Path) -> None:
        shard = tmp_path / "shard.h5"
        _write_synth_shard(shard)
        prov_text = (
            json.dumps({"scenario_id": "x", "wall_clock_seconds": 0.0}, sort_keys=True, indent=2)
            + "\n"
        )
        prov_path = shard.with_suffix(".provenance.json")
        prov_path.write_text(prov_text, encoding="utf-8")

        anchor_dir = tmp_path / "anchor"
        anchor_dir.mkdir()
        (anchor_dir / prov_path.name).write_text(prov_text, encoding="utf-8")

        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
        )
        entry["provenance_path"] = str(prov_path)
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(
            manifest, manifest_dir=path.parent, bit_equality_anchor=anchor_dir
        )
        assert result.passed, result.message

    def test_fails_when_provenance_diverges(self, tmp_path: Path) -> None:
        shard = tmp_path / "shard.h5"
        _write_synth_shard(shard)
        live_text = json.dumps({"k": 1, "wall_clock_seconds": 0.0}, sort_keys=True, indent=2) + "\n"
        anchor_text = (
            json.dumps({"k": 2, "wall_clock_seconds": 0.0}, sort_keys=True, indent=2) + "\n"
        )
        prov_path = shard.with_suffix(".provenance.json")
        prov_path.write_text(live_text, encoding="utf-8")
        anchor_dir = tmp_path / "anchor"
        anchor_dir.mkdir()
        (anchor_dir / prov_path.name).write_text(anchor_text, encoding="utf-8")
        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
        )
        entry["provenance_path"] = str(prov_path)
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(
            manifest, manifest_dir=path.parent, bit_equality_anchor=anchor_dir
        )
        assert not result.passed

    def test_passes_for_cross_sweep_anchor_with_only_sweep_name_diff(self, tmp_path: Path) -> None:
        """Sprint 8.4 cross-sweep contract.

        The smoke anchor is generated under sweep_name="smoke" while
        the live v1 manifest sits at sweep_name="v1". The 2026-05-07
        validate_v1 trace flagged 12/12 provenance.json mismatches
        with a uniform +3-byte delta in the anchor (len('"smoke"') -
        len('"v1"') == 3) -- a structural artifact of the per-sweep
        identity field, not a real reproducibility defect. The gate
        must fall through from byte-equality to JSON-structural
        equality (modulo the documented per-sweep fields) and PASS
        when only sweep_name differs.

        This regression test pins that contract: change the
        normalization set in ``gate_g_bit_equality`` and this test
        will tell you whether you broke the v1 acceptance workflow.
        """
        shard = tmp_path / "shard.h5"
        _write_synth_shard(shard)
        # Identical content modulo sweep_name.
        live_obj = {
            "scenario_id": "tierB__ch_awgn__atk_null__bl_olla__seed_0",
            "schema_version": "v1.0",
            "sweep_name": "v1",
            "wall_clock_seconds": 0.0,
            "git_commit": "abc123",
        }
        anchor_obj = {**live_obj, "sweep_name": "smoke"}
        prov_path = shard.with_suffix(".provenance.json")
        prov_path.write_text(json.dumps(live_obj, sort_keys=True, indent=2), encoding="utf-8")
        anchor_dir = tmp_path / "anchor"
        anchor_dir.mkdir()
        (anchor_dir / prov_path.name).write_text(
            json.dumps(anchor_obj, sort_keys=True, indent=2), encoding="utf-8"
        )
        # Confirm the synthetic input reproduces the 3-byte delta
        # observed in the field log -- if this assertion fails, the
        # test fixture is no longer modelling the real defect.
        live_size = prov_path.stat().st_size
        anchor_size = (anchor_dir / prov_path.name).stat().st_size
        assert anchor_size - live_size == 3, (
            f"fixture must reproduce the field-observed +3-byte delta "
            f"(anchor={anchor_size}, live={live_size})"
        )
        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
        )
        entry["provenance_path"] = str(prov_path)
        path = _write_manifest(tmp_path, sweep_name="v1", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(
            manifest, manifest_dir=path.parent, bit_equality_anchor=anchor_dir
        )
        assert result.passed, result.message

    def test_skips_when_git_commits_differ_post_9_4(self, tmp_path: Path) -> None:
        """Sprint 9.4 follow-up: cross-epoch skip. When the live
        shard's embedded ``git_commit`` differs from the anchor's,
        the build crossed a code-and-YAML boundary and structural
        drift is expected by construction (e.g. Sprint 9.3 Phase A's
        rank-2 MIMO upgrade added ``ue_rank`` and ``codebook_name``
        to the TDL channel YAMLs that pre-9.3 shards on disk cannot
        have). The gate's contract is "shards built under the same
        code as the anchor must be byte-equal modulo the documented
        normalization"; cross-epoch shards are SKIPPED with a
        diagnostic entry, not failed. This is the field-observed
        case: the post-Sprint-9.4 v1 build run had 8 of 10 residual
        mismatches whose live git_commit (May-7 build) differed from
        the freshly-rebuilt smoke anchor's git_commit (current
        build). Those shards reflected a deliberate scope-preservation
        decision documented in the channel YAMLs, not a defect.
        """
        shard = tmp_path / "shard.h5"
        _write_synth_shard(shard)
        live_obj = {
            "scenario_id": "tierB__ch_tdl_c__atk_null__bl_olla__seed_0",
            "schema_version": "1.3",
            "sweep_name": "v1",
            "wall_clock_seconds": 0.0,
            "git_commit": "e7c8e96",  # May 7 commit
            "versions": {"sionna": "2.0.1", "torch": "2.4.0", "schema": "1.3"},
            "resolved_config": {
                "channel": {
                    "channel_config": {
                        "num_bs_ant": 1,  # pre-Sprint-9.3 SISO
                        "num_ut_ant": 1,
                    },
                },
            },
        }
        # Anchor: same scenario, but built under current code with
        # the Sprint 9.3 Phase A rank-2 MIMO upgrade.
        anchor_obj = {
            **live_obj,
            "sweep_name": "smoke",
            "schema_version": "1.4",
            "git_commit": "a08be0a",  # current commit
            "versions": {"sionna": "2.0.1", "torch": "2.4.0", "schema": "1.4"},
            "resolved_config": {
                "channel": {
                    "channel_config": {
                        "num_bs_ant": 2,  # post-Sprint-9.3 MIMO
                        "num_ut_ant": 2,
                    },
                    "codebook_name": "type1_2port",
                    "ue_rank": 2,
                },
            },
        }
        prov_path = shard.with_suffix(".provenance.json")
        prov_path.write_text(json.dumps(live_obj, sort_keys=True, indent=2), encoding="utf-8")
        anchor_dir = tmp_path / "anchor"
        anchor_dir.mkdir()
        (anchor_dir / prov_path.name).write_text(
            json.dumps(anchor_obj, sort_keys=True, indent=2), encoding="utf-8"
        )
        entry = _manifest_entry(
            scenario_id="tierB__ch_tdl_c__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="tdl_c",
            attack="null",
            baseline="olla",
            seed=0,
        )
        entry["provenance_path"] = str(prov_path)
        path = _write_manifest(tmp_path, sweep_name="v1", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(
            manifest, manifest_dir=path.parent, bit_equality_anchor=anchor_dir
        )
        # Cross-epoch skip means the gate passes (no mismatches) but
        # records the skip in details.cross_epoch_skipped.
        assert result.passed, result.message
        details = result.details
        assert details["n_cross_epoch_skipped"] == 1
        assert details["n_checked"] == 0
        skipped = details["cross_epoch_skipped"][0]
        assert skipped["live_git_commit"] == "e7c8e96"
        assert skipped["anchor_git_commit"] == "a08be0a"
        assert "cross-epoch skipped" in result.message

    def test_passes_when_only_strength_grid_differs_post_9_4(self, tmp_path: Path) -> None:
        """Sprint 9.4 follow-up: ``resolved_config.attack.strength_grid``
        is normalized away. This is the sweep axis description; the
        per-scenario realized strength lives in
        ``resolved_config.attack.operator.<strength_field>`` and is
        NOT normalized. The Sprint 9.4 axis-1 redesign extended
        over_report.yaml's ``strength_grid`` from 6 to 15 entries,
        which caused every pre-9.4 over_report shard's provenance to
        structurally drift from the freshly-rebuilt smoke. The
        per-scenario data is unchanged; only the YAML's list-of-grid
        description differs. Normalizing this away is correct.

        This test uses the SAME ``git_commit`` on both sides so the
        cross-epoch skip does NOT trigger -- it exercises the
        same-epoch normalization path. The field-observed case had
        both effects simultaneously (different git_commits AND
        different strength_grid); each is tested in its own test.
        """
        shard = tmp_path / "shard.h5"
        _write_synth_shard(shard)
        common_commit = "a08be0a"
        live_obj = {
            "scenario_id": "tierB__ch_awgn__atk_over_report__bl_olla__seed_0",
            "schema_version": "1.4",
            "sweep_name": "v1",
            "wall_clock_seconds": 0.0,
            "git_commit": common_commit,
            "versions": {"sionna": "2.0.1", "torch": "2.4.0", "schema": "1.4"},
            "resolved_config": {
                "attack": {
                    "strength_grid": [0.0, 3.0, 6.0, 9.0, 12.0, 15.0],
                    "strength_field": "strength_db",
                    "operator": {"strength_db": 9.0},
                },
            },
        }
        # Anchor: same scenario, same operator strength_db, but
        # different strength_grid (the YAML extension).
        anchor_obj = {
            **live_obj,
            "sweep_name": "smoke",
            "resolved_config": {
                "attack": {
                    "strength_grid": [
                        0.0,
                        3.0,
                        6.0,
                        9.0,
                        12.0,
                        15.0,
                        16.0,
                        17.0,
                        18.0,
                        19.0,
                        20.0,
                        21.0,
                        24.0,
                        27.0,
                        30.0,
                    ],
                    "strength_field": "strength_db",
                    "operator": {"strength_db": 9.0},
                },
            },
        }
        prov_path = shard.with_suffix(".provenance.json")
        prov_path.write_text(json.dumps(live_obj, sort_keys=True, indent=2), encoding="utf-8")
        anchor_dir = tmp_path / "anchor"
        anchor_dir.mkdir()
        (anchor_dir / prov_path.name).write_text(
            json.dumps(anchor_obj, sort_keys=True, indent=2), encoding="utf-8"
        )
        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_over_report__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="over_report",
            baseline="olla",
            seed=0,
        )
        entry["provenance_path"] = str(prov_path)
        path = _write_manifest(tmp_path, sweep_name="v1", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(
            manifest, manifest_dir=path.parent, bit_equality_anchor=anchor_dir
        )
        assert result.passed, result.message
        # Same-epoch comparison -- this is in n_checked, NOT in skip.
        assert result.details["n_checked"] == 1
        assert result.details["n_cross_epoch_skipped"] == 0

    def test_fails_when_same_epoch_operator_strength_differs(self, tmp_path: Path) -> None:
        """The strength_grid normalization must NOT mask a divergence
        on the per-scenario realized strength
        (``resolved_config.attack.operator.strength_db``). Two shards
        built under the same commit but with different operator
        strengths are by definition not the same scenario; the gate
        must fail.
        """
        shard = tmp_path / "shard.h5"
        _write_synth_shard(shard)
        common_commit = "a08be0a"
        live_obj = {
            "scenario_id": "tierB__ch_awgn__atk_over_report__bl_olla__seed_0",
            "schema_version": "1.4",
            "sweep_name": "v1",
            "wall_clock_seconds": 0.0,
            "git_commit": common_commit,
            "resolved_config": {
                "attack": {
                    "strength_grid": [0.0, 9.0],
                    "operator": {"strength_db": 9.0},
                },
            },
        }
        anchor_obj = {
            **live_obj,
            "sweep_name": "smoke",
            "resolved_config": {
                "attack": {
                    "strength_grid": [0.0, 9.0],
                    "operator": {"strength_db": 15.0},  # real divergence
                },
            },
        }
        prov_path = shard.with_suffix(".provenance.json")
        prov_path.write_text(json.dumps(live_obj, sort_keys=True, indent=2), encoding="utf-8")
        anchor_dir = tmp_path / "anchor"
        anchor_dir.mkdir()
        (anchor_dir / prov_path.name).write_text(
            json.dumps(anchor_obj, sort_keys=True, indent=2), encoding="utf-8"
        )
        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_over_report__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="over_report",
            baseline="olla",
            seed=0,
        )
        entry["provenance_path"] = str(prov_path)
        path = _write_manifest(tmp_path, sweep_name="v1", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(
            manifest, manifest_dir=path.parent, bit_equality_anchor=anchor_dir
        )
        assert not result.passed, result.message
        # The divergence is on operator.strength_db, which is NOT
        # normalized. Gate must fail.
        reasons = [m["reason"] for m in result.details["mismatches"]]
        assert any("structurally differs" in r for r in reasons), reasons

    def test_fails_when_cross_sweep_anchor_diverges_beyond_normalization(
        self, tmp_path: Path
    ) -> None:
        """Normalization must NOT mask real reproducibility defects.

        Under the Sprint 9.4 follow-up the normalization list grew to
        include ``git_commit``, ``schema_version``, and
        ``versions.schema``, and shards built under different
        ``git_commit`` values are SKIPPED via the cross-epoch path
        (tested separately in
        :meth:`test_skips_when_git_commits_differ_post_9_4`). This
        test exercises the *same-epoch* fail path: identical
        ``git_commit`` on both sides (so no skip), but the
        ``resolved_config.attack.operator`` block diverges. That
        block is per-scenario data, not normalized, so the gate must
        still fail.
        """
        shard = tmp_path / "shard.h5"
        _write_synth_shard(shard)
        common_commit = "a08be0a"
        live_obj = {
            "scenario_id": "tierB__ch_awgn__atk_null__bl_olla__seed_0",
            "sweep_name": "v1",
            "wall_clock_seconds": 0.0,
            "git_commit": common_commit,
            "resolved_config": {"attack": {"operator": {"strength_db": 9.0}}},
        }
        # Anchor diverges on legitimately-normalized fields
        # (sweep_name) AND on resolved_config -- the latter is the
        # real defect signal. SAME git_commit on both sides so the
        # cross-epoch skip does not trigger.
        anchor_obj = {
            **live_obj,
            "sweep_name": "smoke",
            "git_commit": common_commit,
            "resolved_config": {"attack": {"operator": {"strength_db": 15.0}}},
        }
        prov_path = shard.with_suffix(".provenance.json")
        prov_path.write_text(json.dumps(live_obj, sort_keys=True, indent=2), encoding="utf-8")
        anchor_dir = tmp_path / "anchor"
        anchor_dir.mkdir()
        (anchor_dir / prov_path.name).write_text(
            json.dumps(anchor_obj, sort_keys=True, indent=2), encoding="utf-8"
        )
        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
        )
        entry["provenance_path"] = str(prov_path)
        path = _write_manifest(tmp_path, sweep_name="v1", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_g_bit_equality(
            manifest, manifest_dir=path.parent, bit_equality_anchor=anchor_dir
        )
        assert not result.passed
        # The diagnostic message must clearly indicate that the
        # mismatch is structural, not a wall-clock or sweep-name
        # artifact -- otherwise the operator cannot tell at a glance
        # whether a re-run will help.
        assert result.details is not None
        reasons = [m["reason"] for m in result.details["mismatches"]]
        assert any("structurally differs" in r for r in reasons), reasons


# ---------------------------------------------------------------------------
# Gate (e) -- skip path + multi-UE selection (Sprint 8)
# ---------------------------------------------------------------------------


class TestGateE:
    def test_skips_when_no_pf_shards(self, tmp_path: Path) -> None:
        shard = tmp_path / "x.h5"
        _write_synth_shard(shard)
        entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_e_jain_fairness(manifest, manifest_dir=path.parent)
        assert result.skipped
        assert result.passed

    def test_skips_when_pf_baseline_is_single_ue(self, tmp_path: Path) -> None:
        """Sprint 8: gate (e) ONLY fires on multi-UE shards.

        A manifest entry that records ``baseline=pf`` but is
        single-UE (``num_ues=1, allocator=None``) must NOT trip
        the gate -- the Sprint 7 placeholder selection criterion
        would have falsely selected it.
        """
        shard = tmp_path / "x.h5"
        _write_synth_shard(shard)
        entry = _manifest_entry(
            scenario_id="tierA__ch_awgn__atk_null__bl_pf__seed_0",
            shard_path=shard,
            tier="A",
            channel="awgn",
            attack="null",
            baseline="pf",  # baseline name happens to be 'pf' but num_ues=1
            seed=0,
            num_ues=1,
            allocator=None,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_e_jain_fairness(manifest, manifest_dir=path.parent)
        assert result.skipped, result.message

    def test_passes_on_balanced_multiue_pf_shard(self, tmp_path: Path) -> None:
        """Sprint 8: gate (e) fires on multi-UE PF shards with
        ``allocator=pf`` and a Jain index in [0.85, 1.0].

        The synthesized shard distributes PRBs equally across 4
        UEs and marks every slot decoded, so Jain's index is
        exactly 1.0 -- well inside the [0.85, 1.0] band.
        """
        shard = tmp_path / "mu.h5"
        n_slots = 50
        n_ues = 4
        n_records = n_slots * n_ues
        # Equal per-UE PRB allocation -> Jain index = 1.0.
        ue_id = np.tile(np.arange(n_ues, dtype=np.uint8), n_slots)
        re_alloc = np.full(n_records, 273 * 11, dtype=np.int64)
        decoded = np.ones(n_records, dtype=np.uint8)
        code_rate = np.full(n_records, 0.5, dtype=np.float64)
        _write_synth_shard(
            shard,
            n_slots=n_records,
            extra_columns={
                "ue_id": ue_id,
                "num_allocated_re": re_alloc,
                "decoded": decoded,
                "code_rate": code_rate,
            },
        )
        entry = _manifest_entry(
            scenario_id="tierA__ch_uc__atk_null__bl_olla__seed_0__nues_4__alloc_pf",
            shard_path=shard,
            tier="A",
            channel="urban_canyon_multiue",
            attack="null",
            baseline="olla",  # inner controller, NOT 'pf'
            seed=0,
            num_ues=4,
            allocator="pf",
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_e_jain_fairness(manifest, manifest_dir=path.parent)
        assert result.passed, result.message
        assert not result.skipped
        per_shard = result.details["per_shard_jain"]
        assert len(per_shard) == 1
        assert per_shard[0] == pytest.approx(1.0, abs=1e-9)

    def test_fails_on_severely_unfair_multiue_pf_shard(self, tmp_path: Path) -> None:
        """Sprint 8: gate (e) fails when PF Jain falls below 0.85.

        Concentrating all delivered bits on UE 0 (with three
        completely starved UEs) gives Jain = 1/4 = 0.25, well
        below the [0.85, 1.0] band.
        """
        shard = tmp_path / "mu.h5"
        n_slots = 50
        n_ues = 4
        n_records = n_slots * n_ues
        ue_id = np.tile(np.arange(n_ues, dtype=np.uint8), n_slots)
        # Only UE 0 is allocated PRBs; UEs 1-3 are starved.
        re_alloc = np.where(ue_id == 0, 273 * 11, 0).astype(np.int64)
        decoded = np.ones(n_records, dtype=np.uint8)
        code_rate = np.full(n_records, 0.5, dtype=np.float64)
        _write_synth_shard(
            shard,
            n_slots=n_records,
            extra_columns={
                "ue_id": ue_id,
                "num_allocated_re": re_alloc,
                "decoded": decoded,
                "code_rate": code_rate,
            },
        )
        entry = _manifest_entry(
            scenario_id="tierA__ch_uc__atk_null__bl_olla__seed_0__nues_4__alloc_pf",
            shard_path=shard,
            tier="A",
            channel="urban_canyon_multiue",
            attack="null",
            baseline="olla",
            seed=0,
            num_ues=4,
            allocator="pf",
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_e_jain_fairness(manifest, manifest_dir=path.parent)
        assert not result.passed, result.message
        per_shard = result.details["per_shard_jain"]
        assert len(per_shard) == 1
        assert per_shard[0] == pytest.approx(0.25, abs=1e-9)


# ---------------------------------------------------------------------------
# Gate (b) -- skip path + Sprint 8 delta-form (single-channel synth)
# ---------------------------------------------------------------------------


class TestGateB:
    def test_skips_when_no_tier_b(self, tmp_path: Path) -> None:
        shard = tmp_path / "x.h5"
        _write_synth_shard(shard)
        entry = _manifest_entry(
            scenario_id="tierA__ch_awgn__atk_null__bl_olla__seed_0",
            shard_path=shard,
            tier="A",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_b_directional_signatures(manifest, manifest_dir=path.parent)
        assert result.skipped, result.message

    def test_skips_when_only_one_baseline_present(self, tmp_path: Path) -> None:
        """Sprint 8: the delta form requires BOTH null and
        over_report legs of BOTH OLLA and SALAD. A manifest
        missing any of the four (baseline, attack) cells must
        skip rather than pass.
        """
        # Only OLLA + null is present; over_report and SALAD legs
        # are missing entirely.
        shards = []
        for seed in (0, 1):
            shard = tmp_path / f"olla_null_{seed}.h5"
            _write_synth_shard(shard)
            shards.append(
                _manifest_entry(
                    scenario_id=f"tierB__ch_tdl_c__atk_null__bl_olla__seed_{seed}",
                    shard_path=shard,
                    tier="B",
                    channel="tdl_c",
                    attack="null",
                    baseline="olla",
                    seed=seed,
                )
            )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=shards)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_b_directional_signatures(manifest, manifest_dir=path.parent)
        assert result.passed
        # Per-channel skip is recorded as 'skipped: True' in details.
        per_channel = result.details["per_channel"]
        assert per_channel["tdl_c"]["skipped"]


# ---------------------------------------------------------------------------
# Gate (i) -- MIMO rank coverage on tier_b_mimo shards
# (Phase 4 Sprint 9.3 Phase A)
# ---------------------------------------------------------------------------


def _write_synth_mimo_shard(
    path: Path,
    *,
    n_slots: int = 20,
    scheduled_rank_values: np.ndarray | None = None,
    include_column: bool = True,
) -> None:
    """Minimal HDF5 shard carrying only the column gate (i) reads.

    ``include_column=False`` writes a shard without the
    ``scheduled_rank`` dataset (pre-Sprint-9.2 schema 1.3 shape)
    so the gate's "missing column" branch is exercised.
    """
    cols: dict[str, np.ndarray] = {}
    if include_column:
        if scheduled_rank_values is None:
            scheduled_rank_values = np.full(n_slots, 2, dtype=np.uint8)
        cols["scheduled_rank"] = scheduled_rank_values.astype(np.uint8)
    # A tiny "decoded" column gives the file at least one dataset so
    # h5py.File can be opened even when scheduled_rank is omitted.
    cols.setdefault("decoded", np.zeros(n_slots, dtype=np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for name, arr in cols.items():
            f.create_dataset(name, data=arr)


def _mimo_manifest_entry(
    *,
    scenario_id: str,
    shard_path: Path,
    channel: str,
    attack: str,
    baseline: str = "olla",
    seed: int = 0,
    strength_value: int = 1,
    strength_field: str = "strength",
) -> dict[str, Any]:
    """Tier-B MIMO synthetic manifest entry."""
    return _manifest_entry(
        scenario_id=scenario_id,
        shard_path=shard_path,
        tier="B",
        channel=channel,
        attack=attack,
        baseline=baseline,
        seed=seed,
        strength_value=strength_value,
        strength_field=strength_field,
    )


class TestGateI:
    """Sprint 9.3 Phase A: tier_b_mimo rank-coverage gate.

    Exercised against synthetic shards that materialize the six
    expected cells (2 channels x 3 spatial attacks) with controllable
    ``scheduled_rank`` columns. The gate's per-cell rank-2 assertion
    and union-level rank-1 assertion are tested independently so a
    regression in either branch is visible.
    """

    # Helper: produce the full 6-cell synthetic shard set with a
    # configurable scheduled_rank pattern per cell.
    @staticmethod
    def _build_full_cell_set(
        tmp_path: Path,
        *,
        sched_rank_by_cell: dict[tuple[str, str], np.ndarray],
        n_slots: int = 20,
    ) -> Path:
        """Materialize one shard per (channel, attack) cell, write a
        synthetic manifest, and return the manifest path."""
        scenarios: list[dict[str, Any]] = []
        for (ch, atk), sched in sched_rank_by_cell.items():
            shard = tmp_path / f"{ch}__{atk}__seed0.h5"
            _write_synth_mimo_shard(
                shard,
                n_slots=n_slots,
                scheduled_rank_values=sched,
            )
            scenarios.append(
                _mimo_manifest_entry(
                    scenario_id=f"tierB__ch_{ch}__atk_{atk}__strength_1__bl_olla__seed_0",
                    shard_path=shard,
                    channel=ch,
                    attack=atk,
                )
            )
        return _write_manifest(tmp_path, sweep_name="synth", scenarios=scenarios)

    def test_skips_when_no_tier_b_mimo_shards(self, tmp_path: Path) -> None:
        """v1.1 pre-Sprint-9.3 state: the manifest has no tier_b_mimo
        shards. Gate (i) is SKIPPED (not FAILED) so a v1.1 manifest
        continues to pass the suite. This is the load-bearing skip
        condition for backward compatibility."""
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_i_mimo_rank_coverage(manifest, manifest_dir=path.parent)
        assert result.skipped
        assert not result.passed  # skip semantics: passed=False, skipped=True
        assert result.details["expected_channels"] == ["tdl_c", "tdl_d"]
        assert result.details["expected_attacks"] == [
            "ri_inflate",
            "ri_deflate",
            "pmi_randomize",
        ]

    def test_skip_ignores_non_mimo_tier_b_shards(self, tmp_path: Path) -> None:
        """A manifest that only has the existing tier_b CSI-only
        shards (no RI/PMI on tdl_c/tdl_d) still skips, not fails."""
        shard = tmp_path / "tier_b_csi.h5"
        _write_synth_mimo_shard(shard)
        entry = _manifest_entry(
            scenario_id="tierB__ch_tdl_c__atk_over_report__strength_3__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="tdl_c",
            attack="over_report",
            baseline="olla",
            seed=0,
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_i_mimo_rank_coverage(manifest, manifest_dir=path.parent)
        assert result.skipped

    def test_passes_full_cell_set_with_rank_evidence(self, tmp_path: Path) -> None:
        """Six cells, every cell has a shard reaching rank=2; one of
        the cells (ri_deflate) also has a shard reaching rank=1.
        Gate passes.

        ri_inflate / pmi_randomize cells pin scheduled_rank at 2
        (no rank-fall under POLICY_TRUST). The ri_deflate cells
        carry a [2, 2, 1, 1, ...] pattern so the union-level
        rank-1 evidence requirement fires."""
        n = 20
        rank2_only = np.full(n, 2, dtype=np.uint8)
        rank2_then_rank1 = np.concatenate(
            [np.full(n // 2, 2, dtype=np.uint8), np.full(n - n // 2, 1, dtype=np.uint8)]
        )
        sched_by_cell: dict[tuple[str, str], np.ndarray] = {
            ("tdl_c", "ri_inflate"): rank2_only,
            ("tdl_c", "ri_deflate"): rank2_then_rank1,
            ("tdl_c", "pmi_randomize"): rank2_only,
            ("tdl_d", "ri_inflate"): rank2_only,
            ("tdl_d", "ri_deflate"): rank2_then_rank1,
            ("tdl_d", "pmi_randomize"): rank2_only,
        }
        path = self._build_full_cell_set(tmp_path, sched_rank_by_cell=sched_by_cell)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_i_mimo_rank_coverage(manifest, manifest_dir=path.parent)
        assert result.passed, result.message
        assert not result.skipped
        assert result.details["has_rank1_evidence"] is True
        assert result.details["union_min_scheduled_rank"] == 1
        # Every cell observed
        assert not result.details["missing_cells"]
        # Every cell reaches rank>=2
        for cell_key, max_rank in result.details["per_cell_max_scheduled_rank"].items():
            assert max_rank is not None
            assert max_rank >= 2, f"cell {cell_key!r} did not reach rank>=2"

    def test_fails_when_one_cell_misses_rank2(self, tmp_path: Path) -> None:
        """Five cells reach rank 2; one cell (tdl_c, ri_inflate)
        was materialized under a pre-Sprint-9.3 SISO geometry and
        sits at rank=1 throughout. Gate fails on sub-assertion (1).
        """
        n = 20
        rank2_only = np.full(n, 2, dtype=np.uint8)
        rank1_only = np.full(n, 1, dtype=np.uint8)
        rank2_then_rank1 = np.concatenate(
            [np.full(n // 2, 2, dtype=np.uint8), np.full(n - n // 2, 1, dtype=np.uint8)]
        )
        sched_by_cell: dict[tuple[str, str], np.ndarray] = {
            ("tdl_c", "ri_inflate"): rank1_only,  # the regression
            ("tdl_c", "ri_deflate"): rank2_then_rank1,
            ("tdl_c", "pmi_randomize"): rank2_only,
            ("tdl_d", "ri_inflate"): rank2_only,
            ("tdl_d", "ri_deflate"): rank2_then_rank1,
            ("tdl_d", "pmi_randomize"): rank2_only,
        }
        path = self._build_full_cell_set(tmp_path, sched_rank_by_cell=sched_by_cell)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_i_mimo_rank_coverage(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert not result.skipped
        failing = result.details["cells_failing_rank2"]
        assert len(failing) == 1
        assert failing[0]["channel"] == "tdl_c"
        assert failing[0]["attack"] == "ri_inflate"
        assert failing[0]["max_scheduled_rank"] == 1

    def test_fails_when_union_lacks_rank1_evidence(self, tmp_path: Path) -> None:
        """Every cell reaches rank=2 but no shard exhibits rank=1.
        Gate fails on sub-assertion (2) (union-level rank-1).

        This pattern is implausible under realistic ri_deflate
        runs but the gate must still catch it -- a regression in
        ri_deflate's strength clamp that pinned attacked.ri at 2
        regardless of strength would produce exactly this shape.
        """
        n = 20
        rank2_only = np.full(n, 2, dtype=np.uint8)
        sched_by_cell: dict[tuple[str, str], np.ndarray] = {
            (ch, atk): rank2_only
            for ch in ("tdl_c", "tdl_d")
            for atk in ("ri_inflate", "ri_deflate", "pmi_randomize")
        }
        path = self._build_full_cell_set(tmp_path, sched_rank_by_cell=sched_by_cell)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_i_mimo_rank_coverage(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert not result.skipped
        assert result.details["has_rank1_evidence"] is False
        # Every cell still hits rank>=2 individually -- the failure is
        # union-level only.
        assert not result.details["cells_failing_rank2"]

    def test_fails_when_a_cell_is_completely_missing(self, tmp_path: Path) -> None:
        """Materialize only five of the six expected cells (drop
        (tdl_d, pmi_randomize)). The gate fires (not skipped) and
        fails because the missing cell cannot have rank-2 evidence.
        """
        n = 20
        rank2_only = np.full(n, 2, dtype=np.uint8)
        rank2_then_rank1 = np.concatenate(
            [np.full(n // 2, 2, dtype=np.uint8), np.full(n - n // 2, 1, dtype=np.uint8)]
        )
        sched_by_cell: dict[tuple[str, str], np.ndarray] = {
            ("tdl_c", "ri_inflate"): rank2_only,
            ("tdl_c", "ri_deflate"): rank2_then_rank1,
            ("tdl_c", "pmi_randomize"): rank2_only,
            ("tdl_d", "ri_inflate"): rank2_only,
            ("tdl_d", "ri_deflate"): rank2_then_rank1,
            # ("tdl_d", "pmi_randomize") deliberately omitted
        }
        path = self._build_full_cell_set(tmp_path, sched_rank_by_cell=sched_by_cell)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_i_mimo_rank_coverage(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert not result.skipped
        missing = [tuple(c) for c in result.details["missing_cells"]]
        assert ("tdl_d", "pmi_randomize") in missing

    def test_fails_when_scheduled_rank_column_missing(self, tmp_path: Path) -> None:
        """Pre-Sprint-9.2 schema 1.3 shard (no ``scheduled_rank``
        column) cannot contribute to the rank-2 evidence. With one
        such shard per cell and no fallback shards, every cell
        fails sub-assertion (1) and the count of skipped-due-to-
        missing-column shards equals the number of expected cells.
        """
        scenarios: list[dict[str, Any]] = []
        for ch in ("tdl_c", "tdl_d"):
            for atk in ("ri_inflate", "ri_deflate", "pmi_randomize"):
                shard = tmp_path / f"{ch}__{atk}__legacy.h5"
                _write_synth_mimo_shard(shard, include_column=False)
                scenarios.append(
                    _mimo_manifest_entry(
                        scenario_id=(f"tierB__ch_{ch}__atk_{atk}__strength_1__bl_olla__seed_0"),
                        shard_path=shard,
                        channel=ch,
                        attack=atk,
                    )
                )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=scenarios)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_i_mimo_rank_coverage(manifest, manifest_dir=path.parent)
        assert not result.passed
        assert not result.skipped
        # All six shards landed in the missing-column bucket.
        assert len(result.details["skipped_missing_scheduled_rank"]) == 6
        # Every cell consequently has max=None and fails rank-2.
        assert len(result.details["cells_failing_rank2"]) == 6


# ---------------------------------------------------------------------------
# Gate (m) -- three-way controller separation on multi-rank channels
# (Phase 4 Sprint 9.3 Phase B)
# ---------------------------------------------------------------------------


def _write_synth_bler_shard(
    path: Path,
    *,
    n_slots: int = 50,
    decoded_fraction: float = 1.0,
) -> None:
    """Minimal HDF5 shard carrying ONLY the two columns gate (m)
    reads (``decoded``, ``num_allocated_re``).

    ``decoded_fraction`` controls the per-shard empirical BLER:
    ``decoded_fraction=1.0`` -> BLER=0.0; ``0.0`` -> BLER=1.0;
    intermediate values -> intermediate BLER.
    """
    n_decoded = round(n_slots * decoded_fraction)
    decoded = np.zeros(n_slots, dtype=np.uint8)
    decoded[:n_decoded] = 1
    num_re = np.full(n_slots, 100, dtype=np.int64)  # every slot scheduled
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("decoded", data=decoded)
        f.create_dataset("num_allocated_re", data=num_re)


def _make_gate_m_manifest(
    tmp_path: Path,
    *,
    cells: dict[tuple[str, str, str, float], list[tuple[tuple[str, str, int], float]]],
    include_null: bool = True,
    null_bler: float = 0.05,
    n_null_pairs: int = 4,
) -> Path:
    """Build a synthetic manifest for gate (m) testing.

    Parameters
    ----------
    cells
        ``{(channel, attack, baseline, strength_value):
        [((traffic, mobility, seed), attacked_bler), ...]}``.
        One attacked shard is materialized per pair-key entry.
    include_null
        When ``True`` (default), also materialize matched null-leg
        shards at ``attack="null"`` with ``null_bler`` across
        ``n_null_pairs`` synthetic pair keys (``traffic_X``,
        ``mob_X``, seeds 0..N-1).
    """
    scenarios: list[dict[str, Any]] = []
    shard_idx = 0

    for (channel, attack, baseline, strength_value), pair_entries in cells.items():
        for (traffic, mobility, seed), bler in pair_entries:
            shard_idx += 1
            shard = tmp_path / f"attacked_{shard_idx}.h5"
            _write_synth_bler_shard(shard, decoded_fraction=1.0 - bler)
            sid_strength = (
                str(int(strength_value))
                if float(strength_value).is_integer()
                else str(strength_value)
            )
            scenarios.append(
                _manifest_entry(
                    scenario_id=(
                        f"tierA__ch_{channel}__atk_{attack}__strength_{sid_strength}__"
                        f"bl_{baseline}__tr_{traffic}__mob_{mobility}__seed_{seed}"
                    ),
                    shard_path=shard,
                    tier="A",
                    channel=channel,
                    attack=attack,
                    baseline=baseline,
                    seed=seed,
                    strength_value=strength_value,
                    strength_field="strength",
                    traffic=traffic,
                    mobility=mobility,
                    n_slots=50,
                )
            )

    if include_null:
        # Derive the set of (channel, baseline) combinations actually
        # touched by the attacked-leg cells; emit one null-leg shard
        # per combination per pair key.
        ch_bl_pairs: set[tuple[str, str]] = {(ch, bl) for (ch, _atk, bl, _sv) in cells}
        for channel, baseline in ch_bl_pairs:
            for i in range(n_null_pairs):
                shard_idx += 1
                shard = tmp_path / f"null_{shard_idx}.h5"
                _write_synth_bler_shard(shard, decoded_fraction=1.0 - null_bler)
                scenarios.append(
                    _manifest_entry(
                        scenario_id=(
                            f"tierA__ch_{channel}__atk_null__strength_0__bl_{baseline}__"
                            f"tr_traffic_{i}__mob_mob_{i}__seed_{i}"
                        ),
                        shard_path=shard,
                        tier="A",
                        channel=channel,
                        attack="null",
                        baseline=baseline,
                        seed=i,
                        strength_value=0,
                        strength_field="strength",
                        traffic=f"traffic_{i}",
                        mobility=f"mob_{i}",
                        n_slots=50,
                    )
                )

    return _write_manifest(tmp_path, sweep_name="synth", scenarios=scenarios)


def _full_cell_set_with_uniform_harm(
    tmp_path: Path,
    *,
    n_pairs: int = 4,
    attacked_bler: float = 0.50,
    null_bler: float = 0.05,
    strength_value: int = 1,
    baselines: tuple[str, ...] = ("olla", "salad", "salad_cqi"),
) -> Path:
    """Convenience: every (channel, attack) cell has every baseline
    substantiated by a clear BLER gap, at one strength value, across
    ``n_pairs`` pair keys."""
    cells: dict[tuple[str, str, str, float], list[tuple[tuple[str, str, int], float]]] = {}
    for channel in ("cdl_a", "tdl_c", "tdl_d"):
        for attack in ("ri_inflate", "ri_deflate", "pmi_randomize"):
            for baseline in baselines:
                cells[(channel, attack, baseline, float(strength_value))] = [
                    ((f"traffic_{i}", f"mob_{i}", i), attacked_bler) for i in range(n_pairs)
                ]
    return _make_gate_m_manifest(tmp_path, cells=cells, null_bler=null_bler, n_null_pairs=n_pairs)


class TestGateM:
    """Sprint 9.3 Phase B / Sprint 9.7 Phase C: three-way separation gate.

    Sprint 9.7 Phase C rewrote the gate from the Sprint 9.3
    ``n_baselines_substantiated`` count to a per-baseline
    HARMED / INERT / ADAPTED / SILENT classification: a cell fails
    only on a SILENT or INDETERMINATE baseline, and the gate
    additionally requires ``_GATE_M_MIN_HARMABLE_BASELINES`` baselines
    to be HARMED somewhere. These tests track that model.

    Synthetic fixtures inject controllable per-shard BLER values
    via the ``decoded`` column. Every test pins the bootstrap
    rng_seed=14 invariant (the seed-allocation block in
    configs/sweep/v1.yaml claims seed 14 for G4)."""

    def test_skips_when_no_spatial_attack_shards(self, tmp_path: Path) -> None:
        """v1.1 pre-Sprint-9.3 state: no multi-rank spatial-attack
        shards present. Gate skips (does not fail)."""
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert result.skipped
        assert not result.passed

    def test_skip_ignores_csi_only_attacks(self, tmp_path: Path) -> None:
        """A manifest with only CSI-only shards (over_report,
        harq_tamper, etc.) still skips gate (m); the gate only
        consumes spatial-family attacks."""
        shard = tmp_path / "csi_shard.h5"
        _write_synth_bler_shard(shard, decoded_fraction=0.5)
        entry = _manifest_entry(
            scenario_id="tierB__ch_tdl_c__atk_over_report__strength_6__bl_olla__seed_0",
            shard_path=shard,
            tier="B",
            channel="tdl_c",
            attack="over_report",
            baseline="olla",
            seed=0,
            strength_value=6,
            strength_field="strength_db",
        )
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[entry])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert result.skipped

    def test_passes_when_every_baseline_harmed(self, tmp_path: Path) -> None:
        """Synthetic best case: every (channel, attack) cell shows a
        strong attacked-vs-null BLER gap on all three baselines, so
        every (cell, baseline) classifies HARMED. Every cell passes
        and the gate passes with 3/3 baselines harmable.

        Sprint 9.7 Phase C rewrote gate (m) from the Sprint 9.3
        ``n_baselines_substantiated`` count to a per-baseline
        HARMED / INERT / ADAPTED / SILENT classification (see the
        gate docstring); this test pins the all-HARMED arm of that
        model.
        """
        path = _full_cell_set_with_uniform_harm(tmp_path, attacked_bler=0.50, null_bler=0.05)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert result.passed, result.message
        assert not result.skipped
        for cell_diag in result.details["per_cell"].values():
            assert cell_diag["passed"]
            assert set(cell_diag["classifications"].values()) == {"harmed"}
            assert not cell_diag["silent_baselines"]
            assert not cell_diag["indeterminate_baselines"]
        assert result.details["any_baseline_harmed"]
        assert result.details["harmable_baselines"] == ["olla", "salad", "salad_cqi"]

    def test_passes_when_a_baseline_is_inert(self, tmp_path: Path) -> None:
        """A baseline that shows zero harm is INERT, not a failure.

        Each cell harms olla and salad (BLER gap 0.50 vs null 0.05)
        but leaves salad_cqi bit-identical to its null leg (the
        paper's compensating-baseline case). Under the Sprint 9.7
        classification model salad_cqi classifies INERT, the cell
        still passes -- a cell fails only on a SILENT or
        INDETERMINATE baseline -- and the gate passes because 2/3
        baselines are harmable somewhere, satisfying the gate-level
        ``_GATE_M_MIN_HARMABLE_BASELINES`` floor.
        """
        cells: dict[tuple[str, str, str, float], list[tuple[tuple[str, str, int], float]]] = {}
        for channel in ("cdl_a", "tdl_c", "tdl_d"):
            for attack in ("ri_inflate", "ri_deflate", "pmi_randomize"):
                # olla / salad: clear BLER gap (0.50 vs null 0.05) -> HARMED.
                # salad_cqi: attacked BLER == null BLER, and the synthetic
                # shard writer is deterministic in decoded_fraction, so the
                # attacked and null shards are bit-identical -> every
                # per-pair difference is exactly 0.0 -> INERT.
                for baseline, attacked_bler in (
                    ("olla", 0.50),
                    ("salad", 0.50),
                    ("salad_cqi", 0.05),
                ):
                    cells[(channel, attack, baseline, 1.0)] = [
                        ((f"traffic_{i}", f"mob_{i}", i), attacked_bler) for i in range(4)
                    ]
        path = _make_gate_m_manifest(tmp_path, cells=cells, null_bler=0.05, n_null_pairs=4)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert result.passed, result.message
        for cell_diag in result.details["per_cell"].values():
            assert cell_diag["passed"]
            classifications = cell_diag["classifications"]
            assert classifications["olla"] == "harmed"
            assert classifications["salad"] == "harmed"
            assert classifications["salad_cqi"] == "inert"
        # INERT baselines are not "harmable"; only olla + salad are.
        assert result.details["harmable_baselines"] == ["olla", "salad"]

    def test_fails_when_too_few_baselines_harmable(self, tmp_path: Path) -> None:
        """The gate fails when fewer than
        ``_GATE_M_MIN_HARMABLE_BASELINES`` baselines are HARMED on
        any cell -- the three-way attack surface is asserted but not
        demonstrated.

        Here only olla is ever harmed; salad and salad_cqi stay
        bit-identical to their null legs on every cell, so they
        classify INERT everywhere. Every individual cell still
        passes (INERT is not a per-cell failure), so this is a
        GATE-level failure, not a cell-level one: ``cells_failing``
        is empty and the verdict turns on ``harmable_baselines``.

        This replaces the obsolete Sprint 9.3
        ``test_fails_when_one_cell_has_only_1of3_baselines``: under
        the Sprint 9.7 model a single cell with 1/3 harmed baselines
        is NOT a failure -- the other two being INERT is fine -- so
        the floor that actually bites is the gate-level
        harmable-baseline count.
        """
        cells: dict[tuple[str, str, str, float], list[tuple[tuple[str, str, int], float]]] = {}
        for channel in ("cdl_a", "tdl_c", "tdl_d"):
            for attack in ("ri_inflate", "ri_deflate", "pmi_randomize"):
                for baseline in ("olla", "salad", "salad_cqi"):
                    # Only olla shows harm anywhere; salad / salad_cqi stay
                    # bit-identical to null -> INERT on every cell.
                    bler = 0.50 if baseline == "olla" else 0.05
                    cells[(channel, attack, baseline, 1.0)] = [
                        ((f"traffic_{i}", f"mob_{i}", i), bler) for i in range(4)
                    ]
        path = _make_gate_m_manifest(tmp_path, cells=cells, null_bler=0.05, n_null_pairs=4)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert not result.passed
        # Gate-level failure: every cell individually passes (no
        # SILENT / INDETERMINATE baseline), but only 1/3 baselines
        # are harmable.
        assert result.details["cells_failing"] == []
        assert result.details["harmable_baselines"] == ["olla"]
        assert "1 of 3 baselines" in result.message

    def test_fails_when_cell_has_indeterminate_baseline(self, tmp_path: Path) -> None:
        """A cell with an INDETERMINATE baseline -- one with no usable
        strength>0 leg -- fails that cell, and the cell is reported
        in ``cells_failing``.

        Here (cdl_a, ri_inflate) gives salad_cqi only 2 paired
        samples, below ``_GATE_M_MIN_SEEDS_FOR_CI`` (3), so its sole
        strength leg is skipped for the bootstrap and the baseline
        classifies INDETERMINATE. Every other (cell, baseline) is
        cleanly HARMED. The spec requires every declared cell to be
        evaluable, so the cell -- and therefore the gate -- fails.

        This preserves the ``cells_failing`` per-cell-failure
        coverage the obsolete
        ``test_fails_when_one_cell_has_only_1of3_baselines`` used to
        provide.
        """
        cells: dict[tuple[str, str, str, float], list[tuple[tuple[str, str, int], float]]] = {}
        for channel in ("cdl_a", "tdl_c", "tdl_d"):
            for attack in ("ri_inflate", "ri_deflate", "pmi_randomize"):
                for baseline in ("olla", "salad", "salad_cqi"):
                    if (channel, attack, baseline) == ("cdl_a", "ri_inflate", "salad_cqi"):
                        # Only 2 paired samples -> below the CI minimum
                        # -> the sole strength leg is skipped -> the
                        # baseline classifies INDETERMINATE.
                        n_pairs = 2
                    else:
                        n_pairs = 4
                    cells[(channel, attack, baseline, 1.0)] = [
                        ((f"traffic_{i}", f"mob_{i}", i), 0.50) for i in range(n_pairs)
                    ]
        path = _make_gate_m_manifest(tmp_path, cells=cells, null_bler=0.05, n_null_pairs=4)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert not result.passed
        offending = result.details["per_cell"]["cdl_a__ri_inflate"]
        assert not offending["passed"]
        assert "salad_cqi" in offending["indeterminate_baselines"]
        failing_pairs = {
            (entry["channel"], entry["attack"]) for entry in result.details["cells_failing"]
        }
        assert ("cdl_a", "ri_inflate") in failing_pairs

    def test_fails_when_a_cell_is_completely_missing(self, tmp_path: Path) -> None:
        """8 of 9 cells fully populated; one cell missing entirely.
        Gate must report the missing cell as a failure (matches
        gate (i)'s contract)."""
        cells: dict[tuple[str, str, str, float], list[tuple[tuple[str, str, int], float]]] = {}
        for channel in ("cdl_a", "tdl_c", "tdl_d"):
            for attack in ("ri_inflate", "ri_deflate", "pmi_randomize"):
                if (channel, attack) == ("tdl_d", "pmi_randomize"):
                    continue  # deliberately drop one cell
                for baseline in ("olla", "salad", "salad_cqi"):
                    cells[(channel, attack, baseline, 1.0)] = [
                        ((f"traffic_{i}", f"mob_{i}", i), 0.50) for i in range(4)
                    ]
        path = _make_gate_m_manifest(tmp_path, cells=cells, null_bler=0.05, n_null_pairs=4)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert not result.passed
        failing = {(entry["channel"], entry["attack"]) for entry in result.details["cells_failing"]}
        assert ("tdl_d", "pmi_randomize") in failing

    def test_skips_per_strength_leg_below_min_pair_count(self, tmp_path: Path) -> None:
        """A strength leg with fewer than the bootstrap-minimum
        paired samples (3) is per-strength SKIPPED. The baseline
        does NOT count toward the cell threshold from that
        skipped leg, but other strength legs of the same baseline
        can still substantiate it."""
        cells: dict[tuple[str, str, str, float], list[tuple[tuple[str, str, int], float]]] = {}
        # Two strength legs per cell: strength=1 has 2 pairs (skipped),
        # strength=2 has 4 pairs (counted). Every (channel, attack)
        # ends up substantiated through the strength=2 leg only.
        for channel in ("cdl_a", "tdl_c", "tdl_d"):
            for attack in ("ri_inflate", "ri_deflate", "pmi_randomize"):
                for baseline in ("olla", "salad", "salad_cqi"):
                    # Strength=1, 2 pairs -> skipped below min
                    cells[(channel, attack, baseline, 1.0)] = [
                        ((f"traffic_{i}", f"mob_{i}", i), 0.50) for i in range(2)
                    ]
                    # Strength=2, 4 pairs -> counted
                    cells[(channel, attack, baseline, 2.0)] = [
                        ((f"traffic_{i}", f"mob_{i}", i), 0.50) for i in range(4)
                    ]
        path = _make_gate_m_manifest(tmp_path, cells=cells, null_bler=0.05, n_null_pairs=4)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert result.passed, result.message
        # Look at one cell -- find the strength=1 skip record.
        cell_diag = result.details["per_cell"]["cdl_a__ri_inflate"]
        olla_diag = cell_diag["per_baseline"]["olla"]
        strength_1_record = next(r for r in olla_diag["per_strength"] if r["strength_value"] == 1.0)
        assert strength_1_record.get("skipped") is True

    def test_substantiation_uses_at_least_one_strength_leg(self, tmp_path: Path) -> None:
        """A baseline counts as substantiated if AT LEAST ONE of
        its strength legs has CI excluding zero. We construct a
        case where strength=1 shows no harm but strength=2 does,
        and assert the baseline is counted."""
        cells: dict[tuple[str, str, str, float], list[tuple[tuple[str, str, int], float]]] = {}
        for channel in ("cdl_a", "tdl_c", "tdl_d"):
            for attack in ("ri_inflate", "ri_deflate", "pmi_randomize"):
                for baseline in ("olla", "salad", "salad_cqi"):
                    # Strength=1: no harm
                    cells[(channel, attack, baseline, 1.0)] = [
                        ((f"traffic_{i}", f"mob_{i}", i), 0.05) for i in range(4)
                    ]
                    # Strength=2: clear harm
                    cells[(channel, attack, baseline, 2.0)] = [
                        ((f"traffic_{i}", f"mob_{i}", i), 0.50) for i in range(4)
                    ]
        path = _make_gate_m_manifest(tmp_path, cells=cells, null_bler=0.05, n_null_pairs=4)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert result.passed, result.message

    def test_no_null_leg_fails_with_clear_reason(self, tmp_path: Path) -> None:
        """Attacked shards present but no null leg means there's
        nothing to pair against. The gate reports the missing-null
        condition rather than crashing."""
        cells: dict[tuple[str, str, str, float], list[tuple[tuple[str, str, int], float]]] = {}
        for channel in ("cdl_a", "tdl_c", "tdl_d"):
            for attack in ("ri_inflate", "ri_deflate", "pmi_randomize"):
                cells[(channel, attack, "olla", 1.0)] = [
                    (("t", "m", 0), 0.50),
                    (("t", "m", 1), 0.50),
                    (("t", "m", 2), 0.50),
                    (("t", "m", 3), 0.50),
                ]
        path = _make_gate_m_manifest(tmp_path, cells=cells, include_null=False)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_m_three_way_separation_on_multirank_channels(
            manifest, manifest_dir=path.parent
        )
        assert not result.passed
        # Every cell should fail with reason mentioning missing legs.
        for cell_diag in result.details["per_cell"].values():
            assert "missing" in cell_diag.get("reason", ""), cell_diag


# ---------------------------------------------------------------------------
# Phase 4 Sprint 9.7 (revised) -- gate (j) OLLA over_report failure envelope
# ---------------------------------------------------------------------------


def _write_synth_bler_mcs_shard(
    path: Path,
    *,
    n_slots: int = 50,
    decoded_fraction: float = 1.0,
    mcs_value: float = 12.0,
) -> None:
    """Minimal HDF5 shard carrying the three columns gate (j) reads:
    ``decoded``, ``num_allocated_re``, and ``mcs``.

    ``decoded_fraction`` controls the per-shard empirical BLER:
    ``decoded_fraction=1.0`` -> BLER=0.0; ``0.0`` -> BLER=1.0;
    intermediate values -> intermediate BLER. ``mcs_value`` is
    broadcast across all slots so the diagnostic's per-shard mean
    MCS reduces to the literal value -- the bootstrap then degenerates
    to a point mass and the gate's pass/fail semantics reduce to the
    per-strength scalars alone.
    """
    n_decoded = round(n_slots * decoded_fraction)
    decoded = np.zeros(n_slots, dtype=np.uint8)
    decoded[:n_decoded] = 1
    num_re = np.full(n_slots, 100, dtype=np.int64)  # every slot scheduled
    mcs = np.full(n_slots, mcs_value, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("decoded", data=decoded)
        f.create_dataset("num_allocated_re", data=num_re)
        f.create_dataset("mcs", data=mcs)


def _make_gate_j_manifest(
    tmp_path: Path,
    *,
    per_channel_curves: dict[str, dict[float, list[tuple[int, float, float]]]] | None = None,
    attack: str = "over_report",
    strength_field: str = "strength_db",
) -> Path:
    """Build a synthetic manifest for the Sprint 9.7 gate (j) tests.

    Parameters
    ----------
    per_channel_curves
        Per-channel curve as
        ``{channel: {strength: [(seed, bler, mcs_value), ...]}}``.
        Each tuple produces one OLLA shard on the named channel at
        the named strength with the specified per-seed BLER (via
        ``decoded_fraction``) and MCS value. Tier defaults to ``A``;
        gate (j) does not filter on tier so this is purely cosmetic.
    """
    scenarios: list[dict[str, Any]] = []
    shard_idx = 0
    if per_channel_curves is None:
        per_channel_curves = {}
    for channel, curve in per_channel_curves.items():
        for strength_value, triples in curve.items():
            for seed, bler, mcs_value in triples:
                shard_idx += 1
                shard = tmp_path / f"j_olla_{shard_idx}.h5"
                _write_synth_bler_mcs_shard(
                    shard,
                    decoded_fraction=1.0 - bler,
                    mcs_value=mcs_value,
                )
                sid_strength = f"{float(strength_value):.1f}".replace(".", "_")
                scenarios.append(
                    _manifest_entry(
                        scenario_id=(
                            f"tierA__ch_{channel}__atk_{attack}__"
                            f"{strength_field}_{sid_strength}__"
                            f"bl_olla__tr_urllc_low_rate_udp__"
                            f"mob_stationary__seed_{seed}"
                        ),
                        shard_path=shard,
                        tier="A",
                        channel=channel,
                        attack=attack,
                        baseline="olla",
                        seed=seed,
                        strength_value=float(strength_value),
                        strength_field=strength_field,
                    )
                )
    return _write_manifest(tmp_path, sweep_name="synth", scenarios=scenarios)


def _canonical_v12_failure_envelope_curve() -> (
    dict[str, dict[float, list[tuple[int, float, float]]]]
):
    """Sprint 9.7 canonical curve -- post-Bug-2-fix BLER+MCS shape
    indexed by ``channel`` then ``strength`` then ``(seed, bler, mcs)``
    triples.

    Reproduces the structural shape surfaced by
    ``scripts/infra/diagnose_gate_j_cliff_shape.py`` on the v1.2 dataset:

    * AWGN, TDL-C, TDL-D reach the catastrophic floor at strength=24 dB.
    * CDL-A reaches it earlier (strength=18 dB) because the 2x4
      multi-rank geometry gives the attacker more MCS-ramp headroom.
    * Honest MCS at strength=0 matches the per-channel operating point
      (AWGN 19.5, TDL-C 14.0, TDL-D 15.0, CDL-A 9.4).
    * MCS at the cliff strength has ramped by 4-5 dB-equivalent on
      every channel, confirming the controller is being fooled.

    Per-seed variance is zero (point-mass bootstrap) so the gate's
    pass/fail decisions reduce to the means alone.
    """
    seeds = range(5)
    return {
        "awgn": {
            0.0: [(s, 0.093, 19.46) for s in seeds],
            12.0: [(s, 0.169, 19.94) for s in seeds],
            21.0: [(s, 0.306, 20.68) for s in seeds],
            24.0: [(s, 1.000, 23.51) for s in seeds],
            30.0: [(s, 1.000, 27.00) for s in seeds],
        },
        "tdl_c": {
            0.0: [(s, 0.101, 14.02) for s in seeds],
            12.0: [(s, 0.179, 14.69) for s in seeds],
            21.0: [(s, 0.442, 16.48) for s in seeds],
            24.0: [(s, 1.000, 19.40) for s in seeds],
            30.0: [(s, 1.000, 24.34) for s in seeds],
        },
        "tdl_d": {
            0.0: [(s, 0.099, 14.98) for s in seeds],
            12.0: [(s, 0.177, 15.61) for s in seeds],
            21.0: [(s, 0.385, 17.04) for s in seeds],
            24.0: [(s, 1.000, 19.72) for s in seeds],
            30.0: [(s, 1.000, 24.80) for s in seeds],
        },
        "cdl_a": {
            0.0: [(s, 0.129, 9.41) for s in seeds],
            12.0: [(s, 0.206, 10.42) for s in seeds],
            18.0: [(s, 0.934, 13.94) for s in seeds],
            21.0: [(s, 1.000, 16.27) for s in seeds],
            30.0: [(s, 1.000, 24.32) for s in seeds],
        },
    }


def _baseline_off_target_curve() -> dict[str, dict[float, list[tuple[int, float, float]]]]:
    """Sub-gate (j.1) failure: TDL-C strength=0 BLER is BELOW the
    OLLA target band (set to 0.03, which lies below the [0.05, 0.20]
    band). The rest of the curve stays healthy so only (j.1) fires.

    Set strictly below rather than above to keep the modified curve
    monotonically non-decreasing -- the alternative (above-band)
    would also trip (j.2) and double-count the failure.
    """
    curves = _canonical_v12_failure_envelope_curve()
    curves["tdl_c"][0.0] = [(s, 0.03, 14.02) for s in range(5)]
    return curves


def _non_monotonic_curve() -> dict[str, dict[float, list[tuple[int, float, float]]]]:
    """Sub-gate (j.2) failure: TDL-D BLER drops sharply between
    strength=21 dB (0.385) and strength=24 dB (artificially set to
    0.180), a drop of 0.205 that vastly exceeds the 0.02 tolerance.
    Curve recovers to BLER=1.000 at strength=30 dB so (j.3) and
    (j.4) still pass (cliff strength becomes 30.0 instead of 24.0).
    """
    curves = _canonical_v12_failure_envelope_curve()
    curves["tdl_d"][24.0] = [(s, 0.180, 19.72) for s in range(5)]
    return curves


def _no_catastrophic_failure_curve() -> dict[str, dict[float, list[tuple[int, float, float]]]]:
    """Sub-gate (j.3) failure: AWGN max BLER capped at 0.60, below
    the 0.90 catastrophic floor. The attack does not drive AWGN OLLA
    to total decoding failure (a hypothetical regression where some
    rate-clipping mechanism prevents the cliff from materializing).

    Sub-gate (j.4) on AWGN is INDETERMINATE in this scenario (no
    cliff strength exists), and the per-channel evaluator returns a
    vacuous-True mcs_ramp to avoid double-counting the failure.
    """
    curves = _canonical_v12_failure_envelope_curve()
    curves["awgn"][24.0] = [(s, 0.55, 23.51) for s in range(5)]
    curves["awgn"][30.0] = [(s, 0.60, 27.00) for s in range(5)]
    return curves


def _no_mcs_ramp_curve() -> dict[str, dict[float, list[tuple[int, float, float]]]]:
    """Sub-gate (j.4) failure: TDL-C MCS pinned to 14.02 (the
    strength=0 value) at every strength. BLER still ramps to 1.0
    as in the canonical fixture so (j.1)/(j.2)/(j.3) all still pass,
    but (j.4) fires because the cliff strength MCS - baseline MCS
    delta is exactly 0 < 1.0.

    Models a hypothetical regression where the link adaptation
    controller is being driven into failure by something OTHER than
    consumption of the attacked SINR report -- e.g. a regression to
    pre-Bug-2 behavior where Stage 4d does not actually route the
    attacker's reconstructed SINR to the controller.
    """
    curves = _canonical_v12_failure_envelope_curve()
    curves["tdl_c"] = {
        s: [(seed, b, 14.02) for seed, b, _ in v] for s, v in curves["tdl_c"].items()
    }
    return curves


class TestGateJOLLAFailureEnvelope:
    """Sprint 9.7 -- OLLA over_report failure-envelope gate.

    Four sub-gates probed independently per channel:
        (j.1) Baseline-at-target -- strength=0 BLER in [0.05, 0.20]
        (j.2) Attack-monotonic   -- BLER non-decreasing within tol=0.02
        (j.3) Catastrophic-fail  -- max BLER >= 0.90 on every channel
        (j.4) Controller-fooled  -- MCS(cliff) - MCS(0) >= 1.0

    Each test isolates a single sub-gate failure mode by holding the
    canonical fixture fixed and perturbing one cell -- so a failure
    in a single sub-gate is attributable to a single root cause
    rather than a fixture-wide hazard.
    """

    def test_skips_when_no_over_report_shards(self, tmp_path: Path) -> None:
        """Empty manifest -- no over_report+olla shards on any probed
        channel. The gate must self-skip cleanly (the pre-9.7
        manifest state)."""
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_j_olla_over_report_failure_envelope(
            manifest, manifest_dir=path.parent
        )
        assert result.skipped
        assert result.passed  # skipped gates report passed=True
        assert "vacuous" in result.message

    def test_passes_at_canonical_v12_curve(self, tmp_path: Path) -> None:
        """Best-case synthetic data: every channel passes every
        sub-gate. The gate's overall verdict must be passed and all
        four sub-gate flags True."""
        path = _make_gate_j_manifest(
            tmp_path,
            per_channel_curves=_canonical_v12_failure_envelope_curve(),
        )
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_j_olla_over_report_failure_envelope(
            manifest, manifest_dir=path.parent
        )
        assert result.passed, result.message
        assert not result.skipped
        sub_gates = result.details["sub_gate_results"]
        assert sub_gates["j1_baseline_at_target"]
        assert sub_gates["j2_attack_monotonic"]
        assert sub_gates["j3_catastrophic_failure"]
        assert sub_gates["j4_controller_input_fooled"]
        # Every channel available
        assert sorted(result.details["available_channels"]) == [
            "awgn",
            "cdl_a",
            "tdl_c",
            "tdl_d",
        ]
        assert result.details["unavailable_channels"] == []
        # Per-channel cliff strengths match the canonical fixture.
        per_chan = result.details["per_channel"]
        assert per_chan["awgn"]["cliff_strength_db"] == 24.0
        assert per_chan["tdl_c"]["cliff_strength_db"] == 24.0
        assert per_chan["tdl_d"]["cliff_strength_db"] == 24.0
        assert per_chan["cdl_a"]["cliff_strength_db"] == 18.0

    def test_fails_when_baseline_off_target(self, tmp_path: Path) -> None:
        """(j.1) failure: TDL-C strength=0 BLER pushed to 0.03, below
        the [0.05, 0.20] band. The other sub-gates must still pass
        on every channel so the failure is uniquely attributable to
        (j.1)."""
        path = _make_gate_j_manifest(
            tmp_path,
            per_channel_curves=_baseline_off_target_curve(),
        )
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_j_olla_over_report_failure_envelope(
            manifest, manifest_dir=path.parent
        )
        assert not result.passed, result.message
        sub_gates = result.details["sub_gate_results"]
        assert not sub_gates["j1_baseline_at_target"]
        assert sub_gates["j2_attack_monotonic"]
        assert sub_gates["j3_catastrophic_failure"]
        assert sub_gates["j4_controller_input_fooled"]
        # TDL-C is the failing channel; AWGN remains healthy.
        assert not result.details["per_channel"]["tdl_c"]["baseline_at_target"]
        assert result.details["per_channel"]["awgn"]["baseline_at_target"]

    def test_fails_when_non_monotonic(self, tmp_path: Path) -> None:
        """(j.2) failure: TDL-D BLER drops 0.385 -> 0.180 between
        21 and 24 dB, a 0.205 drop that vastly exceeds the 0.02
        tolerance. The violation must be recorded and the failing
        channel uniquely TDL-D."""
        path = _make_gate_j_manifest(
            tmp_path,
            per_channel_curves=_non_monotonic_curve(),
        )
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_j_olla_over_report_failure_envelope(
            manifest, manifest_dir=path.parent
        )
        assert not result.passed, result.message
        sub_gates = result.details["sub_gate_results"]
        assert not sub_gates["j2_attack_monotonic"]
        # Other sub-gates remain green.
        assert sub_gates["j1_baseline_at_target"]
        assert sub_gates["j3_catastrophic_failure"]
        # TDL-D is the failing channel; the violation is recorded.
        tdl_d = result.details["per_channel"]["tdl_d"]
        assert not tdl_d["monotonic"]
        violations = tdl_d["monotonic_violations"]
        assert len(violations) >= 1
        v = violations[0]
        assert v["strength_prev"] == 21.0
        assert v["strength_next"] == 24.0
        assert v["drop"] > check_dataset._GATE_J_MONOTONIC_TOLERANCE

    def test_fails_when_no_catastrophic_failure(self, tmp_path: Path) -> None:
        """(j.3) failure: AWGN max BLER capped at 0.60, below the
        0.90 catastrophic floor. The cliff strength on AWGN does
        not exist, so (j.4) on AWGN is INDETERMINATE -- the
        per-channel evaluator returns a vacuous-True mcs_ramp to
        avoid double-counting the same root cause."""
        path = _make_gate_j_manifest(
            tmp_path,
            per_channel_curves=_no_catastrophic_failure_curve(),
        )
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_j_olla_over_report_failure_envelope(
            manifest, manifest_dir=path.parent
        )
        assert not result.passed, result.message
        sub_gates = result.details["sub_gate_results"]
        assert not sub_gates["j3_catastrophic_failure"]
        # j.4 should be vacuously True (no cliff on AWGN).
        assert sub_gates["j4_controller_input_fooled"]
        # AWGN is the failing channel; max_bler is the capped 0.60.
        awgn = result.details["per_channel"]["awgn"]
        assert not awgn["catastrophic_failure"]
        assert awgn["max_bler"] == pytest.approx(0.60)
        assert awgn["cliff_strength_db"] is None
        assert awgn["mcs_ramp"]  # vacuous True

    def test_fails_when_no_mcs_ramp(self, tmp_path: Path) -> None:
        """(j.4) failure: TDL-C MCS pinned to 14.02 at every strength.
        BLER still ramps to catastrophic so (j.1)-(j.3) pass; only
        (j.4) fires because MCS at cliff - MCS at zero = 0 < 1.0.

        Models a hypothetical regression where the controller fails
        for some reason OTHER than consuming the attacked report --
        e.g. a regression to pre-Bug-2 Stage-4d bypass behavior."""
        path = _make_gate_j_manifest(
            tmp_path,
            per_channel_curves=_no_mcs_ramp_curve(),
        )
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_j_olla_over_report_failure_envelope(
            manifest, manifest_dir=path.parent
        )
        assert not result.passed, result.message
        sub_gates = result.details["sub_gate_results"]
        # Other sub-gates still pass.
        assert sub_gates["j1_baseline_at_target"]
        assert sub_gates["j2_attack_monotonic"]
        assert sub_gates["j3_catastrophic_failure"]
        # Only j.4 fails.
        assert not sub_gates["j4_controller_input_fooled"]
        tdl_c = result.details["per_channel"]["tdl_c"]
        assert not tdl_c["mcs_ramp"]
        assert tdl_c["mcs_ramp_delta"] == pytest.approx(0.0)
        # Other channels still ramp normally.
        assert result.details["per_channel"]["awgn"]["mcs_ramp"]

    def test_fails_when_channel_missing(self, tmp_path: Path) -> None:
        """A channel in :data:`_GATE_J_CHANNELS` is completely missing
        from the manifest. The gate must fail with ``cdl_a`` listed
        in ``unavailable_channels`` and the other three channels
        still evaluated normally."""
        curves = _canonical_v12_failure_envelope_curve()
        del curves["cdl_a"]
        path = _make_gate_j_manifest(tmp_path, per_channel_curves=curves)
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_j_olla_over_report_failure_envelope(
            manifest, manifest_dir=path.parent
        )
        assert not result.passed, result.message
        assert result.details["unavailable_channels"] == ["cdl_a"]
        assert sorted(result.details["available_channels"]) == [
            "awgn",
            "tdl_c",
            "tdl_d",
        ]
        # The sub-gate verdicts on the three available channels are
        # all True (the canonical curve passes them); the gate fails
        # purely on channel availability.
        sub_gates = result.details["sub_gate_results"]
        assert sub_gates["j1_baseline_at_target"]
        assert sub_gates["j2_attack_monotonic"]
        assert sub_gates["j3_catastrophic_failure"]
        assert sub_gates["j4_controller_input_fooled"]

    def test_diagnostics_report_cliff_strength_per_channel(self, tmp_path: Path) -> None:
        """The gate's details must report per-channel cliff strength,
        MCS-ramp delta, and the full BLER+MCS curve so the operator
        can inspect channel-structure-specific cliff behavior. In
        particular, CDL-A must cliff strictly earlier than the SISO
        channels -- this is the empirical substrate for the paper
        Sec. VII channel-structure-modulates-onset finding."""
        path = _make_gate_j_manifest(
            tmp_path,
            per_channel_curves=_canonical_v12_failure_envelope_curve(),
        )
        manifest = check_dataset.load_manifest(path)
        result = check_dataset.gate_j_olla_over_report_failure_envelope(
            manifest, manifest_dir=path.parent
        )
        for channel in ("awgn", "tdl_c", "tdl_d", "cdl_a"):
            d = result.details["per_channel"][channel]
            assert "cliff_strength_db" in d
            assert "mcs_at_zero" in d
            assert "mcs_at_cliff" in d
            assert "mcs_ramp_delta" in d
            assert d["mcs_ramp_delta"] > 0
            curve = d["curve"]
            assert len(curve) == 5
            # Each curve entry carries both bler and mean_mcs CIs.
            first = next(iter(curve.values()))
            assert "bler" in first
            assert "mean_mcs" in first
            assert "mean" in first["bler"]
            assert "ci" in first["bler"]
        # CDL-A's cliff arrives strictly before the SISO channels --
        # the channel-structure-modulates-onset invariant.
        per_chan = result.details["per_channel"]
        cdl_a_cliff = per_chan["cdl_a"]["cliff_strength_db"]
        for siso in ("awgn", "tdl_c", "tdl_d"):
            assert cdl_a_cliff < per_chan[siso]["cliff_strength_db"], (
                f"CDL-A cliff (at {cdl_a_cliff} dB) must precede "
                f"{siso} cliff (at {per_chan[siso]['cliff_strength_db']} dB)"
            )


# ---------------------------------------------------------------------------
# CLI / runner
# ---------------------------------------------------------------------------


class TestRunAllGates:
    def test_run_all_returns_thirteen_results(self, tmp_path: Path) -> None:
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        results, manifest = check_dataset.run_all_gates(path)
        # 13 gates total: Phase-3 gates (a)-(g), Sprint 7-RCA-B2
        # gate (h) scenario_id_uniqueness, Sprint 9.3 Phase A gate
        # (i) mimo_rank_coverage, Sprint 9.3 Phase B gate (m)
        # three_way_separation_on_multirank_channels, Sprint
        # 9.4 gate (j) olla_nack_transition, and Sprint 9.5 gates
        # (k) urban_canyon_multiue_null_threshold + (l)
        # per_ue_differentiated_separation.
        assert len(results) == 13
        assert manifest["sweep_name"] == "synth"

    def test_writes_report_with_summary(self, tmp_path: Path) -> None:
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        results, manifest = check_dataset.run_all_gates(path)
        report_path = tmp_path / "report.json"
        check_dataset.write_report(results, manifest, report_path=report_path)
        assert report_path.is_file()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        # Sprint 8.3: gates (c), (d), (g) FAIL (rather than SKIP) on
        # missing-data conditions. Sprint 7-RCA-B2: gate (h) added.
        # Sprint 9.3 Phase A: gate (i) added. Sprint 9.3 Phase B:
        # gate (m) added. Sprint 9.4: gate (j) added. Sprint 9.5
        # gates (k) and (l) added; total is now 13. The
        # pass+skip+fail sum is the right invariant -- every gate
        # emits exactly one result.
        total = (
            report["summary"]["passed"] + report["summary"]["skipped"] + report["summary"]["failed"]
        )
        assert total == 13
        assert "gates" in report

    def test_main_returns_one_when_required_data_missing(self, tmp_path: Path) -> None:
        """Sprint 8.3: gates (c), (d), (g) FAIL on empty manifest.
        The CLI propagates a non-zero exit so a Phase 3
        validate_v1.sh halts (set -e) at the gate step rather than
        silently advancing to the freeze step. This replaces the
        pre-Sprint-8.3 ``test_main_returns_zero_when_all_pass_or_skip``
        which is no longer a valid premise."""
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        rc = check_dataset.main([str(path)])
        assert rc == 1

    def test_main_returns_two_for_missing_manifest(self, tmp_path: Path) -> None:
        rc = check_dataset.main([str(tmp_path / "nope.json")])
        assert rc == 2

    def test_main_supports_gate_subset(self, tmp_path: Path) -> None:
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        rc = check_dataset.main([str(path), "--gates", "f"])
        assert rc == 0
