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

    def test_fails_when_cross_sweep_anchor_diverges_beyond_normalization(
        self, tmp_path: Path
    ) -> None:
        """Normalization must NOT mask real reproducibility defects.

        Same scenario id, different sweep_name (legitimately different)
        AND different git_commit (illegitimately different). The
        gate must still FAIL because a different commit means the
        two provenance JSONs were generated from different code,
        which is a real defect under the v1 contract.
        """
        shard = tmp_path / "shard.h5"
        _write_synth_shard(shard)
        live_obj = {
            "scenario_id": "tierB__ch_awgn__atk_null__bl_olla__seed_0",
            "sweep_name": "v1",
            "wall_clock_seconds": 0.0,
            "git_commit": "abc123",
        }
        anchor_obj = {**live_obj, "sweep_name": "smoke", "git_commit": "DIFFERENT"}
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
# CLI / runner
# ---------------------------------------------------------------------------


class TestRunAllGates:
    def test_run_all_returns_eight_results(self, tmp_path: Path) -> None:
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        results, manifest = check_dataset.run_all_gates(path)
        # 8 gates total: Phase-3 gates (a)-(g) plus Sprint 7-RCA-B2
        # gate (h) scenario_id_uniqueness.
        assert len(results) == 8
        assert manifest["sweep_name"] == "synth"

    def test_writes_report_with_summary(self, tmp_path: Path) -> None:
        path = _write_manifest(tmp_path, sweep_name="synth", scenarios=[])
        results, manifest = check_dataset.run_all_gates(path)
        report_path = tmp_path / "report.json"
        check_dataset.write_report(results, manifest, report_path=report_path)
        assert report_path.is_file()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        # Sprint 8.3: gates (c), (d), (g) FAIL (rather than SKIP) on
        # missing-data conditions. Sprint 7-RCA-B2: gate (h) is added
        # to bring the total to 8. The pass+skip+fail sum is the
        # right invariant -- every gate emits exactly one result.
        total = (
            report["summary"]["passed"] + report["summary"]["skipped"] + report["summary"]["failed"]
        )
        assert total == 8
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
