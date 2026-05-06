"""Phase 3 Sprint 6 SRK translator tests.

Sprint 6 deliverable acceptance gates (DEVELOPMENT.md Sec. 3.10):

  (a) Pass-through round-trip soundness: a unity-gain single-tap
      Sionna-RT-style export, run through the translator, reproduces
      SRK's pass-through binary byte-for-byte. The pinned 14-byte
      golden in :data:`channel.cir_translator.PASSTHROUGH_BINARY_GOLDEN`
      is the always-on reference; an optional skip-gated comparison
      against ``third_party/sionna-rk/.../pass_through_cir/cirs.bin``
      runs when the submodule is checked out.
  (b) 16-tap TDL-C-shaped CIR translates to a binary that the
      reference Python parser ``read_srk_cir_pack`` accepts.
  (c) ``num_taps = 257`` raises :exc:`CIRTruncationError` (the SRK
      256-sample tap-delay ceiling is hard).
  (d) The SRK-eligible Tier-B subset of a Wheatley-CSI manifest yields
      a non-empty translation output with per-scenario metadata fully
      preserved (one ``scenario_id`` -> one pack-dir entry in
      ``meta.json``).
  (e) Subset + extrapolation projects the full 1305-scenario Tier-B
      parallel pass below 4 minutes on the reference workstation
      (8 cores). Mirrors Sprint 5.5's
      ``extrapolate_tier_a.py`` pattern: measure a small subset's
      wall-clock, scale linearly to full count, divide by core count,
      assert under budget.

In-process loky-amortization contract:

  (f) Multiple scenarios sharing a partition key invoke
      ``_cache_get_or_load``'s loader exactly once; the rest are
      served from the cache. This mirrors
      ``tests/integration/test_rt_shared_cache::test_loky_serial_amortization``
      from Sprint 5, applied here at translation time.

  (g) The ``cir_deserialization_hit_rate`` API returns ``NaN`` when
      both counters are at zero, ``0.0`` after only misses, and
      ``hits / total`` after a mix.

The translator is numpy-pure (Sprint 6 design decision: ``(a, tau)``
input + thin Sionna-RT shim), so all tests run without
torch / sionna / SALAD installed. The optional real-file pass-through
comparison is the only test that touches an external SRK reference,
and it is skip-gated.
"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from channel.cir_translator import (  # noqa: E402  -- after sys.path bump
    PASSTHROUGH_BINARY_GOLDEN,
    PASSTHROUGH_CONFIG_GOLDEN,
    SRK_PASSTHROUGH_NUM_CIRS,
    SRK_TAP_CEILING,
    CIRTruncationError,
    SRKCIRPack,
    _cache_get_or_load,
    batch_translate_manifest,
    cir_deserialization_call_count,
    cir_deserialization_hit_count,
    cir_deserialization_hit_rate,
    cir_translator_clear_cache,
    partition_key_for_scenario,
    passthrough_cir_pack,
    read_srk_cir_pack,
    synthetic_tdl_cir,
    translate_cir_to_srk,
    write_srk_cir_pack,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_translator_cache() -> None:
    """Reset the process-local CIR cache before every test so the
    hit/miss counters start at zero. Mirrors the Sprint 5 fixture
    pattern from ``test_rt_shared_cache.py``.
    """
    cir_translator_clear_cache()


@pytest.fixture
def tier_b_manifest_subset(tmp_path: Path) -> Path:
    """A small synthetic Tier-B manifest (40 scenarios across 6
    partitions) for end-to-end translator tests.

    The shape mirrors what ``scripts/01_generate_wheatley_csi.py``
    writes: a top-level ``manifest.json`` with a ``scenarios`` list
    where each entry carries ``scenario_id`` (canonical format from
    ``harness/sweep.py``), ``tier``, ``online_eligible``, and
    ``n_slots``. The synthetic IDs span 2 channels x 1 mobility x 3
    seeds = 6 partitions, with attack / baseline / strength varying
    inside each partition so the partition dedup story is non-vacuous.
    """
    scenarios = []
    for ch in ("tdl_c", "tdl_d"):
        for seed in (0, 1, 2):
            for atk in ("null", "over_report"):
                for base in ("olla", "salad"):
                    sval = "6_0"
                    scenario_id = (
                        f"tierB__ch_{ch}__atk_{atk}__strength_db_{sval}__"
                        f"bl_{base}__tr_urllc_low_rate_udp__"
                        f"mob_stationary__seed_{seed}"
                    )
                    scenarios.append(
                        {
                            "scenario_id": scenario_id,
                            "tier": "B",
                            "online_eligible": True,
                            "n_slots": 20,
                        }
                    )
    # Sprinkle a Tier-A scenario that should be filtered out.
    scenarios.append(
        {
            "scenario_id": "tierA__ch_awgn__atk_null__strength_db_0_0__"
            "bl_olla__tr_embb__mob_stationary__seed_0",
            "tier": "A",
            "online_eligible": False,
            "n_slots": 20,
        }
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"scenarios": scenarios, "n_scenarios": len(scenarios)}),
        encoding="utf-8",
    )
    return manifest_path


# ---------------------------------------------------------------------------
# (a) Pass-through round-trip soundness
# ---------------------------------------------------------------------------


class TestPassthroughGolden:
    """Round-trip: unity-gain single-tap input -> SRK pass-through binary."""

    def test_passthrough_pack_matches_golden_bytes(self) -> None:
        pack = passthrough_cir_pack()
        assert pack.binary == PASSTHROUGH_BINARY_GOLDEN, (
            "translator pass-through binary diverged from the pinned "
            f"14-byte golden ({len(pack.binary)} vs "
            f"{len(PASSTHROUGH_BINARY_GOLDEN)} bytes); SRK loader will "
            "treat translated CIRs as garbage if this drifts."
        )

    def test_passthrough_pack_config_matches_golden(self) -> None:
        pack = passthrough_cir_pack()
        # ``pack.config`` holds the *inner* dict for ergonomic Python
        # access; ``PASSTHROUGH_CONFIG_GOLDEN`` is the *wrapped* form
        # (with the ``"channel_emulation"`` top-level key) that lands
        # on disk. Compare against the inner dict.
        assert pack.config == PASSTHROUGH_CONFIG_GOLDEN["channel_emulation"], (
            f"config inner-dict diverged from golden inner-dict: "
            f"got {pack.config}, expected "
            f"{PASSTHROUGH_CONFIG_GOLDEN['channel_emulation']}"
        )

    def test_passthrough_config_has_channel_emulation_wrapper(self, tmp_path: Path) -> None:
        """The on-disk config.json must wrap the inner dict under
        the ``"channel_emulation"`` key per the SRK loader convention.
        Lose this wrapper and the SRK loader rejects the pack at load
        time with no useful diagnostic.
        """
        pack = passthrough_cir_pack()
        pack_dir = tmp_path / "pt_wrap"
        write_srk_cir_pack(pack, pack_dir)
        on_disk = json.loads((pack_dir / "config.json").read_text(encoding="utf-8"))
        assert "channel_emulation" in on_disk
        assert on_disk == PASSTHROUGH_CONFIG_GOLDEN

    def test_passthrough_has_fourteen_cirs(self) -> None:
        """The shipped SRK pass-through is a length-14 cycle of
        identical unity-gain CIRs; the loader walks
        ``cirs[t mod num_cirs]`` so any cycle of identity CIRs would
        functionally pass through, but byte equality requires the
        SRK length. We pin 14 explicitly so future refactors don't
        silently break the byte-equality contract.
        """
        pack = passthrough_cir_pack()
        assert pack.config["num_cirs"] == SRK_PASSTHROUGH_NUM_CIRS == 14
        # 14 CIRs * 16 bytes per CIR (4 norm + 8 tap + 4 uint32 idx).
        assert len(pack.binary) == 14 * 16
        # Each 16-byte CIR is identical (unity tap, index 0).
        first_cir = pack.binary[:16]
        for i in range(14):
            assert pack.binary[i * 16 : (i + 1) * 16] == first_cir, (
                f"CIR {i} differs from CIR 0; pass-through must be a "
                "cycle of *identical* unity-gain taps"
            )

    def test_passthrough_binary_decodes_to_unity_tap(self) -> None:
        """Cross-check: independently decode the first 16 bytes (one
        CIR) and confirm the documented field values. Catches struct-
        format drift even if the golden bytes themselves get re-pinned
        by accident. Layout per CIR: float32 norm | float32 real |
        float32 imag | uint32 tap_index = 16 bytes.
        """
        first_cir = PASSTHROUGH_BINARY_GOLDEN[:16]
        norm, real, imag, idx = struct.unpack("<fffI", first_cir)
        assert norm == pytest.approx(1.0)
        assert real == pytest.approx(1.0)
        assert imag == pytest.approx(0.0)
        assert idx == 0

    def test_passthrough_round_trips_through_disk(self, tmp_path: Path) -> None:
        """The pack written to disk must read back equal."""
        pack = passthrough_cir_pack()
        pack_dir = tmp_path / "passthrough"
        write_srk_cir_pack(pack, pack_dir)
        parsed = read_srk_cir_pack(pack_dir)
        assert parsed.binary == pack.binary
        assert parsed.config == pack.config

    @pytest.mark.srk
    def test_passthrough_matches_real_srk_reference_when_present(self) -> None:
        """Optional skip-gated comparison against the live SRK
        submodule reference (``third_party/sionna-rk/.../
        pass_through_cir/cirs.bin``).

        The skip-gate is per the user's design decision (C: golden +
        optional real-file). If the submodule is not initialized,
        this test pytest-skips with a clear message so the local /
        CI loop still passes; on a fully-set-up tree it provides the
        ground-truth byte-equality the spec calls for.
        """
        candidate_paths = [
            _REPO_ROOT
            / "third_party"
            / "sionna-rk"
            / "plugins"
            / "channel_emulation"
            / "data"
            / "pass_through_cir"
            / "cirs.bin",
            _REPO_ROOT / "third_party" / "sionna-rk" / "data" / "pass_through_cir" / "cirs.bin",
        ]
        ref_path: Path | None = None
        for p in candidate_paths:
            if p.is_file():
                ref_path = p
                break
        if ref_path is None:
            pytest.skip(
                "third_party/sionna-rk pass_through_cir/cirs.bin not "
                "present; the pinned golden bytes assertion above is "
                "the always-on regression gate."
            )
        ref_bytes = ref_path.read_bytes()
        pack = passthrough_cir_pack()
        assert (
            pack.binary == ref_bytes
        ), f"translator pass-through binary diverged from SRK submodule reference at {ref_path}"


# ---------------------------------------------------------------------------
# (b) 16-tap TDL-C round-trip
# ---------------------------------------------------------------------------


class TestTranslatorBinaryFormat:
    """16-tap TDL-C-shaped CIR -> binary -> read_srk_cir_pack
    accepts."""

    def test_tdl_c_16tap_round_trip(self, tmp_path: Path) -> None:
        """The translator's binary output must round-trip through the
        reference Python parser. This catches the common drift modes:
        wrong endianness, wrong dtype size, wrong layout (interleaved
        vs grouped real/imag), and num_cirs/num_taps mismatch with
        the actual binary length.
        """
        a, tau = synthetic_tdl_cir(channel_name="tdl_c", seed=42, n_slots=8, num_paths=16)
        pack = translate_cir_to_srk(
            a,
            tau,
            sampling_rate=30.72e6,
            num_taps=16,
            metadata={"channel": "tdl_c", "seed": 42},
        )

        assert pack.config["num_cirs"] == 8
        assert pack.config["num_taps"] == 16
        # Per-CIR layout: 4 (norm) + 16*8 (taps interleaved real/imag)
        # + 16*4 (uint32 indices) = 196 bytes. 8 CIRs -> 1568 bytes.
        expected_bytes_per_cir = 4 + 16 * 8 + 16 * 4
        assert len(pack.binary) == 8 * expected_bytes_per_cir

        pack_dir = tmp_path / "tdl_c_16"
        write_srk_cir_pack(pack, pack_dir)
        assert (pack_dir / "config.json").is_file()
        assert (pack_dir / "cirs.bin").is_file()
        assert (pack_dir / "meta.json").is_file()

        parsed = read_srk_cir_pack(pack_dir)
        assert parsed.binary == pack.binary
        assert parsed.config == pack.config
        # User-supplied metadata round-trips through meta.json:
        assert parsed.meta["channel"] == "tdl_c"
        assert parsed.meta["seed"] == 42

    def test_normalized_taps_unit_energy(self) -> None:
        """The translator splits each CIR into a unit-energy filter
        plus a scalar norm; the unit-energy invariant is the contract
        SRK's RFSim-safe scaling depends on. Decode and verify.
        """
        a, tau = synthetic_tdl_cir(channel_name="tdl_c", seed=7, n_slots=4, num_paths=12)
        pack = translate_cir_to_srk(a, tau, sampling_rate=30.72e6, num_taps=24)
        # Per-CIR: 4 (norm) + 24*8 (taps) + 24*4 (uint32 idx) = 292 bytes.
        per_cir_bytes = 4 + 24 * 8 + 24 * 4
        cir0 = pack.binary[:per_cir_bytes]
        norm = struct.unpack("<f", cir0[:4])[0]
        floats = np.frombuffer(cir0[4 : 4 + 24 * 8], dtype="<f4")
        real = floats[0::2]
        imag = floats[1::2]
        energy = float(np.sum(real**2 + imag**2))
        # If norm == 0 the channel was silent; otherwise unit energy.
        if norm > 0:
            assert energy == pytest.approx(1.0, abs=1e-5)

    def test_tdl_c_num_paths_beyond_num_taps_records_truncation(self) -> None:
        """When paths fall beyond the requested ``num_taps`` ceiling
        (but still within the 256-sample SRK limit), the translator
        should silently clip and surface ``truncated_paths`` in the
        metadata. This is the documented delay-spread behavior, NOT
        a CIRTruncationError.
        """
        # Force most paths beyond a tiny num_taps=2 ceiling by
        # using a long delay spread relative to sampling rate.
        a, tau = synthetic_tdl_cir(
            channel_name="tdl_c",
            seed=0,
            n_slots=2,
            num_paths=8,
            delay_spread_seconds=10e-6,  # 10 us -> ~300 samples at 30.72 MHz
        )
        pack = translate_cir_to_srk(a, tau, sampling_rate=30.72e6, num_taps=4)
        assert pack.meta["truncated_paths"] > 0
        assert pack.meta["max_observed_tap_index"] >= 4


# ---------------------------------------------------------------------------
# (c) Truncation gate
# ---------------------------------------------------------------------------


class TestTruncationGate:
    """``num_taps > SRK_TAP_CEILING`` raises a clear error rather
    than silently corrupting the CIR."""

    def test_257_taps_raises_truncation_error(self) -> None:
        a = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        tau = np.array([[0.0]], dtype=np.float64)
        with pytest.raises(CIRTruncationError, match=r"num_taps=257"):
            translate_cir_to_srk(a, tau, sampling_rate=1.0, num_taps=257)

    def test_exactly_ceiling_does_not_raise(self) -> None:
        """The ceiling itself is acceptable; only above-ceiling raises."""
        a = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        tau = np.array([[0.0]], dtype=np.float64)
        pack = translate_cir_to_srk(a, tau, sampling_rate=1.0, num_taps=SRK_TAP_CEILING)
        assert pack.config["num_taps"] == SRK_TAP_CEILING

    def test_zero_or_negative_num_taps_raises_value_error(self) -> None:
        a = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        tau = np.array([[0.0]], dtype=np.float64)
        for bad in (0, -1, -SRK_TAP_CEILING):
            with pytest.raises(ValueError, match=r"num_taps must be >= 1"):
                translate_cir_to_srk(a, tau, sampling_rate=1.0, num_taps=bad)

    def test_non_positive_sampling_rate_raises(self) -> None:
        a = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        tau = np.array([[0.0]], dtype=np.float64)
        for bad in (0.0, -1.0):
            with pytest.raises(ValueError, match=r"sampling_rate must be > 0"):
                translate_cir_to_srk(a, tau, sampling_rate=bad, num_taps=4)

    def test_truncation_error_is_a_value_error(self) -> None:
        """``CIRTruncationError`` inherits from ``ValueError`` so
        callers that catch the broader class still pick it up. The
        distinct class is for the batch driver's error-counting.
        """
        assert issubclass(CIRTruncationError, ValueError)


# ---------------------------------------------------------------------------
# Partition key parser
# ---------------------------------------------------------------------------


class TestPartitionKey:
    """Unit tests for ``partition_key_for_scenario``. The Sprint 6
    batch driver depends on this function returning the same key
    for all scenarios that share a CIR -- a parser bug here breaks
    the loky-amortization story silently.
    """

    def test_parses_canonical_scenario_id(self) -> None:
        sc = {
            "scenario_id": (
                "tierB__ch_tdl_c__atk_over_report__strength_db_6_0__"
                "bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_2"
            ),
            "n_slots": 50,
        }
        assert partition_key_for_scenario(sc) == ("tdl_c", 2, "stationary", 50)

    def test_attack_baseline_strength_do_not_enter_partition(self) -> None:
        """Two scenarios differing only in attack / baseline / strength
        must yield identical partition keys."""
        sc1 = {
            "scenario_id": (
                "tierB__ch_tdl_c__atk_null__strength_db_0_0__"
                "bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0"
            ),
            "n_slots": 50,
        }
        sc2 = {
            "scenario_id": (
                "tierB__ch_tdl_c__atk_over_report__strength_db_9_0__"
                "bl_salad__tr_urllc_low_rate_udp__mob_stationary__seed_0"
            ),
            "n_slots": 50,
        }
        assert partition_key_for_scenario(sc1) == partition_key_for_scenario(sc2)

    def test_seed_change_changes_partition(self) -> None:
        sc1 = {
            "scenario_id": (
                "tierB__ch_tdl_c__atk_null__strength_db_0_0__"
                "bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0"
            ),
            "n_slots": 50,
        }
        sc2 = {
            **sc1,
            "scenario_id": sc1["scenario_id"].replace("seed_0", "seed_5"),
        }
        assert partition_key_for_scenario(sc1) != partition_key_for_scenario(sc2)

    def test_malformed_scenario_id_yields_blank_partition_axes(self) -> None:
        """A garbage scenario_id should yield empty-string axes so the
        batch driver groups all garbage into a single partition rather
        than crashing. This is defensive for malformed manifests
        (which a future spec change might introduce)."""
        sc = {"scenario_id": "garbage", "n_slots": 0}
        key = partition_key_for_scenario(sc)
        assert key == ("", 0, "", 0)


# ---------------------------------------------------------------------------
# (d) Tier-B manifest end-to-end
# ---------------------------------------------------------------------------


class TestBatchTranslator:
    """Manifest-driven batch translator: filters, partitions, and
    writes per-partition SRK CIR packs with metadata preserved.
    """

    def test_tier_b_subset_yields_non_empty_packs_with_metadata(
        self,
        tier_b_manifest_subset: Path,
        tmp_path: Path,
    ) -> None:
        output_root = tmp_path / "srk_packs"
        # n_jobs=1 to keep the test deterministic; the real CI run
        # would parallelize across cores but we are testing format
        # correctness, not throughput.
        summary = batch_translate_manifest(
            tier_b_manifest_subset,
            output_root=output_root,
            sampling_rate=30.72e6,
            num_taps=32,
            n_jobs=1,
        )

        # 2 channels x 3 seeds x 1 mobility = 6 partitions, 24 Tier-B
        # scenarios survive the online_eligible filter (one Tier-A
        # scenario was sprinkled in and should be dropped).
        assert summary["n_partitions"] == 6
        assert summary["n_scenarios"] == 24

        # Every partition wrote its three files.
        for partition_summary in summary["partitions"]:
            pack_dir = Path(partition_summary["pack_dir"])
            assert pack_dir.is_dir()
            assert (pack_dir / "config.json").is_file()
            assert (pack_dir / "cirs.bin").is_file()
            assert (pack_dir / "meta.json").is_file()
            # 4 scenarios per partition (2 atk x 2 baseline).
            assert partition_summary["scenario_count"] == 4

    def test_per_scenario_metadata_preserved_in_meta_json(
        self,
        tier_b_manifest_subset: Path,
        tmp_path: Path,
    ) -> None:
        """The full scenario_id list must round-trip through
        ``meta.json`` so Sprint 9's online runner can pair an SRK run
        with its offline counterpart by manifest lookup. Lose a single
        ID and the pairing breaks silently."""
        output_root = tmp_path / "srk_packs"
        summary = batch_translate_manifest(
            tier_b_manifest_subset,
            output_root=output_root,
            sampling_rate=30.72e6,
            num_taps=32,
            n_jobs=1,
        )
        manifest = json.loads(tier_b_manifest_subset.read_text(encoding="utf-8"))
        all_tier_b_ids = {
            sc["scenario_id"]
            for sc in manifest["scenarios"]
            if sc.get("online_eligible") and sc["scenario_id"].startswith("tierB")
        }
        # Collect every scenario_id mentioned in the per-partition
        # meta.json files. The union must equal the manifest's Tier-B
        # online-eligible set.
        collected: set[str] = set()
        for partition_summary in summary["partitions"]:
            pack_dir = Path(partition_summary["pack_dir"])
            meta = json.loads((pack_dir / "meta.json").read_text(encoding="utf-8"))
            for sid in meta["scenario_ids"]:
                collected.add(sid)
            # Each partition's meta also stamps the partition axes.
            assert "channel_name" in meta
            assert "seed" in meta
            assert "mobility_name" in meta
        assert collected == all_tier_b_ids, (
            "scenario_id round-trip lost or aliased entries: "
            f"manifest has {len(all_tier_b_ids)}, meta.json union has "
            f"{len(collected)}"
        )

    def test_pass_dirs_are_byte_stable_across_runs(
        self,
        tier_b_manifest_subset: Path,
        tmp_path: Path,
    ) -> None:
        """Two batch runs against the same manifest must produce
        byte-equal config.json and cirs.bin pairs (same partition keys,
        same synthetic CIR provider, same numpy ops). The byte-equality
        guarantee is what Sprint 7's manifest acceptance gates will
        depend on later.
        """
        out_a = tmp_path / "run_a"
        out_b = tmp_path / "run_b"
        for out in (out_a, out_b):
            cir_translator_clear_cache()
            batch_translate_manifest(
                tier_b_manifest_subset,
                output_root=out,
                sampling_rate=30.72e6,
                num_taps=16,
                n_jobs=1,
            )
        # Compare every pair of files.
        a_dirs = sorted(p.name for p in out_a.iterdir())
        b_dirs = sorted(p.name for p in out_b.iterdir())
        assert a_dirs == b_dirs
        for d in a_dirs:
            for fname in ("config.json", "cirs.bin"):
                bytes_a = (out_a / d / fname).read_bytes()
                bytes_b = (out_b / d / fname).read_bytes()
                assert bytes_a == bytes_b, (
                    f"byte-stability violation in {d}/{fname}: "
                    f"{len(bytes_a)} vs {len(bytes_b)} bytes differ"
                )


# ---------------------------------------------------------------------------
# (f) Cache amortization contract
# ---------------------------------------------------------------------------


class TestCacheAmortization:
    """Contract: scenarios sharing a partition key invoke the
    deserialization loader exactly once between them. Mirrors
    ``tests/integration/test_rt_shared_cache::
    test_loky_serial_amortization``.

    We exercise ``_cache_get_or_load`` directly with a Mock
    side-effect counting calls. This isolates the cache contract
    from joblib's scheduling -- the cache is the contract; joblib
    is the scheduler.
    """

    def test_repeated_lookups_call_loader_once(self) -> None:
        loader = Mock(
            return_value=(
                np.zeros((1, 4), dtype=np.complex128),
                np.zeros((1, 4), dtype=np.float64),
            )
        )
        key: tuple[Any, ...] = ("tdl_c", 0, "stationary", 50)
        for _ in range(5):
            _cache_get_or_load(key, loader)
        assert loader.call_count == 1
        assert cir_deserialization_call_count() == 1
        assert cir_deserialization_hit_count() == 4

    def test_different_keys_each_invoke_loader(self) -> None:
        loader = Mock(
            return_value=(
                np.zeros((1, 4), dtype=np.complex128),
                np.zeros((1, 4), dtype=np.float64),
            )
        )
        keys = [
            ("tdl_c", 0, "stationary", 50),
            ("tdl_c", 1, "stationary", 50),
            ("tdl_d", 0, "stationary", 50),
        ]
        for k in keys:
            _cache_get_or_load(k, loader)
        assert loader.call_count == 3
        assert cir_deserialization_call_count() == 3
        assert cir_deserialization_hit_count() == 0

    def test_loky_serial_amortization_pattern(self) -> None:
        """Sprint 5 mirror: simulate the runner invoking 5 scenarios
        that share a partition. The cache must reduce 5 lookups to
        1 loader invocation; the surplus 4 are hits.

        The test runs in-process with a mock loader rather than
        spinning up a real subprocess, for the same reasons Sprint 5
        documented (the unit test cannot inject mocks into a forked
        worker safely). The contract is "the cache is process-local
        and keyed correctly", which is exactly what this exercises.
        """
        a_arr = np.zeros((1, 4), dtype=np.complex128)
        tau_arr = np.zeros((1, 4), dtype=np.float64)
        loader = Mock(return_value=(a_arr, tau_arr))
        partition_key: tuple[Any, ...] = ("tdl_c", 13, "stationary", 50)
        for _scenario_idx in range(5):
            _cache_get_or_load(partition_key, loader)
        assert loader.call_count == 1
        # The hit rate must be materially above zero -- 4 / 5 == 0.8
        # is the load-bearing inequality; weaker runs (e.g. miss-only)
        # would mean the partition dedup is broken.
        assert cir_deserialization_hit_rate() == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# (g) Hit-rate API
# ---------------------------------------------------------------------------


class TestHitRateAPI:
    """Hit-rate accessors mirror the Sprint 5.5 path-solver API:
    return NaN when the cache has not been touched yet so the runner
    can distinguish 'never invoked' from 'always missed'."""

    def test_hit_rate_nan_when_cache_untouched(self) -> None:
        # autouse fixture cleared the cache.
        rate = cir_deserialization_hit_rate()
        assert np.isnan(rate)
        assert cir_deserialization_call_count() == 0
        assert cir_deserialization_hit_count() == 0

    def test_hit_rate_zero_after_only_misses(self) -> None:
        loader = Mock(
            return_value=(
                np.zeros((1, 4), dtype=np.complex128),
                np.zeros((1, 4), dtype=np.float64),
            )
        )
        for i in range(3):
            _cache_get_or_load(("ch", i, "mob", 0), loader)
        # 3 misses, 0 hits.
        assert cir_deserialization_hit_rate() == pytest.approx(0.0)

    def test_hit_rate_after_mix(self) -> None:
        loader = Mock(
            return_value=(
                np.zeros((1, 4), dtype=np.complex128),
                np.zeros((1, 4), dtype=np.float64),
            )
        )
        # 1 miss + 4 hits = rate 0.8.
        for _ in range(5):
            _cache_get_or_load(("ch", 0, "mob", 0), loader)
        assert cir_deserialization_hit_rate() == pytest.approx(0.8)

    def test_clear_cache_resets_counters(self) -> None:
        loader = Mock(
            return_value=(
                np.zeros((1, 4), dtype=np.complex128),
                np.zeros((1, 4), dtype=np.float64),
            )
        )
        _cache_get_or_load(("ch", 0, "mob", 0), loader)
        assert cir_deserialization_call_count() == 1
        cir_translator_clear_cache()
        assert cir_deserialization_call_count() == 0
        assert cir_deserialization_hit_count() == 0
        assert np.isnan(cir_deserialization_hit_rate())


# ---------------------------------------------------------------------------
# (e) Wall-clock subset + extrapolation
# ---------------------------------------------------------------------------


# Tier-B production sweep size and reference workstation parallelism
# from DEVELOPMENT.md. The 4-minute budget is the spec gate; we
# project a small in-test subset linearly to that budget.
_TIER_B_FULL_SCENARIO_COUNT = 1305
_REFERENCE_WORKSTATION_CORES = 8
_TIER_B_WALL_CLOCK_BUDGET_SECONDS = 240.0


@pytest.fixture
def tier_b_full_scale_manifest(tmp_path: Path) -> Path:
    """Build a full-scale 1305-scenario synthetic Tier-B manifest.

    We never actually translate all 1305 in the test; the manifest
    exists so the partition-grouping logic sees a realistic shape
    (and so future regressions that O(n^2) the manifest scan would
    show up in the wall-clock projection).
    """
    scenarios = []
    # 3 channels x 5 seeds x 87 (atk x baseline x strength) variants
    # ~= 1305. We pad / truncate to exactly 1305 to match the spec.
    channels = ("awgn", "tdl_c", "tdl_d")
    seeds = (0, 1, 2, 3, 4)
    attacks = ("null", "over_report", "under_report", "oscillatory")
    baselines = ("olla", "salad", "salad_cqi", "hard_guard")
    strengths = ("0_0", "3_0", "6_0", "9_0", "12_0", "15_0")
    target = _TIER_B_FULL_SCENARIO_COUNT
    for ch in channels:
        for seed in seeds:
            for atk in attacks:
                for base in baselines:
                    for sval in strengths:
                        if len(scenarios) >= target:
                            break
                        scenario_id = (
                            f"tierB__ch_{ch}__atk_{atk}__strength_db_{sval}__"
                            f"bl_{base}__tr_urllc_low_rate_udp__"
                            f"mob_stationary__seed_{seed}"
                        )
                        scenarios.append(
                            {
                                "scenario_id": scenario_id,
                                "tier": "B",
                                "online_eligible": True,
                                "n_slots": 20,
                            }
                        )
    # Trim to exactly the spec count.
    scenarios = scenarios[:target]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"scenarios": scenarios, "n_scenarios": len(scenarios)}),
        encoding="utf-8",
    )
    return manifest_path


class TestWallClockExtrapolation:
    """Spec gate (e): full Tier-B (1305 scenarios) translates in
    < 4 min on the reference workstation (8 cores).

    We use Sprint 5.5's pattern: time a small subset, project
    linearly, divide by the reference parallelism, assert under
    budget. The projection is conservative because the synthetic
    CIR provider has near-zero deserialization cost vs. the real
    Sionna-RT-loaded provider; if the format-conversion alone
    leaves room in the budget, the loky-amortization story has
    headroom for the deserialization too.
    """

    def test_tier_b_wallclock_projection_under_budget(
        self,
        tier_b_full_scale_manifest: Path,
        tmp_path: Path,
    ) -> None:
        # Read the full manifest, splice out a subset, write a new
        # manifest, time it. We pick a 24-scenario subset (4
        # partitions x 6 scenarios -- enough to exercise grouping
        # without dominating CI time).
        full_manifest = json.loads(tier_b_full_scale_manifest.read_text(encoding="utf-8"))
        subset_keys: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        target_partitions = 4
        target_per_partition = 6
        for sc in full_manifest["scenarios"]:
            key = partition_key_for_scenario(sc)
            if key not in subset_keys and len(subset_keys) >= target_partitions:
                continue
            bucket = subset_keys.setdefault(key, [])
            if len(bucket) >= target_per_partition:
                continue
            bucket.append(sc)
        subset_scenarios = [sc for bucket in subset_keys.values() for sc in bucket]
        assert len(subset_scenarios) == target_partitions * target_per_partition

        subset_manifest_path = tmp_path / "subset_manifest.json"
        subset_manifest_path.write_text(
            json.dumps({"scenarios": subset_scenarios, "n_scenarios": len(subset_scenarios)}),
            encoding="utf-8",
        )

        cir_translator_clear_cache()
        t0 = time.perf_counter()
        summary = batch_translate_manifest(
            subset_manifest_path,
            output_root=tmp_path / "subset_packs",
            sampling_rate=30.72e6,
            num_taps=32,
            n_jobs=1,
        )
        elapsed = time.perf_counter() - t0

        # Extrapolate: per-scenario cost * 1305 / 8 cores.
        n_subset = summary["n_scenarios"]
        assert n_subset > 0
        per_scenario = elapsed / n_subset
        projected_serial = per_scenario * _TIER_B_FULL_SCENARIO_COUNT
        projected_parallel = projected_serial / _REFERENCE_WORKSTATION_CORES

        # Print the projection so the CI log carries the same kind
        # of diagnostic Sprint 5.5's extrapolate_tier_a.py emits.
        print(
            f"\n[sprint6-wallclock] subset_n={n_subset} "
            f"elapsed={elapsed:.3f}s per_scenario={per_scenario * 1000:.2f}ms "
            f"projected_serial={projected_serial:.1f}s "
            f"projected_parallel={projected_parallel:.1f}s "
            f"budget={_TIER_B_WALL_CLOCK_BUDGET_SECONDS:.0f}s"
        )

        assert projected_parallel < _TIER_B_WALL_CLOCK_BUDGET_SECONDS, (
            f"Tier-B wall-clock projection {projected_parallel:.1f}s "
            f"exceeds the 4-minute budget. Per-scenario cost "
            f"{per_scenario * 1000:.2f}ms is too high; investigate "
            "translator hot path before Sprint 9 wires real CIR data."
        )


# ---------------------------------------------------------------------------
# Sanity: SRKCIRPack is a frozen value type
# ---------------------------------------------------------------------------


class TestPackImmutability:
    """``SRKCIRPack`` is the unit of value passed across loky workers
    and into ``read_srk_cir_pack``'s round-trip; mutability bugs
    here would corrupt cache entries silently."""

    def test_pack_is_frozen(self) -> None:
        pack = passthrough_cir_pack()
        with pytest.raises(Exception):  # noqa: B017 -- FrozenInstanceError
            pack.config = {}  # type: ignore[misc]

    def test_pack_default_meta_is_empty_dict(self) -> None:
        pack = SRKCIRPack(config={"a": 1}, binary=b"")
        assert pack.meta == {}
