"""Phase 4 Sprint 9.5 Phase C -- urban_canyon_multiue_mimo unit tests.

``urban_canyon_multiue_mimo`` is the rank-2 (2x4) RT sibling of
``urban_canyon_multiue``, added as a NEW channel-registry entry
(slot 6) so the rank-1 SISO multi-UE channel stays intact -- the
rank-1 variant is the only one the SRK CUDA emulator can round-trip
(SRK is SISO-only) and the existing v1 lockstep / Phase B shards
were gated against it.

This module pins the sionna-free side of that feature:

(i)   the new channel YAML declares the rank seam fields the runner
      reads (``ue_rank``, ``codebook_name``) plus the RT-convention
      top-level antenna geometry (``num_ut_ant`` / ``num_bs_ant``);
(ii)  the antenna geometry physically supports the declared rank;
(iii) ``CHANNEL_REGISTRY`` carries slot 6 and round-trips;
(iv)  REGRESSION -- ``urban_canyon_multiue`` (slot 5) is untouched:
      still rank-1, still SISO, still carries no antenna fields;
(v)   REGRESSION -- ``urban_street_canyon_preset`` with default args
      reproduces the pre-Sprint-9.5-Phase-C hardcode
      (``num_ut_ant=1``, ``num_bs_ant=4``) bit-for-bit, so every
      existing caller materializes byte-equivalent scenes; the new
      ``num_ut_ant`` / ``num_bs_ant`` kwargs work and never perturb
      the trajectory bank.

The companion integration module
``tests/integration/test_urban_canyon_multiue_mimo.py`` pins the
runner-side plumbing (four-stage resolver, preferred-PMI cache,
multi-UE dispatch, sweep materializer).

Note: ``urban_canyon_multiue_mimo`` is deliberately NOT added to
``tests/unit/test_channel_rank_kwarg_seam.py::_MULTI_RANK_CHANNELS``.
That module asserts antenna geometry lives inside the
``channel_config`` block, which is the PHY/stochastic convention
(cdl_a / tdl_c / tdl_d). RT channels carry no ``channel_config``
block and declare antenna counts as top-level fields instead, so
the RT convention gets its own dedicated check here.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from channel.sionna_rt_scenes import urban_street_canyon_preset  # noqa: E402
from harness.schema import CHANNEL_REGISTRY, default_channel_registry  # noqa: E402
from harness.sweep import load_component_yaml  # noqa: E402

_CONFIGS_ROOT = _REPO_ROOT / "configs"

_MIMO_CHANNEL = "urban_canyon_multiue_mimo"
_RANK1_CHANNEL = "urban_canyon_multiue"


# ---------------------------------------------------------------------------
# (i) + (ii) the new channel YAML
# ---------------------------------------------------------------------------


class TestUrbanCanyonMultiueMimoYAML:
    """The rank-2 RT channel YAML declares the fields the runner reads."""

    @pytest.fixture(scope="class")
    def cfg(self) -> dict:
        return load_component_yaml("channels", _MIMO_CHANNEL, _CONFIGS_ROOT)

    def test_identity_fields(self, cfg: dict) -> None:
        """Name / id / RT-dispatch fields match the registry contract."""
        assert cfg.get("name") == _MIMO_CHANNEL
        assert int(cfg.get("channel_id")) == 6
        assert cfg.get("source_family") == "rt"
        assert cfg.get("scene_preset") == "urban_street_canyon"
        assert cfg.get("tier") == "A"
        # MIMO scenes do not round-trip through the SISO-only SRK
        # CUDA emulator, so the channel is offline-only.
        assert cfg.get("online_eligible") is False
        # The runner's _execute_multiue_scenario asserts the channel
        # YAML's num_vehicle_ues matches the sweep block's num_ues.
        assert int(cfg.get("num_vehicle_ues")) == 4

    def test_rank_seam_fields(self, cfg: dict) -> None:
        """``ue_rank`` / ``codebook_name`` are the seam the four-stage
        resolver reads. A regression that dropped either would silently
        degrade the channel to SISO at runtime."""
        assert int(cfg.get("ue_rank")) == 2
        assert cfg.get("codebook_name") == "type1_4port"

    def test_antenna_geometry_is_top_level(self, cfg: dict) -> None:
        """RT channels carry antenna counts as TOP-LEVEL fields, not in
        a ``channel_config`` block (the scene geometry comes from the
        preset factory, not a YAML-instantiable dataclass). The runner
        edits read ``num_ut_ant`` / ``num_bs_ant`` from the top level."""
        assert int(cfg.get("num_ut_ant")) == 2
        assert int(cfg.get("num_bs_ant")) == 4
        # The RT convention: no Hydra channel_config dataclass block.
        assert "channel_config" not in cfg, (
            "urban_canyon_multiue_mimo is an RT channel and must not "
            "carry a channel_config block; antenna geometry is top-level"
        )

    def test_antenna_geometry_supports_declared_rank(self, cfg: dict) -> None:
        """``num_ut_ant >= ue_rank`` and ``num_bs_ant >= ue_rank`` so the
        declared rank is physically non-degenerate.

        A YAML-only ``ue_rank: 2`` bump on a 1x4 channel would stamp a
        fictional rank-2 honest report on a structurally rank-1 channel
        -- the exact trap the cdl_a_rt.yaml header warns against. The
        2x4 geometry here makes rank-2 real.
        """
        ue_rank = int(cfg.get("ue_rank"))
        num_ut_ant = int(cfg.get("num_ut_ant"))
        num_bs_ant = int(cfg.get("num_bs_ant"))
        assert num_ut_ant >= ue_rank, (
            f"num_ut_ant={num_ut_ant} < ue_rank={ue_rank}: the per-UE "
            f"channel matrix cannot physically support the declared rank"
        )
        assert num_bs_ant >= ue_rank, (
            f"num_bs_ant={num_bs_ant} < ue_rank={ue_rank}: the BS array "
            f"cannot physically support the declared rank"
        )

    def test_has_snr_grid(self, cfg: dict) -> None:
        """A non-empty mean SNR grid so the materializer emits cells."""
        grid = cfg.get("mean_snr_db_grid")
        assert isinstance(grid, list) and len(grid) >= 1
        assert all(isinstance(v, (int | float)) for v in grid)


# ---------------------------------------------------------------------------
# (iii) the channel registry
# ---------------------------------------------------------------------------


class TestChannelRegistrySlot6:
    """``CHANNEL_REGISTRY`` carries the new slot and stays consistent."""

    def test_slot_6_is_mimo_channel(self) -> None:
        assert CHANNEL_REGISTRY.get(6) == _MIMO_CHANNEL

    def test_default_registry_round_trips_with_slot_6(self) -> None:
        """``default_channel_registry()`` returns a fresh copy equal to
        the module-level dict -- adding slot 6 must not desync them."""
        fresh = default_channel_registry()
        assert fresh == CHANNEL_REGISTRY
        assert fresh[6] == _MIMO_CHANNEL
        # Defensive-copy contract: mutating the copy must not bleed back.
        fresh[999] = "scratch"
        assert 999 not in CHANNEL_REGISTRY

    def test_rank1_sibling_still_slot_5(self) -> None:
        """The rank-2 channel is ADDITIVE: slot 5 is unchanged so the
        existing urban_canyon_multiue HDF5 shards keep their channel_id."""
        assert CHANNEL_REGISTRY.get(5) == _RANK1_CHANNEL

    def test_yaml_channel_id_matches_registry(self) -> None:
        """The YAML's ``channel_id`` field agrees with the registry slot
        so the runner's reverse lookup and the HDF5 stamp are consistent."""
        cfg = load_component_yaml("channels", _MIMO_CHANNEL, _CONFIGS_ROOT)
        cid = int(cfg["channel_id"])
        assert CHANNEL_REGISTRY[cid] == _MIMO_CHANNEL


# ---------------------------------------------------------------------------
# (iv) REGRESSION -- the rank-1 channel is untouched
# ---------------------------------------------------------------------------


class TestRank1UrbanCanyonUnchanged:
    """``urban_canyon_multiue`` (slot 5) must stay rank-1 SISO.

    The whole point of adding a NEW channel rather than bumping slot 5
    is to leave the rank-1 channel byte-identical -- it stays the
    SRK-round-trippable SISO variant and keeps the v1 lockstep / Phase B
    shards valid. This class fails loudly if the rank-2 edit leaked into
    the rank-1 YAML.
    """

    @pytest.fixture(scope="class")
    def cfg(self) -> dict:
        return load_component_yaml("channels", _RANK1_CHANNEL, _CONFIGS_ROOT)

    def test_still_rank_1(self, cfg: dict) -> None:
        """``ue_rank`` is absent (runner defaults to 1) or explicitly 1."""
        ue_rank = cfg.get("ue_rank", 1)
        assert int(ue_rank) == 1, (
            f"urban_canyon_multiue must stay rank-1, got ue_rank={ue_rank!r}; "
            f"the Sprint 9.5 Phase C rank-2 edit must land in "
            f"urban_canyon_multiue_mimo only"
        )

    def test_no_top_level_antenna_fields(self, cfg: dict) -> None:
        """The rank-1 channel carries no antenna geometry: it falls
        through to the preset defaults (num_ut_ant=1, num_bs_ant=4),
        which is exactly its pre-Sprint-9.5-Phase-C behaviour."""
        assert "num_ut_ant" not in cfg
        assert "num_bs_ant" not in cfg

    def test_still_rt_siso_no_channel_config(self, cfg: dict) -> None:
        """Identity fields unchanged: still RT, still slot 5, still no
        channel_config block, no codebook escalation."""
        assert cfg.get("source_family") == "rt"
        assert int(cfg.get("channel_id")) == 5
        assert "channel_config" not in cfg
        # codebook_name absent -> runner default "siso"; a rank-2
        # codebook leaking in here would be the regression.
        assert cfg.get("codebook_name") in (None, "siso")


# ---------------------------------------------------------------------------
# (v) REGRESSION + new behaviour -- the parameterized preset
# ---------------------------------------------------------------------------


class TestUrbanStreetCanyonPresetParameterization:
    """``urban_street_canyon_preset`` gained ``num_ut_ant`` /
    ``num_bs_ant`` kwargs. Defaults reproduce the old hardcode; the new
    values build a real 2x4 scene; neither perturbs the trajectory bank.
    """

    def test_default_args_reproduce_hardcode(self) -> None:
        """REGRESSION: default args give num_ut_ant=1, num_bs_ant=4 --
        the pre-Sprint-9.5-Phase-C hardcode. Every existing caller (the
        rank-1 urban_canyon_multiue multi-UE block) that does not pass
        the new kwargs therefore materializes a byte-equivalent scene."""
        cfg = urban_street_canyon_preset(num_vehicle_ues=4, seed_idx=0)
        assert cfg.num_ut_ant == 1
        assert cfg.num_bs_ant == 4

    def test_single_ue_path_unchanged(self) -> None:
        """REGRESSION: the cdl_a_rt single-UE path calls the preset as
        ``urban_street_canyon_preset(num_vehicle_ues=1)`` with no antenna
        kwargs -- it must still get the 1x4 defaults."""
        cfg = urban_street_canyon_preset(num_vehicle_ues=1)
        assert cfg.num_ut_ant == 1
        assert cfg.num_bs_ant == 4

    def test_mimo_kwargs_build_2x4_scene(self) -> None:
        """The new kwargs flow into the RTSceneConfig: num_ut_ant=2
        makes the per-UE channel matrix physically rank-2-capable."""
        cfg = urban_street_canyon_preset(num_vehicle_ues=4, seed_idx=0, num_ut_ant=2, num_bs_ant=4)
        assert cfg.num_ut_ant == 2
        assert cfg.num_bs_ant == 4

    def test_antenna_kwargs_do_not_perturb_trajectories(self) -> None:
        """The antenna geometry and the trajectory bank are orthogonal:
        passing num_ut_ant=2 must leave UE trajectories, BS placement,
        scene name, carrier frequency and ray-depth bit-identical to the
        rank-1 call at the same seed. Only the antenna counts differ."""
        rank1 = urban_street_canyon_preset(num_vehicle_ues=4, seed_idx=2)
        rank2 = urban_street_canyon_preset(
            num_vehicle_ues=4, seed_idx=2, num_ut_ant=2, num_bs_ant=4
        )
        assert rank2.ut_pos_start == rank1.ut_pos_start
        assert rank2.ut_pos_end == rank1.ut_pos_end
        assert rank2.bs_position == rank1.bs_position
        assert rank2.bs_look_at == rank1.bs_look_at
        assert rank2.scene_name == rank1.scene_name
        assert rank2.carrier_frequency == rank1.carrier_frequency
        assert rank2.max_depth == rank1.max_depth
        assert rank2.bs_power_dbm == rank1.bs_power_dbm
        # The ONLY intended difference:
        assert (rank2.num_ut_ant, rank2.num_bs_ant) == (2, 4)
        assert (rank1.num_ut_ant, rank1.num_bs_ant) == (1, 4)

    @pytest.mark.parametrize("bad_value", [0, -1])
    def test_rejects_non_positive_num_ut_ant(self, bad_value: int) -> None:
        with pytest.raises(ValueError, match="num_ut_ant"):
            urban_street_canyon_preset(num_vehicle_ues=4, num_ut_ant=bad_value)

    @pytest.mark.parametrize("bad_value", [0, -1])
    def test_rejects_non_positive_num_bs_ant(self, bad_value: int) -> None:
        with pytest.raises(ValueError, match="num_bs_ant"):
            urban_street_canyon_preset(num_vehicle_ues=4, num_bs_ant=bad_value)

    def test_existing_num_vehicle_ues_validation_intact(self) -> None:
        """REGRESSION: adding the antenna validation must not disturb the
        pre-existing num_vehicle_ues bounds checks."""
        with pytest.raises(ValueError, match="num_vehicle_ues"):
            urban_street_canyon_preset(num_vehicle_ues=0)
        with pytest.raises(ValueError, match="num_vehicle_ues"):
            urban_street_canyon_preset(num_vehicle_ues=9)
