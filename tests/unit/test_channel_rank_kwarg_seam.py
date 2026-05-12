"""Phase 4 Sprint 9.3 Phase A -- channel rank kwarg seam tests.

The runner's per-UE rank threading reads ``spec.channel_cfg.get("ue_rank", 1)``
in :func:`scripts/01_generate_wheatley_csi.py::_execute_scenario` and stamps
the resulting integer onto :class:`harness.offline_runner.UEContext.rank`.
The channel YAML is therefore the single source of truth for a scenario's
declared rank.

This module pins the YAML side of that seam. For every channel that the
Sprint 8.3 / Sprint 9.3 multi-rank harness depends on, it asserts:

(i)   ``load_component_yaml`` returns a dict with the expected ``ue_rank``.
(ii)  The dict also carries the matching ``codebook_name`` declared by
      Sprint 9.2 Stage 4b-codebook.
(iii) The channel_config block's antenna geometry is consistent with the
      declared rank -- ``num_ut_ant >= ue_rank`` and ``num_bs_ant >= ue_rank``
      so the Sionna PHY constructor receives a non-degenerate geometry.
(iv)  Channels not in the multi-rank set (only AWGN currently) default to
      rank-1 (``ue_rank`` either absent or explicitly 1) so the v1.1
      byte-equality contract on AWGN shards is preserved.

CDL-A is the template (Sprint 8.3); TDL-C and TDL-D are the Sprint 9.3
Phase A additions. ``urban_canyon_multiue`` is excluded because its
multi-UE rank story is Sprint 9.5's scope (Phase 8 deliverable).

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from harness.sweep import load_component_yaml  # noqa: E402

_CONFIGS_ROOT = _REPO_ROOT / "configs"


# ---------------------------------------------------------------------------
# Parameter sets
# ---------------------------------------------------------------------------

# (channel_name, expected_ue_rank, expected_codebook_name)
#
# CDL-A is Sprint 8.3 (4-port BS, 2-port UE, type1_4port codebook). The
# tdl_c / tdl_d rows are the Sprint 9.3 Phase A additions (2-port BS,
# 2-port UE, type1_2port codebook).
_MULTI_RANK_CHANNELS: list[tuple[str, int, str]] = [
    ("cdl_a", 2, "type1_4port"),
    ("tdl_c", 2, "type1_2port"),
    ("tdl_d", 2, "type1_2port"),
]


# ---------------------------------------------------------------------------
# Multi-rank channels: positive contract
# ---------------------------------------------------------------------------


class TestMultiRankChannelYAML:
    """Assert the Sprint 8.3 / 9.3 multi-rank channel YAMLs declare
    the rank seam fields the runner expects."""

    @pytest.mark.parametrize(
        ("channel_name", "expected_ue_rank", "expected_codebook_name"),
        _MULTI_RANK_CHANNELS,
    )
    def test_ue_rank_threads_through_channel_yaml(
        self,
        channel_name: str,
        expected_ue_rank: int,
        expected_codebook_name: str,
    ) -> None:
        """``load_component_yaml`` returns ``ue_rank`` and ``codebook_name``
        with the expected values.

        This is the YAML side of the seam the runner reads at
        ``scripts/01_generate_wheatley_csi.py:790`` via
        ``spec.channel_cfg.get("ue_rank", 1)``. A regression that
        accidentally removed ``ue_rank: 2`` from the YAML would fall
        through to the default ``1`` and silently degrade the
        scenario to SISO; this test fires before the v1 sweep
        executes so the regression is caught at lint time.
        """
        cfg = load_component_yaml("channels", channel_name, _CONFIGS_ROOT)
        assert cfg.get("ue_rank") == expected_ue_rank, (
            f"channel {channel_name!r}: expected ue_rank={expected_ue_rank}, "
            f"got {cfg.get('ue_rank')!r}"
        )
        assert cfg.get("codebook_name") == expected_codebook_name, (
            f"channel {channel_name!r}: expected codebook_name="
            f"{expected_codebook_name!r}, got {cfg.get('codebook_name')!r}"
        )

    @pytest.mark.parametrize(
        ("channel_name", "expected_ue_rank", "expected_codebook_name"),
        _MULTI_RANK_CHANNELS,
    )
    def test_antenna_geometry_supports_declared_rank(
        self,
        channel_name: str,
        expected_ue_rank: int,
        expected_codebook_name: str,
    ) -> None:
        """The Sionna PHY antenna geometry must support the declared
        rank: ``num_ut_ant >= ue_rank`` and ``num_bs_ant >= ue_rank``.

        Sprint 8.3's cdl_a.yaml docstring warns that bumping
        ``ue_rank`` without a matching antenna-geometry bump produces
        a silent rank-1 fall-through in Sionna PHY. The Sprint 9.3
        Phase A tdl_c / tdl_d edits avoid this trap by raising both
        antenna counts to 2 alongside ``ue_rank: 2``. This test
        enforces the invariant at lint time.

        Note: ``codebook_name`` is in the signature to match the
        parametrize tuple; the antenna-geometry check itself does
        not consume it.
        """
        del expected_codebook_name  # signature uniformity; unused here
        cfg = load_component_yaml("channels", channel_name, _CONFIGS_ROOT)
        channel_config = cfg.get("channel_config", {})
        num_ut_ant = int(channel_config.get("num_ut_ant", 0))
        num_bs_ant = int(channel_config.get("num_bs_ant", 0))
        assert num_ut_ant >= expected_ue_rank, (
            f"channel {channel_name!r}: num_ut_ant={num_ut_ant} < "
            f"declared ue_rank={expected_ue_rank}; Sionna PHY would "
            f"silently fall through to rank-1"
        )
        assert num_bs_ant >= expected_ue_rank, (
            f"channel {channel_name!r}: num_bs_ant={num_bs_ant} < "
            f"declared ue_rank={expected_ue_rank}; Sionna PHY would "
            f"silently fall through to rank-1"
        )

    @pytest.mark.parametrize(
        ("channel_name", "expected_ue_rank", "expected_codebook_name"),
        _MULTI_RANK_CHANNELS,
    )
    def test_preferred_pmi_sidecar_path_resolves(
        self,
        channel_name: str,
        expected_ue_rank: int,
        expected_codebook_name: str,
    ) -> None:
        """The Sprint 9.2 preferred-PMI sidecar at
        ``configs/channels/<channel_name>.preferred_pmi.json``
        exists on disk for every multi-rank channel.

        The sidecar's content is generated/validated by Sprint 9.2's
        ``src/channel/preferred_precoder.py`` against the channel
        YAML's geometry; this test only asserts the file is present
        at the canonical path so a missing sidecar surfaces as a
        config-time error rather than a runtime KeyError inside
        ``UEContext.preferred_pmi_per_ri`` lookup.
        """
        del expected_ue_rank, expected_codebook_name  # unused here
        sidecar_path = _CONFIGS_ROOT / "channels" / f"{channel_name}.preferred_pmi.json"
        assert sidecar_path.is_file(), (
            f"channel {channel_name!r}: missing preferred-PMI sidecar at "
            f"{sidecar_path}; Sprint 9.2 Stage 4b-preferred requires "
            f"one sidecar per multi-rank channel YAML"
        )


# ---------------------------------------------------------------------------
# Rank-1 channels: regression contract
# ---------------------------------------------------------------------------


class TestRank1ChannelYAML:
    """Assert that channels not in the Sprint 9.3 multi-rank set
    continue to declare rank-1 (either explicitly or by omission).

    AWGN is the only Tier-B channel that stays SISO after Sprint
    9.3 Phase A: the spatial-uncorrelation property of AWGN makes
    rank-2 AWGN information-equivalent to rank-1 up to a constant
    noise floor, so adding AWGN MIMO would inflate the dataset
    without producing new signal. ``urban_canyon_multiue`` stays
    rank-1 because Sprint 9.5 owns its multi-UE rank story.
    """

    @pytest.mark.parametrize("channel_name", ["awgn"])
    def test_rank1_channel_yaml_omits_or_pins_ue_rank_1(self, channel_name: str) -> None:
        cfg = load_component_yaml("channels", channel_name, _CONFIGS_ROOT)
        # The runner default is 1 when the key is absent; either
        # absence or an explicit 1 satisfies the rank-1 contract.
        ue_rank = cfg.get("ue_rank", 1)
        assert int(ue_rank) == 1, (
            f"channel {channel_name!r}: expected ue_rank=1 (or absent), "
            f"got {ue_rank!r}; Sprint 9.3 Phase A did not extend this "
            f"channel to MIMO -- check the YAML edit was scoped to "
            f"tdl_c/tdl_d only"
        )
