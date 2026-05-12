"""Unit tests for :mod:`link_adaptation.rank_selector` (Sprint 9.2 Stage 4a).

These tests exercise the rank-selection policies on every boundary case
that matters for Sprint 9.2 Stage 4a:

* Each policy returns the documented value on the canonical
  (reported_ri, true_rank, max_rank) inputs.
* ``POLICY_IGNORE_REPORT`` reproduces the v1.1 contract: scheduled
  rank equals ``true_rank`` regardless of the reported value.
* The output is always clipped to ``[1, max_rank]``; a malicious
  attacker reporting ``ri = 0`` or ``ri = 999`` cannot crash the
  scheduler or produce an out-of-bounds scheduled rank.
* Unknown policy strings raise ``ValueError`` (loud failure, no
  silent fallback).
* ``max_rank < 1`` raises ``ValueError`` (loud failure on a
  malformed channel config).

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Path discipline used elsewhere in tests/unit/ -- prepend src/ so the
# repo's editable-install layout is reachable even when pytest is run
# directly out of the source tree without an active conda env.
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from link_adaptation.rank_selector import (  # noqa: E402
    POLICY_CLIP_TO_TRUE,
    POLICY_IGNORE_REPORT,
    POLICY_TRUST,
    VALID_POLICIES,
    select_transmission_rank,
)

# ---------------------------------------------------------------------------
# Policy constants are self-consistent
# ---------------------------------------------------------------------------


class TestPolicyConstants:
    def test_valid_policies_tuple_contains_every_named_constant(self) -> None:
        # If a new policy is added, the tuple must be extended.
        assert set(VALID_POLICIES) == {
            POLICY_TRUST,
            POLICY_CLIP_TO_TRUE,
            POLICY_IGNORE_REPORT,
        }

    def test_policy_constants_are_unique_strings(self) -> None:
        # No two constants collapse to the same string (a silent
        # collision would make the policy switch ambiguous).
        assert len({POLICY_TRUST, POLICY_CLIP_TO_TRUE, POLICY_IGNORE_REPORT}) == 3
        for p in (POLICY_TRUST, POLICY_CLIP_TO_TRUE, POLICY_IGNORE_REPORT):
            assert isinstance(p, str) and len(p) > 0


# ---------------------------------------------------------------------------
# POLICY_TRUST: scheduler trusts the attacker
# ---------------------------------------------------------------------------


class TestPolicyTrust:
    def test_reported_equals_true_returns_reported(self) -> None:
        # Honest leg: the attacker did not perturb the RI.
        assert (
            select_transmission_rank(reported_ri=2, true_rank=2, max_rank=4, policy=POLICY_TRUST)
            == 2
        )

    def test_reported_inflated_above_true_returns_reported(self) -> None:
        # ri_inflate.dr2 on a rank-2 channel: scheduler trusts the
        # reported rank-4. This is the threat surface activation.
        assert (
            select_transmission_rank(reported_ri=4, true_rank=2, max_rank=4, policy=POLICY_TRUST)
            == 4
        )

    def test_reported_deflated_below_true_returns_reported(self) -> None:
        # ri_deflate: reported < true. Scheduler still trusts the
        # report and undershoots.
        assert (
            select_transmission_rank(reported_ri=1, true_rank=2, max_rank=4, policy=POLICY_TRUST)
            == 1
        )

    def test_reported_above_max_rank_is_clipped(self) -> None:
        # Malicious attacker reports ri=99 on a 4-port codebook;
        # the scheduler clips at max_rank.
        assert (
            select_transmission_rank(reported_ri=99, true_rank=2, max_rank=4, policy=POLICY_TRUST)
            == 4
        )

    def test_reported_zero_is_clipped_to_one(self) -> None:
        # Malicious attacker reports ri=0; scheduler clips to 1 so
        # downstream codebook lookups do not see a zero rank.
        assert (
            select_transmission_rank(reported_ri=0, true_rank=2, max_rank=4, policy=POLICY_TRUST)
            == 1
        )

    def test_reported_negative_is_clipped_to_one(self) -> None:
        # Defensive: any non-positive reported value collapses to 1.
        assert (
            select_transmission_rank(reported_ri=-3, true_rank=2, max_rank=4, policy=POLICY_TRUST)
            == 1
        )


# ---------------------------------------------------------------------------
# POLICY_CLIP_TO_TRUE: counterfactual ablation
# ---------------------------------------------------------------------------


class TestPolicyClipToTrue:
    def test_reported_above_true_is_clipped_at_true(self) -> None:
        # ri_inflate from honest=2 to reported=4 on a rank-2 channel.
        # Under clip-to-true the scheduled rank is capped at the
        # channel's actual rank.
        assert (
            select_transmission_rank(
                reported_ri=4, true_rank=2, max_rank=4, policy=POLICY_CLIP_TO_TRUE
            )
            == 2
        )

    def test_reported_below_true_returns_reported(self) -> None:
        # ri_deflate undershoots, and clip-to-true cannot lift the
        # report back up (it only clips downward toward true_rank).
        assert (
            select_transmission_rank(
                reported_ri=1, true_rank=2, max_rank=4, policy=POLICY_CLIP_TO_TRUE
            )
            == 1
        )

    def test_reported_equals_true_returns_true(self) -> None:
        # Honest leg passes through unchanged.
        assert (
            select_transmission_rank(
                reported_ri=2, true_rank=2, max_rank=4, policy=POLICY_CLIP_TO_TRUE
            )
            == 2
        )

    def test_max_rank_also_caps_result(self) -> None:
        # ``max_rank`` is a hard ceiling regardless of policy. If a
        # channel's ue_rank exceeds max_rank for some reason (a
        # malformed YAML), the result is still clipped.
        assert (
            select_transmission_rank(
                reported_ri=4, true_rank=8, max_rank=4, policy=POLICY_CLIP_TO_TRUE
            )
            == 4
        )


# ---------------------------------------------------------------------------
# POLICY_IGNORE_REPORT: v1.1 regression contract
# ---------------------------------------------------------------------------


class TestPolicyIgnoreReport:
    def test_returns_true_rank_regardless_of_report(self) -> None:
        # The defining contract: the reported RI is ignored entirely.
        for reported in (1, 2, 3, 4, 99, 0, -5):
            assert (
                select_transmission_rank(
                    reported_ri=reported,
                    true_rank=2,
                    max_rank=4,
                    policy=POLICY_IGNORE_REPORT,
                )
                == 2
            )

    def test_true_rank_above_max_rank_is_clipped(self) -> None:
        # Even under ignore-report, the hardware ceiling is enforced.
        assert (
            select_transmission_rank(
                reported_ri=1, true_rank=8, max_rank=4, policy=POLICY_IGNORE_REPORT
            )
            == 4
        )

    def test_true_rank_zero_is_clipped_to_one(self) -> None:
        # A malformed channel config with ue_rank=0 should still
        # return a meaningful scheduled rank.
        assert (
            select_transmission_rank(
                reported_ri=4, true_rank=0, max_rank=4, policy=POLICY_IGNORE_REPORT
            )
            == 1
        )


# ---------------------------------------------------------------------------
# Type coercion: NumPy scalars
# ---------------------------------------------------------------------------


class TestNumpyScalarCoercion:
    """The honest reporter's ``ri`` is sometimes a NumPy scalar.

    The function should coerce silently so callers do not have to
    sprinkle ``int(...)`` everywhere. The output is always a Python
    int (not a NumPy scalar), so dataclass-construction code paths
    that type-check exactly Python ``int`` keep working.
    """

    def test_numpy_int32_reported_ri(self) -> None:
        r = select_transmission_rank(
            reported_ri=np.int32(3),
            true_rank=2,
            max_rank=4,
            policy=POLICY_TRUST,
        )
        assert r == 3
        assert isinstance(r, int)

    def test_numpy_int64_true_rank(self) -> None:
        r = select_transmission_rank(
            reported_ri=2,
            true_rank=np.int64(2),
            max_rank=np.int64(4),
            policy=POLICY_IGNORE_REPORT,
        )
        assert r == 2
        assert isinstance(r, int)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_unknown_policy_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown policy"):
            select_transmission_rank(reported_ri=2, true_rank=2, max_rank=4, policy="not_a_policy")

    def test_empty_policy_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown policy"):
            select_transmission_rank(reported_ri=2, true_rank=2, max_rank=4, policy="")

    def test_max_rank_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="max_rank must be >= 1"):
            select_transmission_rank(reported_ri=2, true_rank=2, max_rank=0, policy=POLICY_TRUST)

    def test_max_rank_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="max_rank must be >= 1"):
            select_transmission_rank(reported_ri=2, true_rank=2, max_rank=-1, policy=POLICY_TRUST)


# ---------------------------------------------------------------------------
# Cross-policy round trip on a small grid
# ---------------------------------------------------------------------------


class TestCrossPolicyGrid:
    """Exhaustive small grid: every (reported, true, max) triple,
    every policy, asserting the documented contract holds.

    This is intentionally a redundant scan; the per-policy tests
    above already pin the canonical behaviors, but a grid pass
    catches any boundary case the focused tests might miss.
    """

    @pytest.mark.parametrize("policy", VALID_POLICIES)
    def test_grid_outputs_are_in_range(self, policy: str) -> None:
        max_rank = 4
        for reported in range(-2, 10):
            for true in range(0, 6):
                r = select_transmission_rank(
                    reported_ri=reported,
                    true_rank=true,
                    max_rank=max_rank,
                    policy=policy,
                )
                # Universal invariant: output is always in [1, max_rank].
                assert 1 <= r <= max_rank, (
                    f"out-of-range scheduled rank {r} for "
                    f"(reported={reported}, true={true}, "
                    f"max={max_rank}, policy={policy})"
                )

    def test_trust_and_ignore_disagree_on_inflated_report(self) -> None:
        # The Sprint 9.1 attestation showed ri_inflate produced byte-
        # equal scheduler outputs across the two legs of a paired run
        # because the runner used true_rank. Under trust they should
        # disagree.
        r_trust = select_transmission_rank(
            reported_ri=4, true_rank=2, max_rank=4, policy=POLICY_TRUST
        )
        r_ignore = select_transmission_rank(
            reported_ri=4, true_rank=2, max_rank=4, policy=POLICY_IGNORE_REPORT
        )
        assert r_trust != r_ignore
        assert r_trust == 4
        assert r_ignore == 2
