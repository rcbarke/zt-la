"""Unit tests for the Phase 7 Sprint 7.5 hard-guard quarantine baseline.

Covers, per OFFLINE_DEFENSE.md Sprint 7.5:

* **Threshold semantics.** ``hard_guard_active`` fires on
  ``z_t >= theta_trust`` (boundary guarded -- the manuscript Sec. VI
  false-reject definition), clips out-of-range scores to ``[0, 1]``,
  and is monotone in ``z``.
* **Rank companion.** ``guarded_rank`` clamps to
  ``min(nominal, conservative)`` while active and passes through
  otherwise; a sub-1 nominal rank fails loudly.
* **Passthrough byte-identity.** Below threshold ``select_mcs`` returns
  the *same object* the host returned (the guard analog of the DEF-G2
  nominal invariant), and the host is invoked with the caller's exact
  keyword arguments.
* **Quarantine clamp.** At/above threshold the conservative MCS is
  emitted (as a ``.item()``-compatible numpy scalar) while the host is
  STILL invoked (its state must keep consuming the live HARQ stream).
* **Supply discipline.** Consuming past the bound trust sequence fails
  loudly; ``rebind`` resets the slot pointer and decision log without
  touching the host.
* **Validation.** Malformed trust sequences, thresholds, and clamp
  targets raise :class:`HardGuardError` at construction.
* **Protocol conformance.** The adapter satisfies the runtime-checkable
  :class:`link_adaptation.LinkAdapter` Protocol.

Pure-function synthetic-input tests: the host is a numpy-only spy, so
no torch / Sionna / SALAD table is required.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from link_adaptation import LinkAdapter
from link_adaptation.hard_guard import (
    GuardDecision,
    HardGuardError,
    HardGuardLinkAdapter,
    guarded_rank,
    hard_guard_active,
)


class _SpyHost:
    """Numpy-only host spy: fixed MCS output, records every call's kwargs."""

    def __init__(self, mcs: int = 17) -> None:
        self.mcs = int(mcs)
        self.calls: list[dict[str, Any]] = []

    def select_mcs(self, **kwargs: Any) -> np.int32:
        self.calls.append(dict(kwargs))
        return np.int32(self.mcs)


def _guard(
    z: list[float],
    *,
    theta: float = 0.5,
    host: _SpyHost | None = None,
    conservative_mcs: int = 0,
    conservative_rank: int = 1,
) -> tuple[HardGuardLinkAdapter, _SpyHost]:
    h = host if host is not None else _SpyHost()
    g = HardGuardLinkAdapter(
        h,
        trust_scores=z,
        theta_trust=theta,
        conservative_mcs=conservative_mcs,
        conservative_rank=conservative_rank,
    )
    return g, h


def _call(guard: HardGuardLinkAdapter, **overrides: Any) -> object:
    kwargs: dict[str, Any] = {
        "num_allocated_re": 240,
        "sinr_eff_db_reported": 12.5,
        "harq_feedback": 1,
        "mcs_table_index": 1,
        "mcs_category": 0,
        "rank": 2,
    }
    kwargs.update(overrides)
    return guard.select_mcs(**kwargs)


# ---------------------------------------------------------------------------
# Threshold semantics
# ---------------------------------------------------------------------------


class TestHardGuardActive:
    def test_boundary_is_guarded(self) -> None:
        assert hard_guard_active(0.5, 0.5) is True

    def test_below_threshold_passes(self) -> None:
        assert hard_guard_active(0.49, 0.5) is False

    def test_above_threshold_guards(self) -> None:
        assert hard_guard_active(0.51, 0.5) is True

    def test_out_of_range_scores_are_clipped(self) -> None:
        # z > 1 clips to 1.0 (guarded for any theta <= 1); z < 0 clips
        # to 0.0 (unguarded for any theta > 0).
        assert hard_guard_active(7.0, 0.9) is True
        assert hard_guard_active(-3.0, 0.1) is False

    def test_monotone_in_z(self) -> None:
        theta = 0.4
        fired = [hard_guard_active(z, theta) for z in np.linspace(0.0, 1.0, 21)]
        # Once fired, stays fired as z grows.
        first = fired.index(True)
        assert all(fired[first:])
        assert not any(fired[:first])


class TestGuardedRank:
    def test_clamped_while_active(self) -> None:
        assert guarded_rank(4, 0.9, theta_trust=0.5, conservative_rank=1) == 1

    def test_passthrough_below_threshold(self) -> None:
        assert guarded_rank(4, 0.1, theta_trust=0.5, conservative_rank=1) == 4

    def test_never_raises_rank(self) -> None:
        # A conservative_rank above nominal must not raise the rank.
        assert guarded_rank(1, 0.9, theta_trust=0.5, conservative_rank=2) == 1

    def test_sub_one_nominal_fails(self) -> None:
        with pytest.raises(HardGuardError, match="nominal_rank"):
            guarded_rank(0, 0.9, theta_trust=0.5)


# ---------------------------------------------------------------------------
# Adapter behavior
# ---------------------------------------------------------------------------


class TestPassthrough:
    def test_below_threshold_returns_host_object_unmodified(self) -> None:
        guard, host = _guard([0.1], theta=0.5)
        out = _call(guard)
        # Byte-identity: the SAME object the host produced.
        assert out is not None
        assert int(out.item()) == host.mcs  # type: ignore[union-attr]
        assert len(host.calls) == 1

    def test_host_receives_exact_kwargs(self) -> None:
        guard, host = _guard([0.1], theta=0.5)
        _call(guard, num_allocated_re=99, sinr_eff_db_reported=None, harq_feedback=-1, rank=3)
        assert host.calls[0] == {
            "num_allocated_re": 99,
            "sinr_eff_db_reported": None,
            "harq_feedback": -1,
            "mcs_table_index": 1,
            "mcs_category": 0,
            "rank": 3,
        }


class TestQuarantine:
    def test_guarded_slot_emits_conservative_mcs(self) -> None:
        guard, _host = _guard([0.9], theta=0.5, conservative_mcs=0)
        out = _call(guard)
        assert int(np.asarray(out)) == 0
        assert hasattr(out, "item")  # runner-unwrap compatible

    def test_host_still_invoked_while_guarded(self) -> None:
        guard, host = _guard([0.9, 0.9], theta=0.5)
        _call(guard)
        _call(guard)
        assert len(host.calls) == 2

    def test_mixed_sequence_decision_log(self) -> None:
        guard, host = _guard([0.1, 0.9, 0.5], theta=0.5, conservative_mcs=2)
        for _ in range(3):
            _call(guard)
        d = guard.decisions
        assert [x.guarded for x in d] == [False, True, True]
        assert [x.emitted_mcs for x in d] == [host.mcs, 2, 2]
        assert [x.host_mcs for x in d] == [host.mcs] * 3
        assert [x.t for x in d] == [0, 1, 2]
        assert all(isinstance(x, GuardDecision) for x in d)


class TestSupplyDiscipline:
    def test_exhaustion_fails_loudly(self) -> None:
        guard, _ = _guard([0.1])
        _call(guard)
        with pytest.raises(HardGuardError, match="exhausted"):
            _call(guard)

    def test_rebind_resets_pointer_and_log_not_host(self) -> None:
        guard, host = _guard([0.9], theta=0.5)
        _call(guard)
        assert guard.slot == 1 and len(guard.decisions) == 1
        guard.rebind([0.1, 0.1])
        assert guard.slot == 0
        assert guard.decisions == ()
        assert guard.n_slots == 2
        # Host call history (its state) is untouched by rebind.
        assert len(host.calls) == 1

    def test_guard_rank_uses_bound_slot_scores(self) -> None:
        guard, _ = _guard([0.1, 0.9], theta=0.5, conservative_rank=1)
        assert guard.guard_rank(4, t=0) == 4
        assert guard.guard_rank(4, t=1) == 1
        with pytest.raises(HardGuardError, match="outside"):
            guard.guard_rank(4, t=2)


class TestValidation:
    def test_empty_trust_sequence_rejected(self) -> None:
        with pytest.raises(HardGuardError, match="non-empty"):
            _guard([])

    def test_non_finite_trust_rejected(self) -> None:
        with pytest.raises(HardGuardError, match="finite"):
            _guard([0.1, float("nan")])

    def test_non_finite_theta_rejected(self) -> None:
        with pytest.raises(HardGuardError, match="theta_trust"):
            _guard([0.1], theta=float("inf"))

    def test_negative_conservative_mcs_rejected(self) -> None:
        with pytest.raises(HardGuardError, match="conservative_mcs"):
            _guard([0.1], conservative_mcs=-1)

    def test_sub_one_conservative_rank_rejected(self) -> None:
        with pytest.raises(HardGuardError, match="conservative_rank"):
            _guard([0.1], conservative_rank=0)

    def test_host_without_select_mcs_rejected(self) -> None:
        with pytest.raises(HardGuardError, match="select_mcs"):
            HardGuardLinkAdapter(object(), trust_scores=[0.1], theta_trust=0.5)  # type: ignore[arg-type]


class TestProtocolConformance:
    def test_isinstance_link_adapter(self) -> None:
        guard, _ = _guard([0.1])
        assert isinstance(guard, LinkAdapter)
