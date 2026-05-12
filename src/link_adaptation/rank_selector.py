"""Stage 4a -- Rank selection (Phase 4 Sprint 9.2).

This module implements the first sub-stage of the Sprint 9.2 four-stage
scheduler layer. The rank selector decides the **scheduled transmission
rank** ``R_sched`` from the (possibly attacker-perturbed) reported
``RI`` and the channel-side ground-truth rank ``R_true``, under one of
three policies.

Why a separate sub-stage
------------------------
Sprint 9.1's flat-cell attestation showed that the v1.1 runner threaded
``rank=int(rank)`` (the channel-side ground-truth rank) into
``controller.select_mcs(...)`` directly. The attacker-perturbed
``ri_attacked`` field on the ``CSIReport`` never reached the scheduler
because the runner used the channel's rank rather than the attacker's
rank. That is the first of the four gaps the Sprint 9.2 architectural
correction closes; this module decouples the **reported state** the
scheduler consumes from the **scheduling decision** the gNB applies.

The three policies decouple two orthogonal questions: what to do when
the attacker says the channel is rank-2 but the channel is rank-1, and
how to reproduce the v1.1 contract for byte-equality regression
testing.

* :data:`POLICY_TRUST` -- the paper's threat model. The scheduler
  trusts the reported RI and uses it (clipped to ``[1, max_rank]``)
  as the scheduled rank. This is the policy that activates the threat
  surface and is the default for Sprint 9.3+ regeneration.
* :data:`POLICY_CLIP_TO_TRUE` -- a counterfactual ablation:
  ``min(reported_ri, true_rank)``. Models a scheduler that always
  caps the scheduled rank at the channel's capacity. Useful for
  diagnostic studies that disentangle "the attacker reported a high
  rank" from "the scheduler used a high rank".
* :data:`POLICY_IGNORE_REPORT` -- reproduces the v1.1 behavior
  bit-for-bit. The scheduled rank is ``true_rank`` regardless of the
  attacker's report. This is the regression contract; the Sprint 9.2
  G7 sub-assertion (5) asserts that the runner under this policy
  matches the frozen v1.1 release archive byte-for-byte for the
  ``cdl_a/ri_inflate.dr2/olla/seed0`` shard.

References
----------
* DEVELOPMENT.md Sprint 9.2 Stage 4a.
* Paper Sec. III "displaced threat surface" framing.
* Sprint 9.1 attestation: ``flat_cell_attestation.json``
  ``controller_rank_invariant`` verdict class.
"""

from __future__ import annotations

__all__ = [
    "POLICY_CLIP_TO_TRUE",
    "POLICY_IGNORE_REPORT",
    "POLICY_TRUST",
    "VALID_POLICIES",
    "select_transmission_rank",
]

#: Trust the reported RI (clipped to ``[1, max_rank]``).
#:
#: This is the paper's modeled threat surface and the Sprint 9.3+
#: default. Under this policy the scheduled rank can exceed the
#: channel's true rank, in which case the Stage 4c per-layer SINR
#: helper splits the total channel power across more layers than the
#: channel can support and flags the spurious layers with the
#: rank-overflow penalty.
POLICY_TRUST: str = "trust"

#: Clip the reported RI at the channel's true rank.
#:
#: ``min(reported_ri, true_rank)``. A counterfactual ablation policy
#: that models a scheduler with independent knowledge of the channel
#: rank (e.g. from SRS reciprocity). The scheduled rank can never
#: exceed the channel's capacity, so the rank-overflow regime in
#: Stage 4c is not exercised; the threat surface reduces to per-layer
#: SINR distribution (when ``reported_ri < true_rank``) and the
#: precoder-mismatch penalty.
POLICY_CLIP_TO_TRUE: str = "clip_to_true"

#: Ignore the reported RI; use the channel's true rank.
#:
#: This reproduces the v1.1 behavior bit-for-bit. The runner under
#: this policy is the regression contract for the Sprint 9.2 G7
#: sub-assertion (5). It is NOT the recommended Sprint 9.3+ policy
#: for new shards.
POLICY_IGNORE_REPORT: str = "ignore_report"


#: Tuple of every valid policy string. Useful for argparse choices,
#: YAML schema validation, and ``in`` checks in test fixtures.
VALID_POLICIES: tuple[str, ...] = (
    POLICY_TRUST,
    POLICY_CLIP_TO_TRUE,
    POLICY_IGNORE_REPORT,
)


def select_transmission_rank(
    reported_ri: int,
    true_rank: int,
    max_rank: int,
    *,
    policy: str = POLICY_TRUST,
) -> int:
    """Return the scheduled transmission rank for a slot.

    Parameters
    ----------
    reported_ri
        The Rank Indicator as it reaches the scheduler. On a non-
        attacked leg this equals the honest reporter's RI; on an
        attacked leg this is the (possibly perturbed) value the
        attack injector returned via the ``CSIReport.ri`` field. The
        value is coerced to ``int`` so callers may pass NumPy
        scalars without ceremony.
    true_rank
        The channel-side ground-truth rank for this slot. Forwarded
        from ``UEContext.rank`` by the Sprint 9.2 runner refactor.
        Equal to ``ue_rank`` in the channel YAML.
    max_rank
        Hardware ceiling: the cell's antenna configuration sets this
        from ``min(num_ut_ant, num_bs_ant)``. The scheduled rank can
        never exceed this regardless of policy.
    policy
        One of :data:`POLICY_TRUST`, :data:`POLICY_CLIP_TO_TRUE`,
        :data:`POLICY_IGNORE_REPORT`. Defaults to
        :data:`POLICY_TRUST` -- the paper's modeled threat surface.

    Returns
    -------
    int
        The scheduled transmission rank ``R_sched``, clipped to
        ``[1, max_rank]`` after the policy is applied. ``R_sched``
        is always at least 1 because a zero-rank transmission is
        not a meaningful scheduler output (no PRBs would be
        allocated regardless).

    Raises
    ------
    ValueError
        If ``policy`` is not one of the three named constants, or
        if ``max_rank < 1`` (a max-rank of zero is degenerate and
        the runner cannot recover from it).

    Notes
    -----
    The function is intentionally pure: no state, no side effects,
    no RNG. Two paired-experiment legs that share the same
    ``(reported_ri, true_rank, max_rank, policy)`` tuple receive
    identical scheduled ranks. Composing this with the
    paired-bootstrap CI on directional RUE-waste is therefore
    legitimate; the only stochasticity left in the slot's RNG
    trajectory comes from the HARQ Bernoulli draw and the channel
    SINR source.
    """
    # Coerce early so downstream comparisons see real ints. Calling
    # ``int()`` on a NumPy scalar returns a Python int, which is what
    # the rest of the harness expects.
    reported_ri = int(reported_ri)
    true_rank = int(true_rank)
    max_rank = int(max_rank)

    if max_rank < 1:
        raise ValueError(
            f"select_transmission_rank: max_rank must be >= 1; got "
            f"{max_rank}. A max-rank of zero is degenerate."
        )

    if policy == POLICY_TRUST:
        # Trust the attacker. Clip both ends so a malicious
        # ``ri_attacked = 0`` or ``ri_attacked = 99`` does not crash
        # downstream codebook lookups.
        candidate = max(1, min(max_rank, reported_ri))
    elif policy == POLICY_CLIP_TO_TRUE:
        # Counterfactual: cap at the channel's true rank.
        candidate = max(1, min(max_rank, min(reported_ri, true_rank)))
    elif policy == POLICY_IGNORE_REPORT:
        # Regression contract: reproduce v1.1's runner exactly.
        # The v1.1 runner threaded ``rank=int(rank)`` -- the channel
        # ground-truth rank -- into ``controller.select_mcs(...)``.
        candidate = max(1, min(max_rank, true_rank))
    else:
        raise ValueError(
            f"select_transmission_rank: unknown policy {policy!r}. "
            f"Valid policies are {VALID_POLICIES}."
        )

    return int(candidate)
