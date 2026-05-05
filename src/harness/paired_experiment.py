"""Paired-experiment harness (Phase 2 Sprint 5).

Implements :func:`run_paired`, which runs the same channel/seed
twice -- once with :class:`attacks.NullAttack` (the control leg) and
once with the configured attack operator (the treatment leg) -- and
returns the two :class:`harness.offline_runner.OfflineRunResult`
objects side by side.

The paired methodology is the experimental primitive RQ1 needs and
the soundness check the Sprint 5 smoke test asserts: two NullAttack
legs with the same seed must produce **bit-identical** traces, and a
NullAttack vs. attack pair must differ only in the attack-conditioned
columns.

Why a separate module
---------------------
The runner already supports paired execution by accepting the same
``seed`` twice; this module exists to (a) hide the bookkeeping of
constructing two independent reporter / controller / SINR-source
instances per leg, and (b) provide a single function the smoke test
can call without duplicating the leg-construction logic. Phase 9's
SRK paired runner will mirror this contract one-to-one.

References
----------
* ``DEVELOPMENT.md`` Sprint 5 -- paired-run soundness as a Sprint 5
  acceptance criterion.
* ``docs/metrics.md`` Sec. 4.1 -- paired throughput / RUE delta as
  the standard reporting form.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from harness.offline_runner import (
    OfflineRunResult,
    SchedulingConfig,
    SinrSource,
    UrllcPacketSchedule,
    run_offline,
)

if TYPE_CHECKING:  # pragma: no cover
    from attacks.base import AttackOperator
    from feedback.csi_report import HonestCSIReport
    from link_adaptation import LinkAdapter

__all__ = [
    "PairedRunResult",
    "run_paired",
]


@dataclass(frozen=True)
class PairedRunResult:
    """Output of :func:`run_paired` -- the two legs of a paired run.

    Attributes
    ----------
    null_leg
        Result of the NullAttack control leg.
    test_leg
        Result of the treatment leg (configured attack operator).
    seed
        Run seed shared by both legs. Repeated here for convenience
        (also present in each leg's ``metadata``).
    """

    null_leg: OfflineRunResult
    test_leg: OfflineRunResult
    seed: int


def run_paired(
    *,
    n_slots: int,
    sinr_source_factory: Callable[[], SinrSource],
    reporter_factory: Callable[[], HonestCSIReport],
    attack_factory: Callable[[], AttackOperator],
    controller_factory: Callable[[], LinkAdapter],
    sigmoid_params: Any,
    sched_cfg: SchedulingConfig,
    urllc_schedule: UrllcPacketSchedule,
    seed: int,
    channel_id: int,
    baseline_id: int,
    null_attack_label_id: int,
    test_attack_label_id: int,
    extra_metadata: dict[str, Any] | None = None,
) -> PairedRunResult:
    """Run a NullAttack control leg and a configured-attack test leg.

    Each leg gets a freshly constructed SINR source, reporter,
    attack operator, and controller via the four ``*_factory``
    callables. Factories rather than instances because every leg
    must own its own RNG / mutable state -- the test leg should
    not inherit the offset trajectory from the control leg.

    Parameters
    ----------
    n_slots
        Number of slots per leg.
    sinr_source_factory, reporter_factory, attack_factory,
    controller_factory
        Zero-arg callables that construct fresh leg-private
        instances. The runner pins the SINR source's RNG to ``seed``
        before stepping; do not pin it inside the factory.
    sigmoid_params, sched_cfg, urllc_schedule
        Forwarded to both legs verbatim. These objects are immutable
        in Sprint 5, so sharing them is safe.
    seed
        Shared seed. Both legs reset every RNG to this value before
        slot 0, so they trace identical RNG sequences.
    channel_id, baseline_id
        Forwarded to both legs.
    null_attack_label_id
        Attack-label-registry ID for the control leg. Almost always
        ``0`` (``"null"``).
    test_attack_label_id
        Attack-label-registry ID for the treatment leg.
    extra_metadata
        Free-form metadata appended to both legs' ``metadata`` dicts.

    Returns
    -------
    PairedRunResult
        Both legs in one bundle.

    Notes
    -----
    The function does **not** assert that ``attack_factory()``
    produces a non-NullAttack operator -- ``run_paired`` with
    ``attack_factory=NullAttack`` is the soundness-check pattern
    the smoke test uses to verify two control legs are
    bit-identical.
    """
    # Local import to avoid attacks->harness->attacks circular at
    # module-load time on hosts without the full stack installed.
    from attacks.null import NullAttack

    extra_md_null: dict[str, Any] = {"leg": "null"}
    extra_md_test: dict[str, Any] = {"leg": "test"}
    if extra_metadata:
        extra_md_null.update(extra_metadata)
        extra_md_test.update(extra_metadata)

    null_leg = run_offline(
        n_slots=int(n_slots),
        sinr_source=sinr_source_factory(),
        reporter=reporter_factory(),
        attack=NullAttack(),
        controller=controller_factory(),
        sigmoid_params=sigmoid_params,
        sched_cfg=sched_cfg,
        urllc_schedule=urllc_schedule,
        seed=int(seed),
        channel_id=int(channel_id),
        baseline_id=int(baseline_id),
        attack_label_id=int(null_attack_label_id),
        extra_metadata=extra_md_null,
    )

    test_leg = run_offline(
        n_slots=int(n_slots),
        sinr_source=sinr_source_factory(),
        reporter=reporter_factory(),
        attack=attack_factory(),
        controller=controller_factory(),
        sigmoid_params=sigmoid_params,
        sched_cfg=sched_cfg,
        urllc_schedule=urllc_schedule,
        seed=int(seed),
        channel_id=int(channel_id),
        baseline_id=int(baseline_id),
        attack_label_id=int(test_attack_label_id),
        extra_metadata=extra_md_test,
    )

    return PairedRunResult(null_leg=null_leg, test_leg=test_leg, seed=int(seed))
