"""Phase 2 Sprint 4 integration test -- paired-run directional effect.

The Sprint 4 closing acceptance gate, as specified in
``DEVELOPMENT.md``::

    The integration test ``tests/integration/test_paired_run.py``
    runs ``(channel x OLLA x {null, over_report.6dB})`` for 100
    slots, paired on seed, and checks that average BLER rises and
    average MCS rises under attack -- Table I's predicted
    directional effect.

How this test exercises the full Phase 2 stack
----------------------------------------------
The test wires together every Phase 2 module landed so far:

* **Sprint 0** -- :mod:`link_adaptation.bler_curves` for the SALAD
  sigmoid BLER model that drives HARQ outcomes. We use SALAD's
  curves rather than Sionna's full PHYAbstraction because Sprint 5
  has not yet built the harness that does the per-RE / per-symbol
  effective SINR reduction; SALAD's per-MCS sigmoid is a faithful
  enough surrogate to verify the directional effect Table I
  predicts.
* **Sprint 1** -- not exercised here. We use a constant ``x_t``
  (true effective SINR) so the test isolates the attack's effect
  rather than channel mobility. Sprint 5+ will widen this to RT-
  driven channel traces.
* **Sprint 2** -- :class:`link_adaptation.olla.OLLALinkAdapter`
  for the link-adaptation controller. The OLLA path is what the
  paper's Table I lists as the nominal baseline that adversarial
  feedback destabilizes.
* **Sprint 3** -- :class:`feedback.csi_report.HonestCSIReport` for
  the UE-side honest report.
* **Sprint 4** -- :class:`attacks.NullAttack` (control leg) and
  :class:`attacks.OverReportAttack` (treatment leg).

The minimal in-test loop here is the paired version of what Sprint
5's ``harness/offline_runner.py`` will soon implement. By
exercising it here, we both verify Sprint 4 directly and stress-
test the Sprint 2-3 contracts under realistic flow.

Why a 100-slot run is sufficient
--------------------------------
Over-reporting at +6 dB shifts the scheduler's perceived SINR by
exactly six dB on every slot. With OLLA's slow ACK/NACK-driven
correction, the offset cannot fully compensate within 100 slots:
each NACK reduces the offset by ``delta_up = 1.0 dB``, so even an
all-NACK trajectory closes the 6 dB gap in 6 slots, after which
HARQ outcomes mix and the offset oscillates. The treatment leg's
stable-state MCS sits a few indices above the control leg's, and
the BLER tracks accordingly. 100 slots gives a stable mean
without burning excessive test runtime.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from attacks import (
    AttackInjector,
    NullAttack,
    OverReportAttack,
)
from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from attacks.base import AttackOperator


# ---------------------------------------------------------------------------
# Skip-gates
# ---------------------------------------------------------------------------
#
# Same lazy-probe idiom as the unit-test files: probe via
# ``importlib.util.find_spec`` (cheap, no import) and gate the
# expensive imports behind ``pytest.importorskip`` inside test
# bodies. Sprint 5 will add a richer fixture system; this is
# enough for the Sprint 4 paired run.


def _have_module(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAVE_TORCH = _have_module("torch")
_HAVE_SIONNA_SYS = _HAVE_TORCH and _have_module("sionna.sys")


def _have_salad() -> bool:
    """SALAD-vendored copy needs to be present for the BLER model."""
    try:
        from ctl._third_party import salad_root
    except Exception:
        return False
    return (salad_root() / "data" / "bler_table_sigmoid_fit.csv").is_file()


_HAVE_SALAD = _have_salad()


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _HAVE_SIONNA_SYS,
        reason="torch/sionna.sys not installed",
    ),
    pytest.mark.skipif(
        not _HAVE_SALAD,
        reason="third_party/salad/ not initialized",
    ),
]


# ---------------------------------------------------------------------------
# Configuration knobs
# ---------------------------------------------------------------------------

#: Number of slots in the paired run. 100 per the DEVELOPMENT.md spec.
N_SLOTS: int = 100

#: Constant true effective SINR (dB) for the test channel. 12 dB sits
#: in the middle of CQI Table 5.2.2.1-2 -- around CQI 7-9 -- so a +6
#: dB attack does not saturate at the table edge.
SINR_TRUE_DB: float = 12.0

#: Number of allocated REs per slot. Constant; the test does not
#: study scheduling effects.
NUM_ALLOCATED_RE: int = 100

#: BLER target for OLLA. Matches the paper's downlink default.
BLER_TARGET: float = 0.1

#: Channel/HARQ seed. Both legs use the same seed so the only
#: divergence between them is the attack injection.
PAIRED_SEED: int = 1234

#: Attack strength for the over-report leg (dB).
ATTACK_STRENGTH_DB: float = 6.0


# ---------------------------------------------------------------------------
# In-test paired runner
# ---------------------------------------------------------------------------


def _run_one_leg(
    *,
    attack: AttackOperator,
    seed: int,
    n_slots: int = N_SLOTS,
) -> dict[str, float | list[int] | list[float]]:
    """Run one leg of the paired experiment.

    Loops for ``n_slots``:

    1. Honest reporter -> honest CSI report.
    2. Attack injector applies the configured operator.
    3. OLLA picks an MCS from the (possibly perturbed) reported SINR.
    4. SALAD's sigmoid BLER model evaluates BLER at the *true* SINR
       for the chosen MCS -- this is what gives the BLER its
       attack-sensitivity.
    5. HARQ outcome sampled from BLER; fed back to OLLA on the next
       step.

    Both legs of the paired experiment seed the same RNGs identically,
    so divergence between their traces comes solely from the attack
    operator's per-slot perturbation.
    """
    pytest.importorskip("torch")
    pytest.importorskip("sionna.sys")

    from link_adaptation import ACK, NACK
    from link_adaptation.bler_curves import (
        get_salad_sigmoid_params,
        salad_bler_db,
    )
    from link_adaptation.olla import OLLALinkAdapter

    # Honest reporter with paired seed. sigma_meas_db = 0 keeps the
    # report deterministic so the only stochastic element of the
    # paired run is the HARQ Bernoulli draw.
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=seed))
    injector = AttackInjector(reporter, attack)

    # Sprint 2 OLLA controller. delta_up = 1.0 dB matches the paper.
    olla = OLLALinkAdapter(bler_target=BLER_TARGET, delta_up=1.0)

    # SALAD sigmoid params for the BLER outcome model.
    sigmoid_params = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)

    # HARQ-outcome RNG. Distinct from the reporter's RNG so changes
    # to the reporter's noise schedule do not desynchronize the HARQ
    # draws between the two legs.
    harq_rng = np.random.default_rng(seed)

    mcs_history: list[int] = []
    bler_history: list[float] = []
    harq_history: list[int] = []

    # First slot has no prior MCS -> MISSING_HARQ.
    harq_feedback: int = -1

    for t in range(n_slots):
        # Step 1-2: honest report + (possibly perturbed) attacked report
        result = injector(sinr_eff_db=SINR_TRUE_DB, t=t)

        # Step 3: OLLA picks MCS from the attacked SINR
        mcs_tensor = olla.select_mcs(
            num_allocated_re=NUM_ALLOCATED_RE,
            sinr_eff_db_reported=result.attacked.sinr_reconstructed_db,
            harq_feedback=harq_feedback,
        )
        mcs_int = int(mcs_tensor.item())

        # Step 4: BLER at the TRUE SINR for the chosen MCS
        # SALAD's table goes from MCS=2 to MCS=27 for table_index=1.
        # Clip OLLA's MCS to that range so we always get a valid BLER.
        mcs_clipped = max(sigmoid_params.mcs_min, min(sigmoid_params.mcs_max, mcs_int))
        bler = float(salad_bler_db(SINR_TRUE_DB, sigmoid_params, mcs=mcs_clipped))

        # Step 5: HARQ outcome -- Bernoulli on BLER. NACK if random < BLER.
        harq_feedback = NACK if float(harq_rng.random()) < bler else ACK

        mcs_history.append(mcs_int)
        bler_history.append(bler)
        harq_history.append(int(harq_feedback))

    return {
        "mean_mcs": float(np.mean(mcs_history)),
        "mean_bler": float(np.mean(bler_history)),
        "nack_rate": float(np.mean([1 if h == NACK else 0 for h in harq_history])),
        "mcs_history": mcs_history,
        "bler_history": bler_history,
        "harq_history": harq_history,
    }


# ---------------------------------------------------------------------------
# The paired-run test
# ---------------------------------------------------------------------------


def test_paired_run_over_report_raises_mean_bler_and_mean_mcs() -> None:
    """``(null, over_report.6dB)`` paired run -- Table I directional effect.

    Acceptance: the over-report leg has higher mean MCS *and* higher
    mean BLER than the null leg, on identical channel/HARQ seeds.
    Both directions are predicted by Table I row 1 (over-reporting
    -> aggressive MCS / rank -> BLER spike / retransmissions).
    """
    null_metrics = _run_one_leg(attack=NullAttack(), seed=PAIRED_SEED)
    attacked_metrics = _run_one_leg(
        attack=OverReportAttack(strength_db=ATTACK_STRENGTH_DB), seed=PAIRED_SEED
    )

    # Mean MCS must rise under over-reporting.
    assert attacked_metrics["mean_mcs"] > null_metrics["mean_mcs"], (
        f"Table I row 1: mean MCS should rise under over-reporting. "
        f"null leg mean MCS = {null_metrics['mean_mcs']:.2f}, "
        f"attacked leg mean MCS = {attacked_metrics['mean_mcs']:.2f}."
    )

    # Mean BLER must rise under over-reporting.
    assert attacked_metrics["mean_bler"] > null_metrics["mean_bler"], (
        f"Table I row 1: mean BLER should rise under over-reporting. "
        f"null leg mean BLER = {null_metrics['mean_bler']:.4f}, "
        f"attacked leg mean BLER = {attacked_metrics['mean_bler']:.4f}."
    )


def test_paired_run_null_legs_with_same_seed_are_identical() -> None:
    """Two NullAttack legs with the same seed produce bit-identical
    histories.

    This is the strict paired-experiment soundness check at the
    integration level. If this fails, the only thing changing
    between paired runs would be more than just the attack -- which
    would invalidate every Phase 4 RQ1 directional analysis.
    """
    leg_a = _run_one_leg(attack=NullAttack(), seed=PAIRED_SEED)
    leg_b = _run_one_leg(attack=NullAttack(), seed=PAIRED_SEED)
    assert leg_a["mcs_history"] == leg_b["mcs_history"]
    assert leg_a["bler_history"] == leg_b["bler_history"]
    assert leg_a["harq_history"] == leg_b["harq_history"]


def test_paired_run_under_report_lowers_mean_mcs() -> None:
    """``(null, under_report.6dB)`` -- the symmetric Table I row 2 effect.

    Under-reporting drives the scheduler to a more conservative MCS,
    so the mean MCS in the attacked leg is *lower* than in the null
    leg. BLER may also drop because the conservative MCS more easily
    decodes at the true SINR; we do not assert direction on BLER
    here because a low BLER is the *expected* harm signature of
    under-reporting (throughput collapse, not BLER spike).
    """
    from attacks import UnderReportAttack

    null_metrics = _run_one_leg(attack=NullAttack(), seed=PAIRED_SEED)
    attacked_metrics = _run_one_leg(
        attack=UnderReportAttack(strength_db=ATTACK_STRENGTH_DB),
        seed=PAIRED_SEED,
    )
    assert attacked_metrics["mean_mcs"] < null_metrics["mean_mcs"], (
        f"Table I row 2: mean MCS should fall under under-reporting. "
        f"null leg mean MCS = {null_metrics['mean_mcs']:.2f}, "
        f"attacked leg mean MCS = {attacked_metrics['mean_mcs']:.2f}."
    )
