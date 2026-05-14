"""Phase 2 Sprint 2 -- link-adaptation baselines acceptance gate.

Exercises the three Sprint 2 controllers against the three
acceptance criteria from ``DEVELOPMENT.md``:

(a) MCS converges given a constant SINR feed.
(b) OLLA's offset trajectory satisfies the
    ``Delta_up / Delta_down = (1 - tau) / tau`` invariant
    (Sampath-Wei-Sehgal 1997, paper Sec. II).
(c) SALAD's ``bler_target_probe`` triggers as expected when the
    bias-score conditions favor probing.

The Sionna SYS and the vendored SALAD source tree are heavy
dependencies that are not present on a CPU-only sandbox. Tests are
gated via ``importlib.util.find_spec`` (cheap) and
``pytest.importorskip`` (the actual import) so the suite can be
collected and run on either a fully-provisioned dev host or a
minimal CI runner. We mirror the lazy-probe idiom established in
``test_channels.py``: ``find_spec`` at module collection, the
expensive import inside the test bodies / fixtures.

We deliberately do not mock SALAD or Sionna here. Sprint 2's gate
is to confirm that the three real adapters expose the same
``select_mcs`` contract and behave correctly against the upstream
implementations -- mocks would defeat that purpose.
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from link_adaptation.bler_curves import SaladSigmoidParams


# ---------------------------------------------------------------------------
# Lazy probe helpers
# ---------------------------------------------------------------------------


def _has_module(name: str) -> bool:
    """Return True if ``name`` is findable without executing its code."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAVE_TORCH = _has_module("torch")
_HAVE_SIONNA_PHY = _HAVE_TORCH and _has_module("sionna.phy")
_HAVE_SIONNA_SYS = _HAVE_TORCH and _has_module("sionna.sys")


def _have_salad() -> bool:
    """Return True iff the vendored SALAD tree is initialized.

    We probe by checking for the canonical algos/salad.py file,
    which is cheap and side-effect-free. Importing SALAD eagerly at
    collection time would force a numpy/scipy load on hosts that
    explicitly skip those tests.
    """
    try:
        from ctl._third_party import salad_root
    except Exception:
        return False
    return (salad_root() / "algos" / "salad.py").is_file()


_HAVE_SALAD = _have_salad()


pytestmark_sys = pytest.mark.skipif(
    not _HAVE_SIONNA_SYS,
    reason="torch/sionna.sys not installed (find_spec returned None)",
)
pytestmark_salad = pytest.mark.skipif(
    not _HAVE_SALAD,
    reason="third_party/salad/ not initialized",
)


# ---------------------------------------------------------------------------
# Module fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def salad_pdsch_table1_cbs2000() -> SaladSigmoidParams:
    """SALAD sigmoid params for the canonical PDSCH/table=1/CBS=2000 fit.

    Same fixture as ``test_bler_curves.py`` to keep Sprint 0 and
    Sprint 2 reasoning about the same canonical configuration.
    """
    if not _HAVE_SALAD:
        pytest.skip("third_party/salad/ not initialized")
    from link_adaptation import bler_curves as bc

    return bc.get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)


# ---------------------------------------------------------------------------
# (a) MCS convergence under constant SINR
# ---------------------------------------------------------------------------


@pytestmark_sys
def test_illa_constant_sinr_yields_constant_mcs() -> None:
    """ILLA is open-loop: identical SINR -> identical MCS every call.

    This is the cheapest of the three convergence checks; ILLA has
    no internal state to converge from, so the steady state is the
    very first call. Failing this means the SINR coercion in the
    facade is non-deterministic.
    """
    pytest.importorskip("torch")
    pytest.importorskip("sionna.sys")

    from link_adaptation.inner_loop import ILLALinkAdapter

    illa = ILLALinkAdapter(bler_target=0.1)
    mcs_first = int(
        illa.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=15.0,
            harq_feedback=-1,
        ).item()
    )
    mcs_repeats = [
        int(
            illa.select_mcs(
                num_allocated_re=100,
                sinr_eff_db_reported=15.0,
                harq_feedback=-1,
            ).item()
        )
        for _ in range(10)
    ]
    assert all(
        m == mcs_first for m in mcs_repeats
    ), f"ILLA must be deterministic on a fixed SINR; got first={mcs_first}, repeats={mcs_repeats}"


@pytestmark_sys
def test_olla_constant_sinr_settles_at_an_mcs_band() -> None:
    """OLLA on a constant SINR + steady-state HARQ converges to a small
    MCS band.

    Why the deterministic pattern matters
    -------------------------------------
    Feeding *random* Bernoulli HARQ at ``p(NACK)=tau`` would make the
    offset trajectory a random walk: the offset's variance grows with
    the run length even when the underlying channel is constant. That
    is correct OLLA behavior (a stable controller can still random-
    walk under random feedback), but it is not the convergence
    property the test needs to assert.

    Instead we feed a deterministic pattern at the steady-state
    ratio: ``9 ACKs followed by 1 NACK``, repeated. Per cycle the
    offset changes by ``-9 * delta_down + delta_up = 0`` exactly, so
    after a few warm-up cycles the offset returns to its starting
    value every 10 slots and the MCS sits in a tight band whose
    width is bounded by one cycle's intra-cycle offset excursion
    (1 dB at ``delta_up=1.0``, ``tau=0.1``).

    Acceptance criterion
    --------------------
    Over the last 50 slots (= 5 cycles), the MCS must lie within a
    2-MCS band. The expected band is 1 MCS for the typical case;
    we allow 2 because Sionna's ILLA quantizes the operating SINR
    to integer MCS indices and the 1-dB intra-cycle excursion can
    occasionally straddle two adjacent MCS boundaries simultaneously
    when the steady-state SINR sits near a boundary itself.
    """
    pytest.importorskip("torch")
    pytest.importorskip("sionna.sys")

    from link_adaptation import ACK, NACK
    from link_adaptation.olla import OLLALinkAdapter

    olla = OLLALinkAdapter(bler_target=0.1, delta_up=1.0)
    # 20 cycles of (9 ACKs + 1 NACK) = 200 slots.
    cycle = [ACK] * 9 + [NACK]
    harq_seq = cycle * 20

    mcs_history: list[int] = []
    for h in harq_seq:
        mcs = olla.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=15.0,
            harq_feedback=int(h),
        )
        mcs_history.append(int(mcs.item()))

    # Discard the first 15 cycles as warm-up; assert the band on
    # the last 5 cycles only.
    tail = mcs_history[-50:]
    span = max(tail) - min(tail)
    assert span <= 2, (
        f"OLLA on constant SINR + deterministic steady-state HARQ "
        f"should settle to a 2-MCS band; tail span = {span} "
        f"(tail = {tail})."
    )


@pytestmark_sys
@pytestmark_salad
def test_salad_constant_acks_drives_sinr_estimate_upwards(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """SALAD's student SINR estimator should rise under constant ACKs.

    With ACKs only, the BCE-loss derivative is non-positive, which
    SALAD's gradient-descent update converts into a positive SINR
    increment (see ``StudentSINREstimator._get_d_bce_d_sinr``). Over
    a few dozen ACK-only slots the estimate should rise meaningfully
    above its initial value -- this is the SALAD analogue of OLLA's
    convergence test.
    """
    pytest.importorskip("torch")

    from link_adaptation.salad import SALADLinkAdapter

    adapter = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=5.0,
        seed=0,
    )

    sinr_init = adapter.sinr_estimate_db
    n_slots = 50

    # Run the first slot with no HARQ feedback (the very first call
    # has no prior MCS to ack), then drive ACKs.
    adapter.select_mcs(
        num_allocated_re=100,
        sinr_eff_db_reported=5.0,
        harq_feedback=-1,
    )
    for _ in range(n_slots):
        adapter.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=5.0,
            harq_feedback=1,  # ACK
        )

    sinr_final = adapter.sinr_estimate_db
    assert sinr_final > sinr_init + 1.0, (
        f"SALAD's student SINR should rise under constant ACKs; "
        f"sinr_init={sinr_init:.2f} dB, sinr_final={sinr_final:.2f} dB."
    )
    # And the cumulative ACK counter must equal what we fed in.
    assert adapter.n_acks_seen == n_slots
    assert adapter.n_nacks_seen == 0


# ---------------------------------------------------------------------------
# (b) OLLA Delta_up / Delta_down = (1 - tau) / tau
# ---------------------------------------------------------------------------


@pytestmark_sys
@pytest.mark.parametrize("bler_target", [0.01, 0.1, 0.25, 0.5])
def test_sionna_olla_delta_ratio_matches_invariant(bler_target: float) -> None:
    """Sionna's OLLA must satisfy delta_up/delta_down = (1-tau)/tau."""
    pytest.importorskip("torch")
    pytest.importorskip("sionna.sys")

    from link_adaptation.olla import OLLALinkAdapter

    delta_up = 1.0
    olla = OLLALinkAdapter(bler_target=bler_target, delta_up=delta_up)
    expected_ratio = (1 - bler_target) / bler_target
    actual_ratio = olla.delta_up / olla.delta_down
    np.testing.assert_allclose(
        actual_ratio,
        expected_ratio,
        rtol=1e-6,
        err_msg=(
            f"OLLA(tau={bler_target}): expected delta_up/delta_down="
            f"{expected_ratio:.6f}, got {actual_ratio:.6f}"
        ),
    )


@pytestmark_sys
def test_sionna_olla_offset_trajectory_n_acks_only() -> None:
    """N consecutive ACKs drive the offset by exactly N * delta_down.

    The exact arithmetic test for paper Eq. 2 in the ACK direction.
    Stopped at offset_min (-20 dB) per Sionna's clamp; we choose N
    small enough to stay well above the floor.
    """
    import torch

    pytest.importorskip("torch")
    pytest.importorskip("sionna.sys")

    from link_adaptation import ACK
    from link_adaptation.olla import OLLALinkAdapter

    olla = OLLALinkAdapter(bler_target=0.1, delta_up=1.0)
    n_acks = 5

    initial_offset = float(olla.offset.flatten()[0])
    for _ in range(n_acks):
        olla.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=15.0,
            harq_feedback=ACK,
        )
    final_offset = float(olla.offset.flatten()[0])

    expected_change = -n_acks * olla.delta_down
    actual_change = final_offset - initial_offset
    torch.testing.assert_close(
        torch.tensor(actual_change),
        torch.tensor(expected_change),
        rtol=1e-5,
        atol=1e-6,
        msg=lambda raw: (
            f"OLLA offset trajectory mismatch on {n_acks} ACKs: "
            f"expected {expected_change:.6f} dB, got {actual_change:.6f} dB. "
            f"{raw}"
        ),
    )


@pytestmark_sys
def test_sionna_olla_offset_trajectory_n_nacks_only() -> None:
    """N consecutive NACKs drive the offset by exactly N * delta_up.

    The exact arithmetic test for paper Eq. 2 in the NACK direction.
    """
    import torch

    pytest.importorskip("torch")
    pytest.importorskip("sionna.sys")

    from link_adaptation import NACK
    from link_adaptation.olla import OLLALinkAdapter

    olla = OLLALinkAdapter(bler_target=0.1, delta_up=1.0)
    n_nacks = 5

    initial_offset = float(olla.offset.flatten()[0])
    for _ in range(n_nacks):
        olla.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=15.0,
            harq_feedback=NACK,
        )
    final_offset = float(olla.offset.flatten()[0])

    expected_change = n_nacks * olla.delta_up
    actual_change = final_offset - initial_offset
    torch.testing.assert_close(
        torch.tensor(actual_change),
        torch.tensor(expected_change),
        rtol=1e-5,
        atol=1e-6,
        msg=lambda raw: (
            f"OLLA offset trajectory mismatch on {n_nacks} NACKs: "
            f"expected {expected_change:.6f} dB, got {actual_change:.6f} dB. "
            f"{raw}"
        ),
    )


@pytestmark_salad
@pytest.mark.parametrize("bler_target", [0.01, 0.1, 0.25, 0.5])
def test_salad_olla_delta_ratio_matches_invariant(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
    bler_target: float,
) -> None:
    """Cross-check: SALAD's own OLLA must satisfy the same invariant.

    Independent of Sionna SYS -- if both implementations of OLLA
    agree on the (1 - tau) / tau relation, the Sprint 2 invariant
    test is cross-validated rather than tautological.
    """
    from link_adaptation.salad import SALADOLLAAdapter

    delta_nack = 1.0
    olla = SALADOLLAAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=bler_target,
        delta_nack=delta_nack,
    )
    expected_ratio = (1 - bler_target) / bler_target
    actual_ratio = olla.delta_nack / olla.delta_ack
    np.testing.assert_allclose(
        actual_ratio,
        expected_ratio,
        rtol=1e-6,
        err_msg=(
            f"SALAD-OLLA(tau={bler_target}): expected delta_nack/delta_ack="
            f"{expected_ratio:.6f}, got {actual_ratio:.6f}"
        ),
    )


# ---------------------------------------------------------------------------
# (c) SALAD bler_target_probe trigger
# ---------------------------------------------------------------------------


@pytestmark_salad
def test_salad_probing_fires_when_bias_score_favors_it(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SALAD must probe when the bias score exceeds rho_calibration.

    Strategy:

    * Force ``np.random.rand()`` to return ``0.0`` so the
      ``np.random.rand() < prob_probe`` clause inside SALAD's
      :meth:`_mcs_selection` is always True.
    * Drive ``score_window`` slots of consecutive ACKs (is_nack=0)
      while SALAD's BLER estimate is positive. The bias score
      ``mean(bler_est - is_nack_hist)`` is then positive, and the
      bias-score ratio exceeds SALAD's default ``rho_calibration``
      of ``0.25``.
    * Assert that ``is_probe_history`` contains at least one ``1``
      after the run.

    The first slot has no prior MCS, so we run it without HARQ.
    Subsequent slots feed ACKs (``harq_feedback=1`` -> ``is_nack=0``).
    """
    import numpy.random as np_random

    import link_adaptation.salad as salad_mod  # for monkeypatching np
    from link_adaptation.salad import SALADLinkAdapter

    # Monkeypatch np.random.rand inside the module that imported it
    # via SALAD's source tree. SALAD calls np.random.rand() at the
    # module-global level, so we patch numpy.random itself.

    monkeypatch.setattr(np_random, "rand", lambda *a, **kw: 0.0)
    # Also patch numpy.random.rand as imported by salad.py for
    # belt-and-braces -- ``salad_mod`` does not import np.random
    # directly, but its dependency tree does.
    assert salad_mod is not None  # appease the unused-import linter

    adapter = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=5.0,
        rho_calibration=0.25,
        prob_probe=0.15,
        score_window=15,
        bler_target_probe=0.95,
        seed=0,
    )

    # First slot: no prior MCS -> no HARQ.
    adapter.select_mcs(
        num_allocated_re=100,
        sinr_eff_db_reported=5.0,
        harq_feedback=-1,
    )
    # Drive enough ACKs to populate the bias-score window and have
    # the bias-score ratio cross rho_calibration.
    for _ in range(40):
        adapter.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=5.0,
            harq_feedback=1,  # ACK
        )

    probe_hist = adapter.is_probe_history
    assert sum(probe_hist) > 0, (
        "SALAD's probing should fire at least once given a bias-score "
        "ratio above rho_calibration and np.random.rand() pinned to 0; "
        f"probe_hist sum = {sum(probe_hist)}, "
        f"bias_score_ratio_hist tail = {adapter.bias_score_ratio_history[-5:]}"
    )


@pytestmark_salad
def test_salad_probing_skipped_when_bias_score_unfavorable(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SALAD must NOT probe when the bias score is below rho_calibration.

    Counterpart to the previous test: even with
    ``np.random.rand()`` pinned to 0, probing should not fire while
    the bias score is below ``rho_calibration``. We drive a sequence
    of NACKs (``is_nack=1``), which makes the bias score
    ``mean(bler_est - is_nack)`` negative -- well below the 0.25
    threshold.
    """
    import numpy.random as np_random

    from link_adaptation.salad import SALADLinkAdapter

    monkeypatch.setattr(np_random, "rand", lambda *a, **kw: 0.0)

    adapter = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=5.0,
        rho_calibration=0.25,
        prob_probe=0.15,
        score_window=15,
        bler_target_probe=0.95,
        seed=0,
    )

    adapter.select_mcs(
        num_allocated_re=100,
        sinr_eff_db_reported=5.0,
        harq_feedback=-1,
    )
    for _ in range(20):
        adapter.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=5.0,
            harq_feedback=0,  # NACK
        )

    probe_hist = adapter.is_probe_history
    assert sum(probe_hist) == 0, (
        "SALAD's probing should NOT fire under a negative bias score; "
        f"probe_hist sum = {sum(probe_hist)}, "
        f"bias_score_ratio_hist tail = {adapter.bias_score_ratio_history[-5:]}"
    )


# ---------------------------------------------------------------------------
# Cross-cutting protocol tests
# ---------------------------------------------------------------------------


@pytestmark_sys
def test_illa_olla_share_select_mcs_signature() -> None:
    """ILLA and OLLA expose the same ``select_mcs`` signature.

    Sprint 5's harness will call adapters through the ``LinkAdapter``
    Protocol; this test catches a regression where one adapter
    grew an incompatible keyword without the other.
    """
    pytest.importorskip("torch")
    pytest.importorskip("sionna.sys")

    import inspect

    from link_adaptation.inner_loop import ILLALinkAdapter
    from link_adaptation.olla import OLLALinkAdapter

    illa_sig = inspect.signature(ILLALinkAdapter.select_mcs)
    olla_sig = inspect.signature(OLLALinkAdapter.select_mcs)

    illa_params = list(illa_sig.parameters.keys())
    olla_params = list(olla_sig.parameters.keys())
    assert (
        illa_params == olla_params
    ), f"ILLA and OLLA select_mcs signatures diverged: ILLA={illa_params}, OLLA={olla_params}"


@pytestmark_salad
def test_salad_share_select_mcs_signature(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """SALAD's ``select_mcs`` signature must match the LinkAdapter Protocol.

    We compare against the Protocol's own signature rather than
    against ILLA/OLLA so this test still fires usefully on hosts
    that have SALAD vendored but do not have Sionna installed.
    """
    import inspect

    from link_adaptation import LinkAdapter
    from link_adaptation.salad import SALADLinkAdapter

    proto_sig = inspect.signature(LinkAdapter.select_mcs)
    salad_sig = inspect.signature(SALADLinkAdapter.select_mcs)

    proto_params = list(proto_sig.parameters.keys())
    salad_params = list(salad_sig.parameters.keys())
    assert salad_params == proto_params, (
        f"SALAD select_mcs signature diverged from LinkAdapter Protocol: "
        f"Proto={proto_params}, SALAD={salad_params}"
    )

    # And the adapter must satisfy the runtime-checkable Protocol.
    adapter = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        seed=0,
    )
    assert isinstance(adapter, LinkAdapter)


# ---------------------------------------------------------------------------
# HARQ inversion sanity checks
# ---------------------------------------------------------------------------


@pytestmark_salad
def test_salad_harq_inversion_counts_acks_and_nacks(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """SALAD adapter must invert Sionna's HARQ to SALAD's is_nack.

    Sionna's ACK=1 must become SALAD's is_nack=0; Sionna's NACK=0
    must become SALAD's is_nack=1; Sionna's MISSING_HARQ=-1 must be
    dropped entirely. This guards against the silent "ACK looks like
    NACK" bug that would otherwise corrupt every SALAD experiment.
    """
    from link_adaptation import ACK, MISSING_HARQ, NACK
    from link_adaptation.salad import SALADLinkAdapter

    adapter = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        seed=0,
    )

    # First call without HARQ; SALAD has no prior MCS.
    adapter.select_mcs(
        num_allocated_re=100,
        sinr_eff_db_reported=5.0,
        harq_feedback=MISSING_HARQ,
    )
    n_ack_calls = 7
    n_nack_calls = 3
    for _ in range(n_ack_calls):
        adapter.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=5.0,
            harq_feedback=ACK,
        )
    for _ in range(n_nack_calls):
        adapter.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=5.0,
            harq_feedback=NACK,
        )

    assert adapter.n_acks_seen == n_ack_calls
    assert adapter.n_nacks_seen == n_nack_calls


@pytestmark_salad
def test_salad_harq_inversion_rejects_invalid_value(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """An out-of-band HARQ value must raise ValueError, not silently coerce."""
    from link_adaptation.salad import SALADLinkAdapter

    adapter = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        seed=0,
    )

    with pytest.raises(ValueError, match="Sionna's HARQ convention"):
        adapter.select_mcs(
            num_allocated_re=100,
            sinr_eff_db_reported=5.0,
            harq_feedback=42,
        )


# ---------------------------------------------------------------------------
# Non-scheduled slot semantics
# ---------------------------------------------------------------------------


@pytestmark_sys
def test_illa_returns_fill_mcs_when_not_scheduled() -> None:
    """ILLA returns ``fill_mcs_value`` when ``num_allocated_re == 0``."""
    pytest.importorskip("torch")
    pytest.importorskip("sionna.sys")

    from link_adaptation.inner_loop import ILLALinkAdapter

    illa = ILLALinkAdapter(bler_target=0.1, fill_mcs_value=3)
    mcs = illa.select_mcs(
        num_allocated_re=0,
        sinr_eff_db_reported=15.0,
        harq_feedback=-1,
    )
    assert int(mcs.item()) == 3


@pytestmark_salad
def test_salad_does_not_advance_mcs_unackned_when_not_scheduled(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """SALAD's mcs_unackned list must not grow on non-scheduled slots.

    Otherwise SALAD's ``_check_input_consistency`` would later raise
    "len(is_nack) must not exceed len(self.mcs_unackned)" when an
    ACK arrives for a slot that was never scheduled in the first
    place.
    """
    from link_adaptation.salad import SALADLinkAdapter

    adapter = SALADLinkAdapter(sigmoid_params=salad_pdsch_table1_cbs2000, seed=0)
    initial_len = len(adapter._salad.mcs_unackned)

    for _ in range(5):
        adapter.select_mcs(
            num_allocated_re=0,  # not scheduled
            sinr_eff_db_reported=5.0,
            harq_feedback=-1,
        )

    assert len(adapter._salad.mcs_unackned) == initial_len


# ---------------------------------------------------------------------------
# Non-scheduled slot HARQ consumption (Sprint 9.7 Phase B)
#
# The two tests above guard the "non-scheduled slot carrying MISSING
# feedback" case. The offline runner's TDD pattern also produces a
# distinct case: the HARQ outcome of the LAST DL slot of every TDD
# period is delivered (via the runner's delta=1 carry,
# ``state.last_harq_feedback``) to the FIRST non-DL slot of the gap.
# That carried value is a *real* ACK/NACK, not MISSING. ``select_mcs``
# must consume it -- running only the feedback half of SALAD's update
# and popping the resolved ``mcs_unackned`` entry -- because the
# runner overwrites the carry with MISSING once that slot is stepped.
#
# Dropping it (the pre-Sprint-9.7 behaviour) left one ``mcs_unackned``
# entry unresolved per period; the FIFO grew without bound and
# ``SALAD._process_harq_feedback`` -- which pairs ``is_nack`` with
# ``mcs_unackned[:len(is_nack)]``, the OLDEST entries -- then attributed
# every later HARQ outcome to a progressively staler MCS, corrupting
# the student-SINR gradient and the bias-score history.
# ---------------------------------------------------------------------------


#: The offline runner's TDD slot pattern -- see
#: ``src/harness/offline_runner.py`` ``SchedulingConfig.tdd_pattern``.
#: 28 DL + 1 special + 11 UL, period 40. SALAD's adapter is only
#: invoked-with-effect on the "D" slots.
_TDD_PATTERN: tuple[str, ...] = ("D",) * 28 + ("S",) + ("U",) * 11


@pytestmark_salad
def test_salad_consumes_real_harq_on_non_scheduled_slot(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """A non-scheduled slot carrying a real ACK/NACK must resolve a
    pending ``mcs_unackned`` entry instead of dropping the feedback.

    Regression target: the pre-Sprint-9.7 ``select_mcs`` early-return
    discarded ``harq_feedback`` on every non-scheduled slot, so the
    HARQ outcome of the last DL slot of each TDD period was lost.
    """
    from link_adaptation.salad import SALADLinkAdapter

    adapter = SALADLinkAdapter(sigmoid_params=salad_pdsch_table1_cbs2000, seed=0)

    # Prime one scheduled slot: SALAD selects + queues one MCS.
    adapter.select_mcs(
        num_allocated_re=100,
        sinr_eff_db_reported=5.0,
        harq_feedback=-1,  # MISSING -- nothing in flight yet
    )
    assert len(adapter._salad.mcs_unackned) == 1
    assert adapter.n_acks_seen == 0

    # A non-scheduled slot carrying the real ACK for that transmission
    # (exactly what the runner's delta=1 carry delivers on the first
    # non-DL slot of a TDD gap). It must be consumed.
    adapter.select_mcs(
        num_allocated_re=0,  # not scheduled
        sinr_eff_db_reported=5.0,
        harq_feedback=1,  # ACK for the primed slot's transmission
    )
    assert (
        adapter.n_acks_seen == 1
    ), "A real ACK carried on a non-scheduled slot must be consumed, not dropped."
    # The pending entry is resolved and popped; no new MCS is appended
    # because nothing is transmitted on a non-scheduled slot.
    assert len(adapter._salad.mcs_unackned) == 0, (
        "Consuming the carried HARQ must pop the resolved mcs_unackned "
        "entry without appending a new one."
    )


@pytestmark_salad
def test_salad_mcs_unackned_bounded_under_tdd_pattern(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """Driven through the runner's real TDD pattern with a delta=1
    HARQ carry, SALAD's ``mcs_unackned`` FIFO must stay bounded at 1.

    This is the end-to-end regression test for the Sprint 9.7 Phase B
    feedback-pairing desync. Pre-fix the FIFO grew by one entry every
    40-slot period (reaching depth 5 over a 200-slot shard); post-fix
    it is resolved every slot and every DL transmission's HARQ outcome
    reaches SALAD exactly once.
    """
    from link_adaptation.salad import SALADLinkAdapter

    adapter = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        sinr_init_db=10.0,
        seed=17,
    )
    rng = np.random.default_rng(99)

    n_slots = 200  # one offline-runner shard == 5 TDD periods
    last_harq = -1
    fifo_depths: list[int] = []
    n_dl_slots = 0
    for t in range(n_slots):
        is_dl = _TDD_PATTERN[t % len(_TDD_PATTERN)] == "D"
        adapter.select_mcs(
            num_allocated_re=100 if is_dl else 0,
            sinr_eff_db_reported=15.0,
            harq_feedback=int(last_harq),
        )
        fifo_depths.append(len(adapter._salad.mcs_unackned))
        if is_dl:
            n_dl_slots += 1
            # The runner draws a Bernoulli HARQ outcome on DL slots and
            # carries it forward; non-DL slots carry MISSING (-1).
            last_harq = int(rng.random() > 0.1)
        else:
            last_harq = -1

    assert max(fifo_depths) == 1, (
        f"mcs_unackned must stay bounded at 1 under the TDD pattern; "
        f"observed max depth {max(fifo_depths)} (pre-fix this grew "
        f"unbounded, ~1 per TDD period)."
    )
    # Every DL transmission's HARQ outcome must reach SALAD exactly once.
    assert adapter.n_acks_seen + adapter.n_nacks_seen == n_dl_slots, (
        f"SALAD saw {adapter.n_acks_seen + adapter.n_nacks_seen} HARQ "
        f"outcomes but {n_dl_slots} DL slots were transmitted; the "
        f"per-period last-DL-slot outcome is being dropped."
    )
