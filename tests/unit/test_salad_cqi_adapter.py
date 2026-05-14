"""Phase 3 Sprint 2 -- SALAD-CQI baseline adapter unit gate.

Exercises :class:`link_adaptation.salad.SALADCQILinkAdapter` against
the three Sprint 2 acceptance criteria from ``DEVELOPMENT.md``:

(a) Under no CSI report (``sinr_eff_db_reported = None`` on every
    call), the CQI adapter is bit-equivalent to vanilla
    :class:`SALADLinkAdapter`. This is the "graceful degradation"
    contract -- if the harness disables CSI reporting (e.g. between
    CSI-RS periods), SALAD-CQI must collapse to vanilla SALAD's
    HARQ-only behavior rather than apply a stale offset.

(b) Under a constant-offset honest report, the adapter's effective
    SINR estimate is exactly ``gamma_rep + gamma_tilde`` at every
    step. This is the structural CQI invariant from Wiesmayr et al.
    2025, Sec. III-A Remark, and the empirical anchor for the
    paper's three-way OLLA / SALAD / SALAD-CQI comparison.

(c) The adapter exposes the same ``last_mcs`` / ``sinr_estimate_db``
    properties the trace recorder needs. The harness's
    ``_safe_salad_estimate`` helper reads these by name; if the CQI
    variant silently renames or drops them the integration test
    would still parse but the trace's ``salad_sinr_estimate_db``
    column would be wrong.

Why bit-equivalence in (a) is reachable
---------------------------------------
Both adapters pin the global numpy RNG via ``np.random.seed(seed)``
inside their constructors. SALAD's ``_mcs_selection`` consumes one
RNG draw per scheduled call (the probing decision). Constructing
two adapters with the same seed and running them sequentially -- not
interleaved -- gives both adapters access to the same RNG sequence
because each construction re-pins the global RNG to ``seed`` before
the run starts. With ``offset_db == 0.0`` (the all-``None`` case)
SALADCQILinkAdapter.select_mcs avoids touching ``self._student.sinr``
entirely, so the SALAD update path runs on identical state to vanilla
and produces identical MCS picks.

Skip-gating mirrors ``test_link_adaptation.py``: the heavy SALAD
dependency is gated via ``ctl._third_party.salad_root`` so the suite
collects on a CPU-only sandbox without the vendored submodule.
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from link_adaptation.bler_curves import SaladSigmoidParams


# ---------------------------------------------------------------------------
# Lazy probe helpers (mirrors test_link_adaptation.py)
# ---------------------------------------------------------------------------


def _has_module(name: str) -> bool:
    """Return True if ``name`` is findable without executing its code."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAVE_TORCH = _has_module("torch")


def _have_salad() -> bool:
    """Return True iff the vendored SALAD tree is initialized."""
    try:
        from ctl._third_party import salad_root
    except Exception:
        return False
    return (salad_root() / "algos" / "salad.py").is_file()


_HAVE_SALAD = _have_salad()


pytestmark = pytest.mark.skipif(
    not (_HAVE_TORCH and _HAVE_SALAD),
    reason="torch or third_party/salad/ not available",
)


# ---------------------------------------------------------------------------
# Module fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def salad_pdsch_table1_cbs2000() -> SaladSigmoidParams:
    """SALAD sigmoid params for the canonical PDSCH/table=1/CBS=2000 fit.

    Mirrors the fixture name used by ``test_link_adaptation.py`` and
    ``test_bler_curves.py`` so Sprint 2's CQI gate reasons about the
    same canonical configuration as the vanilla SALAD adapter gate.
    """
    if not _HAVE_SALAD:
        pytest.skip("third_party/salad/ not initialized")
    from link_adaptation import bler_curves as bc

    return bc.get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)


# ---------------------------------------------------------------------------
# Construction parameters shared across tests
# ---------------------------------------------------------------------------


#: Construction seed reused across paired vanilla / CQI runs. Any
#: small integer works; we pick 0 to mirror the vanilla SALAD
#: probing tests in test_link_adaptation.py.
SEED: int = 0

#: Per-slot allocated REs. Non-zero so every slot is "scheduled" and
#: SALAD actually runs (unscheduled slots take an early-return path
#: that bypasses the SALAD call entirely).
NUM_RE: int = 100

#: Number of slots in each comparison run. Must be large enough for
#: SALAD's score window (default 15) to fully populate so the adapter
#: traverses all internal code paths -- probing, bias-score, integral
#: error -- at least once.
N_SLOTS: int = 50

#: Constant gamma_rep for test (b). 5 dB is small enough to keep the
#: shifted student SINR inside SALAD's sigmoid table support yet
#: large enough that any accidental offset arithmetic regression
#: shows up as a multi-dB drift rather than rounding noise.
CONST_GAMMA_REP_DB: float = 5.0


# ---------------------------------------------------------------------------
# (a) None-report bit-equivalence to vanilla SALAD
# ---------------------------------------------------------------------------


def _run_adapter_collect(
    adapter: object,
    *,
    n_slots: int,
    sinr_eff_db_reported: float | None,
    harq_pattern: list[int],
) -> dict[str, list[float]]:
    """Drive ``adapter`` for ``n_slots`` and snapshot per-slot state.

    The HARQ pattern repeats to fill ``n_slots``. We capture
    ``last_mcs``, ``sinr_estimate_db``, and ``integral_error`` on
    every slot so the equivalence test can compare the full
    trajectory, not just the final state. ``last_mcs_row`` is
    additionally captured because two adapters could land on the
    same 5G NR MCS via different sigmoid rows in pathological
    configurations -- the row index is the more rigorous check.

    HARQ-feedback timing convention
    -------------------------------
    The vendored SALAD's ``LinkAdaptation.__call__`` enforces
    ``len(is_nack) <= len(self.mcs_unackned)`` (see
    ``third_party/salad/algos/template.py:_check_input_consistency``):
    HARQ feedback for a slot's transmission cannot arrive before
    that slot has actually been transmitted. The very first
    ``select_mcs`` call therefore must see ``harq_feedback = -1``
    (Sionna's MISSING_HARQ sentinel, which the adapter converts
    to an empty ``is_nack`` list); only from slot ``t = 1`` onward
    does each call see the previous slot's outcome.

    This mirrors the harness's offline runner (``_SlotState``
    initialises ``last_harq_feedback = -1``) and the priming
    pattern used by ``test_link_adaptation.py``'s vanilla SALAD
    test. Treating ``harq_pattern[t]`` as the result of slot
    ``t-1``'s transmission keeps the slot-by-slot bit-equivalence
    check in test (a) honest: an "ACK at slot 0" would otherwise
    be feedback for a packet that was never sent.
    """
    last_mcs: list[int] = []
    last_mcs_row: list[int] = []
    sinr_est: list[float] = []
    integral_err: list[float] = []
    student_sinr: list[float] = []

    for t in range(n_slots):
        # Slot 0 has no prior MCS in flight; pass MISSING_HARQ so
        # SALAD's mcs_unackned queue can prime. From slot 1 onward
        # each call sees the previous slot's outcome at index
        # ``(t-1) % len(harq_pattern)``.
        h = -1 if t == 0 else harq_pattern[(t - 1) % len(harq_pattern)]
        adapter.select_mcs(
            num_allocated_re=NUM_RE,
            sinr_eff_db_reported=sinr_eff_db_reported,
            harq_feedback=int(h),
        )
        last_mcs.append(int(adapter.last_mcs))
        last_mcs_row.append(int(adapter.last_mcs_row))
        sinr_est.append(float(adapter.sinr_estimate_db))
        integral_err.append(float(adapter.integral_error))
        # Read the bare student.sinr (gamma_tilde in CQI mode,
        # gamma_hat in vanilla mode) for the structural assertions
        # in test (b).
        student_sinr.append(float(adapter._student.sinr))

    return {
        "last_mcs": last_mcs,
        "last_mcs_row": last_mcs_row,
        "sinr_estimate_db": sinr_est,
        "integral_error": integral_err,
        "student_sinr": student_sinr,
    }


def test_cqi_with_none_report_is_bit_equivalent_to_vanilla(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """Acceptance gate (a): ``sinr_eff_db_reported=None`` -> vanilla SALAD.

    Two adapters constructed with the same seed and driven with the
    same HARQ pattern must produce identical per-slot trajectories
    when the CQI variant sees ``None`` on every call. The "no CSI
    available" path of SALAD-CQI must degenerate to vanilla SALAD --
    not silently apply a stale offset, not silently reseed any RNG,
    not silently change any state.

    Implementation note: we run vanilla first, then construct the
    CQI adapter (which re-pins ``np.random.seed(SEED)`` in its
    parent ``__init__``), then run the CQI adapter. Both runs see
    the same RNG sequence because each construction re-pins the
    global RNG. Interleaving the two runs would NOT give bit
    equivalence because they would share RNG draws.
    """
    from link_adaptation.salad import SALADCQILinkAdapter, SALADLinkAdapter

    # 8 ACKs / 2 NACKs alternating -- exercises both SALAD update
    # branches without driving the offset to a saturating extreme.
    harq_pattern = [1] * 8 + [0] * 2

    vanilla = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=10.0,
        seed=SEED,
    )
    vanilla_trace = _run_adapter_collect(
        vanilla,
        n_slots=N_SLOTS,
        sinr_eff_db_reported=None,
        harq_pattern=harq_pattern,
    )

    cqi = SALADCQILinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=10.0,
        seed=SEED,
    )
    cqi_trace = _run_adapter_collect(
        cqi,
        n_slots=N_SLOTS,
        sinr_eff_db_reported=None,
        harq_pattern=harq_pattern,
    )

    # Bit equivalence on the MCS picks (the headline output).
    assert vanilla_trace["last_mcs"] == cqi_trace["last_mcs"], (
        "SALAD-CQI with sinr_eff_db_reported=None must produce the "
        "same MCS sequence as vanilla SALAD with the same seed. "
        f"vanilla[:5]={vanilla_trace['last_mcs'][:5]}, "
        f"cqi[:5]={cqi_trace['last_mcs'][:5]}"
    )
    assert vanilla_trace["last_mcs_row"] == cqi_trace["last_mcs_row"], (
        "MCS row indices must also match -- if they diverge, the "
        "CQI variant is consuming a different sigmoid row than "
        "vanilla even when their final 5G-NR MCS happens to agree."
    )

    # Bit equivalence on the student SINR trajectory (the SALAD
    # estimator state). With offset=0 throughout, the CQI adapter
    # never touches student.sinr, so the gradient updates run
    # identically to vanilla.
    np.testing.assert_array_equal(
        np.asarray(vanilla_trace["student_sinr"]),
        np.asarray(cqi_trace["student_sinr"]),
        err_msg=(
            "student.sinr trajectories diverged between vanilla SALAD "
            "and SALAD-CQI(None) -- the CQI adapter must NOT mutate "
            "the student state when the report is None."
        ),
    )

    # Integral error is updated inside SALAD's __call__, so its
    # equivalence is a second-opinion check on the whole SALAD
    # update path running identically.
    np.testing.assert_array_equal(
        np.asarray(vanilla_trace["integral_error"]),
        np.asarray(cqi_trace["integral_error"]),
        err_msg=(
            "SALAD integral_error trajectories diverged between "
            "vanilla and CQI(None). Either the SALAD update path "
            "ran differently or one adapter consumed an extra RNG "
            "draw."
        ),
    )

    # ``sinr_estimate_db`` semantics differ across the two adapters
    # in general (vanilla returns gamma_tilde, CQI returns
    # gamma_tilde + gamma_rep). Under the all-None case
    # ``last_offset_applied_db`` stays at its 0.0 default, so the
    # CQI property collapses to the vanilla value -- and this
    # equivalence is exactly what test (a) demands.
    np.testing.assert_array_equal(
        np.asarray(vanilla_trace["sinr_estimate_db"]),
        np.asarray(cqi_trace["sinr_estimate_db"]),
        err_msg=(
            "sinr_estimate_db diverged between vanilla and CQI(None). "
            "The CQI override must add last_offset_applied_db (which "
            "is 0.0 here) to student.sinr; if it added something else "
            "the all-None graceful-degradation contract is broken."
        ),
    )


# ---------------------------------------------------------------------------
# (b) Constant-offset honest report -> sinr_estimate_db = gamma_rep + gamma_tilde
# ---------------------------------------------------------------------------


def test_cqi_with_constant_report_yields_gamma_rep_plus_gamma_tilde(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """Acceptance gate (b): ``sinr_estimate_db == gamma_rep + gamma_tilde``
    at every step.

    With a constant honest report at ``CONST_GAMMA_REP_DB``, the
    structural invariant from Wiesmayr et al. 2025 Sec. III-A
    Remark must hold on every scheduled slot::

        adapter.sinr_estimate_db == student.sinr + CONST_GAMMA_REP_DB

    where ``student.sinr`` is the bare gamma_tilde the adapter
    persists between calls. We assert this slot-by-slot rather than
    on a final value because a regression in the try/finally
    bracket (e.g. forgetting to subtract the offset on one branch)
    would show up as a slowly-accumulating drift that a single
    end-of-run check could miss.

    We also assert the inverse -- that the student SINR trajectory
    does NOT drift by gamma_rep -- so the test catches the
    regression where the CQI adapter accidentally persists the
    inflated student state across slots (the hand-off between
    "gamma_tilde" and "gamma_hat" semantics).
    """
    from link_adaptation.salad import SALADCQILinkAdapter, SALADLinkAdapter

    # Same ACK-heavy pattern as test (a) so the comparison is on
    # the same regime and the student.sinr trajectory has well-known
    # gradient-update direction.
    harq_pattern = [1] * 8 + [0] * 2

    cqi = SALADCQILinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=10.0,
        seed=SEED,
    )
    cqi_trace = _run_adapter_collect(
        cqi,
        n_slots=N_SLOTS,
        sinr_eff_db_reported=CONST_GAMMA_REP_DB,
        harq_pattern=harq_pattern,
    )

    # Structural invariant: sinr_estimate_db - student.sinr ==
    # last_offset_applied_db == CONST_GAMMA_REP_DB on every step.
    diff = np.asarray(cqi_trace["sinr_estimate_db"]) - np.asarray(cqi_trace["student_sinr"])
    np.testing.assert_allclose(
        diff,
        np.full_like(diff, CONST_GAMMA_REP_DB),
        rtol=0.0,
        atol=1e-12,
        err_msg=(
            "SALAD-CQI invariant violated: "
            "sinr_estimate_db - student.sinr should equal gamma_rep "
            f"({CONST_GAMMA_REP_DB} dB) on every slot but the diff "
            f"trajectory was {diff[:10].tolist()}..."
        ),
    )

    # The cached offset must equal the constant report -- a sanity
    # check that ``last_offset_applied_db`` is the bookkeeping field
    # the override actually reads from in :attr:`sinr_estimate_db`.
    assert cqi.last_offset_applied_db == pytest.approx(CONST_GAMMA_REP_DB), (
        "SALAD-CQI's last_offset_applied_db must equal the most "
        "recent applied offset; got "
        f"{cqi.last_offset_applied_db} vs {CONST_GAMMA_REP_DB}"
    )

    # Anti-regression: confirm the CQI adapter is NOT silently
    # accumulating gamma_rep into student.sinr across slots. The
    # principled check is bit-equivalence of ``gamma_hat`` (the
    # effective SINR estimate ILLA actually consumes) against a
    # vanilla SALAD initialised at ``sinr_init_cqi + gamma_rep``.
    # Both pipelines run SALAD's gradient on the same effective
    # SINR with the same MCS picks; the only difference is whether
    # the constant offset is folded into ``student.sinr`` (vanilla)
    # or carried separately (CQI). If the try/finally offset
    # removal regresses -- e.g., "I forgot to subtract the offset"
    # -- the CQI persisted student state would *additionally* drift
    # by gamma_rep per slot, breaking this equality immediately.
    #
    # A naive "abs(drift) < gamma_rep" bound is NOT sufficient
    # here: with harq_pattern = [ACK]*8 + [NACK]*2 the gradient
    # asymmetry (NACK steps are O(1.9 dB) at saturated MCS, ACK
    # steps are O(0.1 dB)) produces a legitimate ~13 dB downward
    # drift over 50 slots even when the offset removal is correct.
    # The bit-equivalence below catches the offset-leak regression
    # without depending on this gradient magnitude bound.
    vanilla_for_drift_check = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=10.0 + CONST_GAMMA_REP_DB,
        seed=SEED,
    )
    vanilla_drift_trace = _run_adapter_collect(
        vanilla_for_drift_check,
        n_slots=N_SLOTS,
        sinr_eff_db_reported=None,
        harq_pattern=harq_pattern,
    )
    np.testing.assert_array_equal(
        np.asarray(cqi_trace["sinr_estimate_db"]),
        np.asarray(vanilla_drift_trace["sinr_estimate_db"]),
        err_msg=(
            "SALAD-CQI's gamma_hat trajectory must equal a vanilla "
            "SALAD's student trajectory when vanilla starts at "
            "sinr_init_cqi + gamma_rep. A divergence here is the "
            "structural signature of the try/finally offset removal "
            "not running -- the offset would be leaking into the "
            "persisted student state and compounding across slots."
        ),
    )

    # Cross-check (a) compatibility: under the constant-offset run
    # the MCS picks should be different from the vanilla all-None
    # case, otherwise the offset is having no observable effect on
    # SALAD's behavior. We construct a fresh vanilla adapter to
    # avoid RNG-state interleaving and compare last MCS rows.
    vanilla = SALADLinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=10.0,
        seed=SEED,
    )
    vanilla_trace = _run_adapter_collect(
        vanilla,
        n_slots=N_SLOTS,
        sinr_eff_db_reported=None,
        harq_pattern=harq_pattern,
    )
    n_diverged = sum(
        int(c != v)
        for c, v in zip(cqi_trace["last_mcs_row"], vanilla_trace["last_mcs_row"], strict=True)
    )
    assert n_diverged > 0, (
        "SALAD-CQI under a non-zero gamma_rep should produce at "
        "least one MCS pick that differs from vanilla SALAD's "
        "trajectory -- otherwise the offset is not reaching SALAD's "
        "ILLA selection step. 0 / "
        f"{N_SLOTS} slots diverged."
    )


# ---------------------------------------------------------------------------
# (c) Trace-recorder property surface
# ---------------------------------------------------------------------------


def test_cqi_exposes_required_trace_recorder_properties(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """Acceptance gate (c): the adapter exposes ``last_mcs`` and
    ``sinr_estimate_db`` with the trace-recorder-compatible types.

    The harness's ``_safe_salad_estimate`` helper reads
    ``sinr_estimate_db`` by attribute name and the schema's
    ``mcs`` column reads ``last_mcs`` indirectly through
    ``select_mcs``'s return tensor. Both must be present and
    return scalar Python types (``int`` for ``last_mcs``, ``float``
    for ``sinr_estimate_db``) so the schema's ``WheatleyCSIRecord``
    construction does not need any per-baseline coercion. We also
    assert that the SALAD-CQI extension property
    ``last_offset_applied_db`` is read-only (no setter), which
    keeps the trace recorder from accidentally mutating it.
    """
    from link_adaptation.salad import SALADCQILinkAdapter

    cqi = SALADCQILinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=10.0,
        seed=SEED,
    )

    # Drive a couple of slots so the properties have non-default
    # values; the schema's "did this controller maintain state?"
    # check passes 0.0 sentinels through harmlessly, but we want to
    # see that the values are actually populated. The first call
    # must use ``harq_feedback = -1`` (MISSING_HARQ) because no MCS
    # has been transmitted yet -- SALAD's
    # ``_check_input_consistency`` rejects HARQ feedback for slots
    # whose MCS has not yet been queued in ``mcs_unackned``.
    for i in range(5):
        cqi.select_mcs(
            num_allocated_re=NUM_RE,
            sinr_eff_db_reported=CONST_GAMMA_REP_DB,
            harq_feedback=-1 if i == 0 else 1,  # prime, then ACKs
        )

    # ``last_mcs`` must be present and an int.
    assert hasattr(cqi, "last_mcs"), (
        "SALADCQILinkAdapter must expose a ``last_mcs`` property -- "
        "the harness reads this for the trace recorder's mcs column."
    )
    assert isinstance(
        cqi.last_mcs, int
    ), f"last_mcs must be a Python int, got {type(cqi.last_mcs).__name__}"

    # ``sinr_estimate_db`` must be present and float-coercible.
    assert hasattr(cqi, "sinr_estimate_db"), (
        "SALADCQILinkAdapter must expose ``sinr_estimate_db`` -- "
        "the harness's _safe_salad_estimate helper reads this by name."
    )
    val = cqi.sinr_estimate_db
    assert isinstance(
        val, float
    ), f"sinr_estimate_db must return a Python float, got {type(val).__name__}"
    # Sanity: the post-call value should equal student.sinr + offset.
    # If the override is missing this would silently return the bare
    # student value (== vanilla semantic), which test (b) would also
    # catch but (c) catches earlier with a more localized failure.
    assert val == pytest.approx(float(cqi._student.sinr) + cqi.last_offset_applied_db), (
        "sinr_estimate_db must return student.sinr + last_offset_applied_db; "
        f"got {val}, expected "
        f"{float(cqi._student.sinr) + cqi.last_offset_applied_db}."
    )

    # Inherited properties from SALADLinkAdapter must still be
    # present -- a Sprint 2 regression that broke inheritance would
    # silently drop these and the trace recorder would log zeros.
    for prop in ("integral_error", "is_probe_history", "bias_score_ratio_history"):
        assert hasattr(cqi, prop), (
            f"SALADCQILinkAdapter is missing inherited property {prop!r}; "
            "verify the class still extends SALADLinkAdapter."
        )

    # ``last_offset_applied_db`` should be read-only. We test by
    # asserting that the descriptor on the class is a property (which
    # has no default setter); an explicit setter would have to be
    # added on purpose and should fail this guard.
    descriptor = getattr(type(cqi), "last_offset_applied_db", None)
    assert isinstance(
        descriptor, property
    ), f"last_offset_applied_db must be a read-only property; got {type(descriptor).__name__}."
    assert descriptor.fset is None, (
        "last_offset_applied_db must NOT have a setter -- the trace "
        "recorder must never be able to mutate it."
    )


# ---------------------------------------------------------------------------
# Cross-cutting protocol checks
# ---------------------------------------------------------------------------


def test_cqi_share_select_mcs_signature_with_vanilla() -> None:
    """SALADCQILinkAdapter and SALADLinkAdapter expose the same
    ``select_mcs`` signature.

    The harness calls adapters through the ``LinkAdapter`` Protocol;
    a Sprint 2 regression that added or renamed a CQI-specific
    keyword would break the polymorphic dispatch. This test catches
    such a drift before the integration tests even start running.
    """
    if not _HAVE_SALAD:
        pytest.skip("third_party/salad/ not initialized")

    import inspect

    from link_adaptation.salad import SALADCQILinkAdapter, SALADLinkAdapter

    vanilla_sig = inspect.signature(SALADLinkAdapter.select_mcs)
    cqi_sig = inspect.signature(SALADCQILinkAdapter.select_mcs)

    assert vanilla_sig.parameters.keys() == cqi_sig.parameters.keys(), (
        "SALAD vs SALAD-CQI select_mcs signatures diverged: "
        f"vanilla={list(vanilla_sig.parameters.keys())}, "
        f"cqi={list(cqi_sig.parameters.keys())}"
    )


def test_cqi_unscheduled_slot_does_not_advance_state(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """An unscheduled slot (``num_allocated_re == 0``) must leave
    SALAD's per-UE state untouched.

    Mirrors the vanilla SALAD adapter's quiescence guarantee.
    Regression target: a careless override that called the SALAD
    update path on every slot regardless of scheduling would
    silently grow ``mcs_unackned`` without the upstream HARQ ever
    resolving the entry, eventually wedging the SALAD instance.
    """
    from link_adaptation.salad import SALADCQILinkAdapter

    cqi = SALADCQILinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=10.0,
        seed=SEED,
    )

    # Drive one scheduled slot so the state has somewhere to drift
    # from if the unscheduled path is buggy. The very first call
    # must use ``harq_feedback = -1`` (MISSING_HARQ) -- SALAD's
    # ``_check_input_consistency`` rejects ACK/NACK feedback before
    # any MCS has been queued. We then run a second scheduled slot
    # with an ACK to actually move the state off its construction
    # default.
    cqi.select_mcs(
        num_allocated_re=NUM_RE,
        sinr_eff_db_reported=CONST_GAMMA_REP_DB,
        harq_feedback=-1,  # priming call
    )
    cqi.select_mcs(
        num_allocated_re=NUM_RE,
        sinr_eff_db_reported=CONST_GAMMA_REP_DB,
        harq_feedback=1,  # ACK for slot 0's transmission
    )
    student_after_scheduled = float(cqi._student.sinr)
    offset_after_scheduled = float(cqi.last_offset_applied_db)
    last_mcs_after_scheduled = int(cqi.last_mcs)

    # Now call with num_allocated_re=0 several times. The state
    # captured above must not change. We pass ``harq_feedback = -1``
    # on the unscheduled calls because there is no in-flight MCS
    # whose outcome the unscheduled slot could be reporting -- a
    # spurious ACK here would silently exercise SALAD's update path
    # if the quiescence guard regressed, masking the very bug this
    # test is meant to catch.
    for _ in range(5):
        cqi.select_mcs(
            num_allocated_re=0,
            sinr_eff_db_reported=CONST_GAMMA_REP_DB,
            harq_feedback=-1,
        )

    assert (
        float(cqi._student.sinr) == student_after_scheduled
    ), "Unscheduled slots must not modify SALAD's student.sinr."
    assert float(cqi.last_offset_applied_db) == offset_after_scheduled, (
        "Unscheduled slots must not modify last_offset_applied_db -- "
        "the cache reflects the most recent *applied* offset, not "
        "the most recent *reported* value."
    )
    assert (
        int(cqi.last_mcs) == last_mcs_after_scheduled
    ), "Unscheduled slots must not modify last_mcs."


# ---------------------------------------------------------------------------
# Non-scheduled slot HARQ consumption (Sprint 9.7 Phase B)
#
# ``test_cqi_unscheduled_slot_does_not_advance_state`` above covers the
# non-scheduled + MISSING-feedback case. The runner's TDD pattern also
# delivers a *real* ACK/NACK -- the outcome of the last DL slot of each
# period -- to the first non-DL slot of the gap. SALAD-CQI must consume
# it, just like vanilla SALAD, or its student estimator (gamma_tilde)
# is fed a desynced ``mcs_unackned`` FIFO. Because the gradient step
# inside ``SALAD._process_harq_feedback`` is evaluated at the student
# SINR, the CQI variant replays that feedback half under the
# ``gamma_rep`` offset the transmission was selected with -- see
# ``SALADCQILinkAdapter._run_harq_feedback_update``.
# ---------------------------------------------------------------------------


#: The offline runner's TDD slot pattern (28 DL + 1 special + 11 UL).
_TDD_PATTERN: tuple[str, ...] = ("D",) * 28 + ("S",) + ("U",) * 11


def test_cqi_consumes_real_harq_on_non_scheduled_slot(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """A non-scheduled slot carrying a real ACK/NACK must resolve a
    pending ``mcs_unackned`` entry and update the student estimator.

    Regression target: the pre-Sprint-9.7 CQI ``select_mcs``
    early-return discarded ``harq_feedback`` on non-scheduled slots,
    so the gamma_tilde student never saw the per-period last-DL-slot
    outcome.
    """
    if not _HAVE_SALAD:
        pytest.skip("third_party/salad/ not initialized")

    from link_adaptation.salad import SALADCQILinkAdapter

    cqi = SALADCQILinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        bler_target=0.1,
        sinr_init_db=0.0,  # gamma_tilde cold-start
        seed=SEED,
    )

    # Prime one scheduled slot so an MCS is queued and an offset is
    # applied; capture the bare gamma_tilde afterwards.
    cqi.select_mcs(
        num_allocated_re=NUM_RE,
        sinr_eff_db_reported=CONST_GAMMA_REP_DB,
        harq_feedback=-1,
    )
    assert len(cqi._salad.mcs_unackned) == 1
    gamma_tilde_before = float(cqi._student.sinr)

    # A non-scheduled slot carrying the real NACK for that
    # transmission. It must be consumed: the entry is popped and the
    # student gamma_tilde takes its gradient step.
    cqi.select_mcs(
        num_allocated_re=0,  # not scheduled
        sinr_eff_db_reported=CONST_GAMMA_REP_DB,
        harq_feedback=0,  # NACK for the primed slot's transmission
    )
    assert cqi.n_nacks_seen == 1, "A real NACK carried on a non-scheduled slot must be consumed."
    assert len(cqi._salad.mcs_unackned) == 0, (
        "Consuming the carried HARQ must pop the resolved mcs_unackned "
        "entry without appending a new one."
    )
    assert float(cqi._student.sinr) != gamma_tilde_before, (
        "The student gamma_tilde must take its gradient step when a "
        "real HARQ outcome is consumed on a non-scheduled slot."
    )
    # The offset cache must still reflect the last *applied* offset --
    # the non-scheduled slot applies no new offset of its own.
    assert float(cqi.last_offset_applied_db) == CONST_GAMMA_REP_DB


def test_cqi_mcs_unackned_bounded_under_tdd_pattern(
    salad_pdsch_table1_cbs2000: SaladSigmoidParams,
) -> None:
    """Driven through the runner's TDD pattern with a delta=1 HARQ
    carry, SALAD-CQI's ``mcs_unackned`` FIFO must stay bounded at 1.

    The CQI end-to-end analogue of
    ``test_salad_mcs_unackned_bounded_under_tdd_pattern``.
    """
    if not _HAVE_SALAD:
        pytest.skip("third_party/salad/ not initialized")

    from link_adaptation.salad import SALADCQILinkAdapter

    cqi = SALADCQILinkAdapter(
        sigmoid_params=salad_pdsch_table1_cbs2000,
        sinr_init_db=0.0,
        seed=17,
    )
    rng = np.random.default_rng(99)

    n_slots = 200  # one offline-runner shard == 5 TDD periods
    last_harq = -1
    fifo_depths: list[int] = []
    n_dl_slots = 0
    for t in range(n_slots):
        is_dl = _TDD_PATTERN[t % len(_TDD_PATTERN)] == "D"
        cqi.select_mcs(
            num_allocated_re=NUM_RE if is_dl else 0,
            sinr_eff_db_reported=CONST_GAMMA_REP_DB,
            harq_feedback=int(last_harq),
        )
        fifo_depths.append(len(cqi._salad.mcs_unackned))
        if is_dl:
            n_dl_slots += 1
            last_harq = int(rng.random() > 0.1)
        else:
            last_harq = -1

    assert max(fifo_depths) == 1, (
        f"SALAD-CQI mcs_unackned must stay bounded at 1 under the TDD "
        f"pattern; observed max depth {max(fifo_depths)}."
    )
    assert cqi.n_acks_seen + cqi.n_nacks_seen == n_dl_slots, (
        f"SALAD-CQI saw {cqi.n_acks_seen + cqi.n_nacks_seen} HARQ "
        f"outcomes but {n_dl_slots} DL slots were transmitted."
    )
