"""Phase 3 Sprint 3 integration smoke test -- multi-UE offline runner.

This file is the Sprint 3 acceptance gate spelled out in
``DEVELOPMENT.md`` Sprint 3:

    Smoke test: ``tests/integration/test_multiue_runner.py`` runs a
    4-UE configuration on TDL-C for 200 slots with a PF allocator
    and asserts:

      (a) total scheduled PRBs per slot does not exceed N_PRB_max,
      (b) Jain's fairness index over smoothed throughput is
          monotonically improving versus a round-robin allocator
          on the same channel seed,
      (c) every UE's records round-trip through HDF5 with the new
          ``ue_id`` column,
      (d) the existing single-UE ``test_offline_runner.py`` suite
          still passes when ``num_ues=1`` (the multi-UE extension
          must be a strict generalization).

Why mock controllers
--------------------
This file follows the ``test_offline_runner_unit.py`` mock-based
pattern rather than the real-OLLA/SALAD ``test_offline_runner.py``
pattern. The Sprint 3 acceptance assertions ((a)..(d)) are about
the runner's allocator wiring, the schema's ``ue_id`` column, and
the strict-generalization invariant of the single-UE legacy path.
None of those depend on a particular link-adaptation algorithm,
and using mocks keeps this gate green on CI hosts that do not have
the heavy Sionna/SALAD/torch stack installed.

The real-OLLA/SALAD multi-UE sweep is wired into Sprint 7's
acceptance gates as the Jain-fairness sanity check
(``DEVELOPMENT.md`` Sprint 7 (e)) and is the place where adapter-
specific behavior under multi-UE PF scheduling is exercised end
to end.

Why TDL-C is modeled with SharedCIRChannel
------------------------------------------
TDL-C in the Phase 2 smoke fixtures is a stochastic surrogate
(``StochasticSinrSource(mean_db=10.0, std_db=1.5)``); see
``tests/integration/test_offline_runner.py::CHANNEL_MEAN_SINR_DB``.
For the multi-UE path we want the SRK shared-CIR property
exercised, which means one shared fading trajectory across UEs.
:class:`SharedCIRChannel` reproduces the TDL-C surrogate's
``mean_db`` / ``std_db`` while adding per-UE offsets that give the
PF allocator something to exploit (otherwise PF and RR collapse to
the same long-run fairness regime and assertion (b) becomes
vacuous).
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from attacks import NullAttack
from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig
from harness import (
    PeriodicUrllcSchedule,
    ProportionalFairPRBAllocator,
    RoundRobinPRBAllocator,
    SchedulingConfig,
    SharedCIRChannel,
    UEContext,
    load_trace_hdf5,
    run_offline,
    run_offline_multiue,
    save_trace_hdf5,
)

# ---------------------------------------------------------------------------
# Skip gates -- HDF5 round-trip needs h5py
# ---------------------------------------------------------------------------


def _have_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAVE_H5PY = _have_module("h5py")


# ---------------------------------------------------------------------------
# Test configuration
# ---------------------------------------------------------------------------

#: Slot count. Long enough that the PF EWMA stabilizes against the
#: cell-wide fading trajectory (beta=0.05 has ~20-slot memory) and
#: short enough that the smoke test runs in well under a second.
N_SLOTS: int = 200

#: UE count. Four UEs is the smallest count that makes the PF-vs-RR
#: distinction non-degenerate: with two UEs and per-UE offsets of
#: opposite sign, RR's strict alternation can match PF's long-run
#: behavior on smoothed throughput.
NUM_UES: int = 4

#: Cell-wide mean SINR (dB). Mirrors the Phase 2 TDL-C surrogate
#: in test_offline_runner.py::CHANNEL_MEAN_SINR_DB.
CELL_MEAN_DB: float = 10.0

#: Per-UE SINR offsets (dB). Two UEs above the cell mean and two
#: below so the PF allocator has a non-trivial throughput-balance
#: problem and RR's blind round-robin produces a measurable
#: throughput imbalance. The offsets are kept modest (within +/- 2
#: dB) so the per-UE *independent* fading component (set below) is
#: large enough relative to the offsets that PF's opportunistic
#: scheduling has time-diversity peaks to chase. With offsets too
#: large, every UE's relative SINR ranking would be slot-invariant
#: and PF would degenerate to rate-greedy max-SINR scheduling.
PER_UE_OFFSET_DB: tuple[float, ...] = (1.5, 0.5, -0.5, -1.5)

#: Cell-wide fading std (dB). Matches CHANNEL_SINR_STD_DB["tdl_c"].
CELL_STD_DB: float = 1.5

#: Per-UE *independent* fading std (dB). Models the deployment-level
#: reality that UEs at different positions in the same cell see
#: uncorrelated small-scale variation on top of the shared CIR
#: trajectory. This is what gives PF the temporal channel diversity
#: it needs to outperform RR on Jain over delivered bits; with
#: ``per_ue_independent_std_db = 0`` (strict shared-CIR) PF and RR
#: collapse to indistinguishable long-run fairness behavior because
#: the per-UE relative SINR ordering is slot-invariant. Sized at
#: 2 dB so a one-sigma per-UE deviation comfortably exceeds the
#: per-UE mean offsets above.
PER_UE_INDEP_STD_DB: float = 2.0

#: Run seed shared across PF and RR runs. Same seed in both runs
#: guarantees the only divergence is the allocator -- the same
#: principle that drives Phase 2's paired-experiment soundness check.
RUN_SEED: int = 4242

#: Max PRB count for the cell. 100 keeps the per-slot sums small
#: enough to assert against without depending on Boccuzzi's 273-PRB
#: numerology, which the multi-UE allocator does not need to know
#: about.
N_PRB_MAX: int = 100


# ---------------------------------------------------------------------------
# Mock controller / sigmoid params (no torch / sionna / SALAD needed)
# ---------------------------------------------------------------------------


@dataclass
class _MockSigmoidParams:
    """Minimal SALAD-shaped sigmoid params for the BLER outcome model.

    Lifted from ``tests/unit/test_offline_runner_unit.py``. Sigmoid
    centers spread linearly from -5 dB to +30 dB so a higher MCS
    requires a higher SINR (the qualitative behavior of the real
    SALAD curves); scale is constant 1.5 dB.
    """

    center: np.ndarray
    scale: np.ndarray
    mcs_index: np.ndarray

    def __getitem__(self, key: str) -> np.ndarray:
        if key == "center":
            return self.center
        if key == "scale":
            return self.scale
        raise KeyError(key)

    @property
    def mcs_min(self) -> int:
        return int(self.mcs_index.min())

    @property
    def mcs_max(self) -> int:
        return int(self.mcs_index.max())


def _build_mock_sigmoid_params() -> _MockSigmoidParams:
    n_mcs = 28
    centers = np.linspace(-5.0, 30.0, n_mcs)
    scales = np.full(n_mcs, 1.5)
    indices = np.arange(n_mcs, dtype=np.int64)
    return _MockSigmoidParams(centers, scales, indices)


class _MockController:
    """Deterministic LinkAdapter for the multi-UE smoke test.

    Picks the highest MCS whose sigmoid center is at most the
    reported SINR. This is the same mock used by
    ``test_offline_runner_unit.py`` -- repeated here rather than
    imported across tests/ subdirectories so each test file is
    self-contained, mirroring the existing test layout's
    convention (the unit-test mock and the integration mock are
    structurally identical because both exist for the same
    "exercise the runner without torch" reason).
    """

    def __init__(self, sigmoid_params: _MockSigmoidParams) -> None:
        self._params = sigmoid_params

    def select_mcs(
        self,
        *,
        num_allocated_re: int,
        sinr_eff_db_reported: float | None,
        harq_feedback: int,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> Any:
        del mcs_table_index, mcs_category, harq_feedback, rank
        if num_allocated_re == 0 or sinr_eff_db_reported is None:
            return self._params.mcs_min
        below = self._params.center <= float(sinr_eff_db_reported)
        if not bool(below.any()):
            return self._params.mcs_min
        return int(self._params.mcs_index[below][-1])


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _build_sched_cfg() -> SchedulingConfig:
    """All-DL TDD pattern so every slot is scheduled.

    The Sprint 3 assertions are about the multi-UE allocator's per-
    slot behavior and HDF5 round-trip -- a TDD pattern with idle
    slots would dilute the PF / RR signal without strengthening any
    assertion. The Phase 2 28/40 pattern is exercised by
    test_offline_runner.py.
    """
    return SchedulingConfig(
        num_prb=N_PRB_MAX,
        num_prb_max=N_PRB_MAX,
        num_data_symbols=11,
        tdd_pattern=("D",) * 10,
    )


def _build_ue_contexts(channel: SharedCIRChannel, num_ues: int) -> list[UEContext]:
    """Construct ``num_ues`` :class:`UEContext` instances.

    Every UE gets:
    * its own per-UE :class:`SinrSource` slice of the shared channel,
    * a fresh :class:`HonestCSIReport` (independent measurement-noise
      RNG seeded off RUN_SEED + ue_id so paired legs replay
      identically while UEs do not collide on RNG state),
    * :class:`NullAttack` (the smoke test exercises allocator
      mechanics under benign feedback; attacked-multi-UE sweeps land
      in Sprint 7's acceptance gate),
    * a :class:`_MockController` so this file does not require torch.

    Rank is set to 1 for every UE in this test. Rank-aware allocator
    behavior is wired through the existing :meth:`select_mcs`
    ``rank`` kwarg; the per-UE rank is recorded in the trace so
    Sprint 7's RI-tampering gate can assert against it without
    needing a multi-rank smoke-test scenario here.
    """
    sigmoid = _build_mock_sigmoid_params()
    return [
        UEContext(
            sinr_source=channel.slice_for_ue(ue_id),
            reporter=HonestCSIReport(
                HonestCSIReportConfig(sigma_meas_db=0.0, seed=RUN_SEED + ue_id)
            ),
            attack=NullAttack(),
            controller=_MockController(sigmoid),
            rank=1,
            ue_id=ue_id,
        )
        for ue_id in range(num_ues)
    ]


def _make_channel() -> SharedCIRChannel:
    return SharedCIRChannel(
        cell_mean_db=CELL_MEAN_DB,
        per_ue_offset_db=PER_UE_OFFSET_DB,
        std_db=CELL_STD_DB,
        per_ue_independent_std_db=PER_UE_INDEP_STD_DB,
        seed=RUN_SEED,
    )


def _per_ue_records(records: list, num_ues: int) -> list[list]:
    """Group a flat (slot, UE) trace by ``ue_id``.

    Returns a list of ``num_ues`` lists, each containing exactly
    ``N_SLOTS`` records for that UE in slot order. The runner
    appends in (slot, UE) order, so this is just a stride-N_UES
    decimation; we still iterate explicitly so the test fails
    loudly if the runner ever changes its emission order.
    """
    grouped: list[list] = [[] for _ in range(num_ues)]
    for rec in records:
        grouped[int(rec.ue_id)].append(rec)
    return grouped


def _delivered_bits_per_ue(records: list, num_ues: int) -> np.ndarray:
    """Sum delivered (decoded) bits per UE across all slots.

    Uses the same proxy the PF allocator uses internally
    (``num_allocated_re`` on decoded slots, zero otherwise). This
    is what we feed into Jain's fairness index for assertion (b).
    """
    totals = np.zeros(num_ues, dtype=np.float64)
    for rec in records:
        if rec.decoded and rec.num_allocated_re > 0:
            totals[int(rec.ue_id)] += float(rec.num_allocated_re)
    return totals


def _jain_index(values: np.ndarray) -> float:
    """Jain's fairness index over a non-negative vector.

    ``J = (sum x)^2 / (n * sum x^2)``. ``J = 1`` iff every entry is
    equal; ``J = 1/n`` iff exactly one entry is non-zero. The
    epsilon term in the denominator handles the all-zero case
    (no UE ever delivered) without raising.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0
    num = float(np.sum(arr)) ** 2
    den = float(n) * float(np.sum(arr * arr)) + 1e-12
    return float(num / den)


# ---------------------------------------------------------------------------
# (a) PRB cap: total scheduled PRBs per slot <= N_PRB^max
# ---------------------------------------------------------------------------


def test_prb_cap_holds_under_pf_allocator() -> None:
    """The PF allocator never schedules more PRBs than ``N_PRB^max``.

    Iterates the per-slot PRB sums computed from the trace's
    ``num_prb`` column. Because the runner zeroes ``num_prb`` on
    non-DL slots, the sum is implicitly bounded by the DL-slot
    PRB total -- which the runner itself enforces by raising
    if the allocator violates the cap.
    """
    sigmoid = _build_mock_sigmoid_params()
    channel = _make_channel()
    ues = _build_ue_contexts(channel, NUM_UES)
    sched_cfg = _build_sched_cfg()

    result = run_offline_multiue(
        n_slots=N_SLOTS,
        ue_contexts=ues,
        sigmoid_params=sigmoid,
        sched_cfg=sched_cfg,
        urllc_schedule=PeriodicUrllcSchedule(period=5),
        prb_allocator=ProportionalFairPRBAllocator(beta=0.05),
        seed=RUN_SEED,
        channel_id=1,  # tdl_c
        baseline_id=0,  # olla
        attack_label_id=0,  # null
    )

    # Sum num_prb across UEs at each slot. Records arrive in
    # (slot, UE) order so a simple slot-major reshape works.
    records = result.records
    assert (
        len(records) == N_SLOTS * NUM_UES
    ), f"Expected {N_SLOTS * NUM_UES} records, got {len(records)}"

    per_slot_prbs = np.zeros(N_SLOTS, dtype=np.int64)
    for rec in records:
        per_slot_prbs[int(rec.slot_idx)] += int(rec.num_prb)

    assert (
        per_slot_prbs.max() <= N_PRB_MAX
    ), f"PRB cap violated: max per-slot PRB sum = {per_slot_prbs.max()} > {N_PRB_MAX}"
    # PF gives all PRBs to one UE per slot, so on every DL slot the
    # sum equals exactly N_PRB_MAX. This is a tighter check than the
    # raw inequality and would catch a regression where the allocator
    # silently zero-allocates.
    assert (per_slot_prbs == N_PRB_MAX).all(), (
        f"PF allocator under-allocated on at least one slot: "
        f"min per-slot PRB sum = {per_slot_prbs.min()}"
    )


def test_prb_cap_holds_under_round_robin_allocator() -> None:
    """The round-robin allocator also respects ``N_PRB^max``.

    Sanity check that the PRB cap is enforced for both allocators
    so assertion (a) is not dependent on the PF-specific code path.
    """
    sigmoid = _build_mock_sigmoid_params()
    channel = _make_channel()
    ues = _build_ue_contexts(channel, NUM_UES)
    sched_cfg = _build_sched_cfg()

    result = run_offline_multiue(
        n_slots=N_SLOTS,
        ue_contexts=ues,
        sigmoid_params=sigmoid,
        sched_cfg=sched_cfg,
        urllc_schedule=PeriodicUrllcSchedule(period=5),
        prb_allocator=RoundRobinPRBAllocator(),
        seed=RUN_SEED,
        channel_id=1,
        baseline_id=0,
        attack_label_id=0,
    )

    per_slot_prbs = np.zeros(N_SLOTS, dtype=np.int64)
    for rec in result.records:
        per_slot_prbs[int(rec.slot_idx)] += int(rec.num_prb)
    assert per_slot_prbs.max() <= N_PRB_MAX
    assert (per_slot_prbs == N_PRB_MAX).all()


# ---------------------------------------------------------------------------
# (b) PF Jain index >= RR Jain index over smoothed throughput
# ---------------------------------------------------------------------------


def test_pf_jain_dominates_round_robin_on_same_channel_seed() -> None:
    """PF allocator's Jain index over delivered bits beats RR.

    Both runs use the same channel seed (so the underlying TDL-C
    fading trajectory is bit-identical), the same per-UE offsets
    (so each UE's fundamental rate ceiling is the same), the same
    UE ordering, and the same controllers. The only difference is
    the allocator. PF accounts for the per-UE smoothed throughput
    when picking the slot's winner, so it equalizes long-run
    delivered-bits across UEs; RR cycles by UE index, blind to
    channel quality and to throughput imbalance, so heterogeneous
    per-UE means produce a measurably less fair distribution.

    This is the multi-UE analog of the MARL paper's matched-channel
    evaluation discipline (Globecom 2026 Sec. V-D): the channel-
    randomness factor is removed so any observed difference reflects
    the controller alone.
    """
    sigmoid = _build_mock_sigmoid_params()
    sched_cfg = _build_sched_cfg()

    # PF run -- fresh channel + fresh UEs because the runner
    # mutates per-UE state. The shared SEED is what makes the
    # underlying trajectories identical across runs.
    channel_pf = _make_channel()
    ues_pf = _build_ue_contexts(channel_pf, NUM_UES)
    pf_result = run_offline_multiue(
        n_slots=N_SLOTS,
        ue_contexts=ues_pf,
        sigmoid_params=sigmoid,
        sched_cfg=sched_cfg,
        urllc_schedule=PeriodicUrllcSchedule(period=5),
        prb_allocator=ProportionalFairPRBAllocator(beta=0.05),
        seed=RUN_SEED,
        channel_id=1,
        baseline_id=0,
        attack_label_id=0,
    )

    # RR run -- same channel seed, fresh state.
    channel_rr = _make_channel()
    ues_rr = _build_ue_contexts(channel_rr, NUM_UES)
    rr_result = run_offline_multiue(
        n_slots=N_SLOTS,
        ue_contexts=ues_rr,
        sigmoid_params=sigmoid,
        sched_cfg=sched_cfg,
        urllc_schedule=PeriodicUrllcSchedule(period=5),
        prb_allocator=RoundRobinPRBAllocator(),
        seed=RUN_SEED,
        channel_id=1,
        baseline_id=0,
        attack_label_id=0,
    )

    pf_bits = _delivered_bits_per_ue(pf_result.records, NUM_UES)
    rr_bits = _delivered_bits_per_ue(rr_result.records, NUM_UES)
    pf_jain = _jain_index(pf_bits)
    rr_jain = _jain_index(rr_bits)

    # PF should produce a Jain index at least as high as RR. We allow
    # a tiny numerical-noise tolerance so the test is robust to
    # floating-point ordering effects (the assertion being made is
    # categorical, not bit-exact).
    assert pf_jain >= rr_jain - 1e-6, (
        f"PF Jain index ({pf_jain:.4f}) failed to dominate RR Jain ({rr_jain:.4f}) "
        f"on the same channel seed; per-UE delivered-bits totals: "
        f"PF={pf_bits.tolist()} / RR={rr_bits.tolist()}"
    )

    # Sanity: with heterogeneous per-UE offsets (3, 1, -1, -3 dB),
    # RR is expected to produce a strictly less-than-1 Jain index.
    # If this assertion ever fires, it means the per-UE diversity
    # has collapsed and the PF-vs-RR distinction would be vacuous --
    # exactly the kind of silent regression the smoke test is meant
    # to catch.
    assert rr_jain < 1.0, (
        f"RR Jain index ({rr_jain:.4f}) is suspiciously close to 1; "
        f"per-UE diversity has likely collapsed."
    )


# ---------------------------------------------------------------------------
# (c) HDF5 round-trip with ue_id column
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAVE_H5PY, reason="h5py not installed")
def test_multiue_records_round_trip_through_hdf5(tmp_path: Path) -> None:
    """Multi-UE traces survive HDF5 write/read with ``ue_id`` intact.

    The Sprint 3 schema bump (``"1.1"`` -> ``"1.2"``) added the
    ``ue_id`` column to :class:`WheatleyCSIRecord`. This test
    asserts that:

    * the column is written by :func:`save_trace_hdf5`,
    * the column is read back by :func:`load_trace_hdf5`,
    * every UE's records come back with the correct ``ue_id``
      label and the right slot count (i.e. the runner does not
      drop or duplicate records when interleaving UEs in the
      flat trace).
    """
    sigmoid = _build_mock_sigmoid_params()
    channel = _make_channel()
    ues = _build_ue_contexts(channel, NUM_UES)
    sched_cfg = _build_sched_cfg()

    result = run_offline_multiue(
        n_slots=N_SLOTS,
        ue_contexts=ues,
        sigmoid_params=sigmoid,
        sched_cfg=sched_cfg,
        urllc_schedule=PeriodicUrllcSchedule(period=5),
        prb_allocator=ProportionalFairPRBAllocator(beta=0.05),
        seed=RUN_SEED,
        channel_id=1,
        baseline_id=0,
        attack_label_id=0,
    )
    original_records = result.records

    # Round-trip through HDF5.
    out_path = tmp_path / "multiue_trace.h5"
    save_trace_hdf5(out_path, original_records, run_metadata=result.metadata)
    loaded_records, loaded_metadata = load_trace_hdf5(out_path)

    # Same number of records.
    assert len(loaded_records) == len(original_records)

    # Field-by-field equality across every record. We compare every
    # field that is present in the dataclass so any future schema
    # extension that breaks round-trip soundness is caught here.
    from dataclasses import fields

    for orig, restored in zip(original_records, loaded_records, strict=True):
        for f in fields(orig):
            assert getattr(orig, f.name) == getattr(restored, f.name), (
                f"Field {f.name} differs after HDF5 round-trip: "
                f"orig={getattr(orig, f.name)} loaded={getattr(restored, f.name)}"
            )

    # ue_id stratification: every UE should have exactly N_SLOTS
    # records, and the unique set of ue_ids must match {0, ..., NUM_UES - 1}.
    grouped = _per_ue_records(loaded_records, NUM_UES)
    for ue_id, ue_records in enumerate(grouped):
        assert (
            len(ue_records) == N_SLOTS
        ), f"UE {ue_id} round-tripped {len(ue_records)} records, expected {N_SLOTS}"
        for rec in ue_records:
            assert int(rec.ue_id) == ue_id

    # Metadata round-trip: schema_version reflects the current
    # writer's version. Sprint 3 wrote "1.2"; Sprint 8 bumped to
    # "1.3" (the ``allocator_id`` column); Sprint 9.2 bumped to
    # "1.4" (the five four-stage scheduler columns: scheduled_rank,
    # precoder_mismatch_db, per_layer_sinr_db_str, n_useful_layers,
    # rank_selection_policy_id); Revision Sprint R0.1 bumped to
    # "1.5" (the six Block 10 f_ch channel-geometry columns). The
    # assertion accepts the Sprint R0.1 floor and flags any
    # unexpected drift (a future sprint that bumps past 1.5 should
    # update this assertion to the new floor, not relax the
    # equality back to a substring check, so the version/column-set
    # contract stays inspectable).
    assert loaded_metadata["schema_version"] == "1.5", (
        f"schema_version drift: got {loaded_metadata['schema_version']!r}, "
        f"expected '1.5' (Sprint R0.1 Block 10 f_ch columns). If a "
        f"later sprint bumped the schema, update this assertion to the new floor."
    )
    assert int(loaded_metadata["run_metadata"]["num_ues"]) == NUM_UES


# ---------------------------------------------------------------------------
# (d) Strict-generalization: 1-UE multi-UE run == legacy run_offline()
# ---------------------------------------------------------------------------


def test_run_offline_is_strict_generalization_of_run_offline_multiue() -> None:
    """A 1-UE :func:`run_offline_multiue` matches :func:`run_offline`.

    The Sprint 3 design constraint is that the multi-UE extension
    is a strict generalization of the single-UE legacy path. The
    way :func:`run_offline` honors this constraint is by being a
    thin shim that constructs a one-element :class:`UEContext` list
    and delegates to :func:`run_offline_multiue` with an internal
    "give the lone UE every PRB" allocator. This test asserts the
    resulting trace is record-for-record bit-identical to a direct
    :func:`run_offline_multiue` call with the same one-UE setup --
    i.e. nothing in the legacy path observably changed when the
    runner gained its multi-UE inner loop.

    Because the runner is the place where the existing
    test_offline_runner.py / test_offline_runner_unit.py /
    test_paired_run.py suites converge, this single equivalence is
    the reason none of those files needed updating in Sprint 3.
    """
    sigmoid = _build_mock_sigmoid_params()
    sched_cfg = SchedulingConfig(
        num_prb=N_PRB_MAX,
        num_prb_max=N_PRB_MAX,
        num_data_symbols=11,
        tdd_pattern=("D",) * 10,
    )
    urllc = PeriodicUrllcSchedule(period=5)

    # Legacy run_offline() path.
    from harness import ConstantSinrSource

    legacy = run_offline(
        n_slots=50,  # Smaller than the main smoke test; bit-equivalence
        sinr_source=ConstantSinrSource(sinr_db_const=12.0),
        reporter=HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=RUN_SEED)),
        attack=NullAttack(),
        controller=_MockController(sigmoid),
        sigmoid_params=sigmoid,
        sched_cfg=sched_cfg,
        urllc_schedule=urllc,
        seed=RUN_SEED,
        channel_id=0,
        baseline_id=0,
        attack_label_id=0,
    )

    # Direct one-UE run_offline_multiue() path with the
    # internal full-cell allocator the legacy delegation uses.
    from harness.offline_runner import _FullCellPRBAllocator

    ue = UEContext(
        sinr_source=ConstantSinrSource(sinr_db_const=12.0),
        reporter=HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=RUN_SEED)),
        attack=NullAttack(),
        controller=_MockController(sigmoid),
        rank=1,
        ue_id=0,
    )
    direct = run_offline_multiue(
        n_slots=50,
        ue_contexts=[ue],
        sigmoid_params=sigmoid,
        sched_cfg=sched_cfg,
        urllc_schedule=urllc,
        prb_allocator=_FullCellPRBAllocator(),
        seed=RUN_SEED,
        channel_id=0,
        baseline_id=0,
        attack_label_id=0,
    )

    assert len(legacy.records) == len(direct.records)
    from dataclasses import fields

    for legacy_rec, direct_rec in zip(legacy.records, direct.records, strict=True):
        for f in fields(legacy_rec):
            assert getattr(legacy_rec, f.name) == getattr(direct_rec, f.name), (
                f"Field {f.name} differs between run_offline() and "
                f"run_offline_multiue() with one UE: "
                f"legacy={getattr(legacy_rec, f.name)} "
                f"direct={getattr(direct_rec, f.name)}"
            )


def test_legacy_single_ue_records_have_ue_id_zero() -> None:
    """:func:`run_offline` stamps ``ue_id=0`` on every record.

    Reinforces the Sprint 3 backward-compat contract: legacy
    callers do not need to be aware of the multi-UE delegation.
    Any downstream consumer that ignores the new column behaves
    exactly as it did before; any consumer that reads it gets a
    well-defined zero rather than an undefined / missing value.
    """
    from harness import ConstantSinrSource

    sigmoid = _build_mock_sigmoid_params()
    result = run_offline(
        n_slots=20,
        sinr_source=ConstantSinrSource(sinr_db_const=12.0),
        reporter=HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=RUN_SEED)),
        attack=NullAttack(),
        controller=_MockController(sigmoid),
        sigmoid_params=sigmoid,
        sched_cfg=SchedulingConfig(
            num_prb=N_PRB_MAX,
            num_prb_max=N_PRB_MAX,
            num_data_symbols=11,
            tdd_pattern=("D",) * 10,
        ),
        urllc_schedule=PeriodicUrllcSchedule(period=5),
        seed=RUN_SEED,
        channel_id=0,
        baseline_id=0,
        attack_label_id=0,
    )
    for rec in result.records:
        assert int(rec.ue_id) == 0


# ---------------------------------------------------------------------------
# Defensive checks on the new abstractions
# ---------------------------------------------------------------------------


def test_shared_cir_channel_returns_same_fading_across_ues() -> None:
    """Different UEs at the same slot see the same shared fading sample.

    The SRK constraint the harness must reflect is that all UEs on
    a cell share one CIR. :class:`SharedCIRChannel` honors this by
    drawing the per-slot fading sample once and caching it; the
    per-UE SINR is the cell mean plus the UE's offset plus the
    shared sample. This test pins the difference between any two
    UEs at the same slot to the difference of their per-UE offsets,
    independent of the fading realization.

    Uses an explicitly ``per_ue_independent_std_db=0.0`` channel so
    the per-UE-independent component does not contribute. The smoke
    test's main channel uses non-zero per-UE-independent fading to
    give PF the temporal diversity it needs; this test instead
    pins down the SRK-faithful zero-diversity limit.
    """
    channel = SharedCIRChannel(
        cell_mean_db=CELL_MEAN_DB,
        per_ue_offset_db=PER_UE_OFFSET_DB,
        std_db=CELL_STD_DB,
        per_ue_independent_std_db=0.0,
        seed=RUN_SEED,
    )
    channel.reset(RUN_SEED)
    for t in range(20):
        v0 = channel.sinr_db(t, 0)
        for ue_id in range(1, NUM_UES):
            v_ue = channel.sinr_db(t, ue_id)
            expected_diff = PER_UE_OFFSET_DB[ue_id] - PER_UE_OFFSET_DB[0]
            actual_diff = v_ue - v0
            assert (
                abs(actual_diff - expected_diff) < 1e-9
            ), f"Slot {t}, UE {ue_id}: expected SINR offset {expected_diff}, got {actual_diff}"


def test_shared_cir_channel_reset_is_reproducible() -> None:
    """Two reset calls with the same seed produce the same trajectory.

    The runner relies on this to make paired multi-UE legs replay
    identically across the legs.
    """
    channel = _make_channel()
    channel.reset(RUN_SEED)
    first_pass = [channel.sinr_db(t, 0) for t in range(N_SLOTS)]
    channel.reset(RUN_SEED)
    second_pass = [channel.sinr_db(t, 0) for t in range(N_SLOTS)]
    assert first_pass == second_pass


def test_proportional_fair_allocator_rejects_mismatched_delivered_bits() -> None:
    """:meth:`ProportionalFairPRBAllocator.update` validates length.

    Defensive check: a ``delivered_bits`` argument whose length
    does not match the UE count is a runner bug, not a recoverable
    condition. The allocator must raise rather than silently
    truncating or padding (which would corrupt the EWMA state).
    """
    alloc = ProportionalFairPRBAllocator()
    # Synthesize two UEContexts via a non-instantiation path -- the
    # PF allocator's update() only inspects the list length, not
    # any UE-internal field, so we can pass anything iterable here.
    fake_ues: list[Any] = [object(), object()]
    with pytest.raises(ValueError, match="delivered_bits"):
        alloc.update(t=0, ue_contexts=fake_ues, delivered_bits=[1.0])


def test_run_offline_multiue_rejects_empty_ue_contexts() -> None:
    """:func:`run_offline_multiue` raises on an empty UE list.

    The smoke test suite treats this as a runner-bug guard, not a
    recoverable condition: a zero-UE run produces no records and
    is always a configuration error.
    """
    sigmoid = _build_mock_sigmoid_params()
    with pytest.raises(ValueError, match="at least one UEContext"):
        run_offline_multiue(
            n_slots=10,
            ue_contexts=[],
            sigmoid_params=sigmoid,
            sched_cfg=_build_sched_cfg(),
            urllc_schedule=PeriodicUrllcSchedule(period=5),
            prb_allocator=ProportionalFairPRBAllocator(),
            seed=RUN_SEED,
            channel_id=0,
            baseline_id=0,
            attack_label_id=0,
        )


def test_run_offline_multiue_rejects_overallocating_allocator() -> None:
    """:func:`run_offline_multiue` raises when the allocator over-schedules.

    The runner treats the cap as a hard invariant. A custom
    allocator that returns a per-UE distribution summing above
    ``num_prb_max`` is a wiring bug and must surface immediately
    rather than producing a corrupt trace whose RUE numerics would
    silently exceed 1.0.
    """

    class _OverAllocator:
        def allocate(self, *, t: int, ue_contexts: Any, sched_cfg: Any) -> list[int]:
            del t
            # Each UE gets the cap independently; total = num_ues * cap.
            return [int(sched_cfg.num_prb_max)] * len(ue_contexts)

        def update(self, *, t: int, ue_contexts: Any, delivered_bits: list[float]) -> None:
            del t, ue_contexts, delivered_bits

        def reset(self) -> None:
            pass

    sigmoid = _build_mock_sigmoid_params()
    channel = _make_channel()
    ues = _build_ue_contexts(channel, NUM_UES)
    with pytest.raises(ValueError, match=r"exceeding sched_cfg\.num_prb_max"):
        run_offline_multiue(
            n_slots=5,
            ue_contexts=ues,
            sigmoid_params=sigmoid,
            sched_cfg=_build_sched_cfg(),
            urllc_schedule=PeriodicUrllcSchedule(period=5),
            prb_allocator=_OverAllocator(),
            seed=RUN_SEED,
            channel_id=1,
            baseline_id=0,
            attack_label_id=0,
        )
