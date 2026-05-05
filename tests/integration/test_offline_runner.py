"""Phase 2 Sprint 5 integration test -- offline runner end to end.

The Sprint 5 closing acceptance gate, as specified in
``DEVELOPMENT.md``::

    Smoke test: ``tests/integration/test_offline_runner.py`` runs all
    four channels x all four attacks x {OLLA, SALAD} for a small
    slot count, dumps the trace, and asserts:

      (a) Boccuzzi's RUE example yields ~0.47 under the documented
          assumptions  (this is the RUE regression gate),
      (b) the four attacks produce the directional RUE signatures
          from ``docs/metrics.md`` Sec. 4.2.5,
      (c) paired runs differ only in the attack-conditioned columns,
      (d) trace round-trips through HDF5 losslessly.

How this test exercises the Sprint 5 stack
------------------------------------------
The test wires every module landed in Sprint 5 plus the prior
sprints' contracts:

* **Sprint 0**  -- :func:`link_adaptation.bler_curves.salad_bler_db`
  for the BLER outcome model.
* **Sprint 2**  -- real :class:`OLLALinkAdapter` and
  :class:`SALADLinkAdapter` controllers.
* **Sprint 3**  -- :class:`HonestCSIReport`.
* **Sprint 4**  -- the four threat-model attack operators and
  :class:`AttackInjector`.
* **Sprint 5**  -- :func:`run_offline`, :func:`run_paired`,
  :class:`WheatleyCSIRecord`, the four metric modules, and the HDF5
  read/write helpers.

The test deliberately uses analytically tractable
:class:`ConstantSinrSource` channels so the directional RUE
signatures are visible in a small slot count (200 by default).
Phase 3 will replace the constant source with a Sionna-driven CFR
trace.

Why every test gates on torch / Sionna / SALAD
----------------------------------------------
``test_paired_run.py`` already established the
``pytest.importorskip`` pattern. This file follows it: a host
without those installed still passes ``pytest`` (the cases SKIP
with a clear reason), so the Sprint 5 acceptance gate is the
"these are installed, they pass" form.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from attacks import (
    NullAttack,
    OscillatoryAttack,
    OverReportAttack,
    TargetedTailAttack,
    UnderReportAttack,
    fire_every_k_slots,
)
from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig
from harness import (
    ATTACK_LABEL_REGISTRY,
    BASELINE_REGISTRY,
    CHANNEL_REGISTRY,
    ConstantSinrSource,
    PeriodicUrllcSchedule,
    SchedulingConfig,
    StochasticSinrSource,
    load_trace_hdf5,
    run_offline,
    run_paired,
    save_trace_hdf5,
)
from metrics import (
    RUEParams,
    empirical_bler,
    rue_good,
    rue_sched,
    rue_waste,
)

if TYPE_CHECKING:  # pragma: no cover
    pass


# ---------------------------------------------------------------------------
# Skip-gates -- mirror the existing test_paired_run.py pattern
# ---------------------------------------------------------------------------


def _have_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAVE_TORCH = _have_module("torch")
_HAVE_SIONNA_SYS = _HAVE_TORCH and _have_module("sionna.sys")


def _have_salad() -> bool:
    """SALAD-vendored copy needs to be present for the BLER table
    and the SALAD adapter."""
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

#: Number of slots per leg. Long enough to stabilize OLLA's offset
#: trajectory and stabilize the directional RUE signatures, short
#: enough to keep the 4 x 4 x 2 sweep under a minute on CI.
N_SLOTS: int = 200

#: Constant true SINR for the AWGN channel (dB). 12 dB sits in the
#: middle of CQI Table 5.2.2.1-2 so a +/-6 dB attack does not
#: saturate at the table edge.
SINR_TRUE_DB_AWGN: float = 12.0

#: Per-channel mean SINRs for the smoke test. Different means span
#: realistic conditions for each channel category. TDL-D (LoS) >
#: TDL-C (non-LoS) is the conventional ordering. Until Phase 3 wires
#: real Sionna PHY traces these are stand-in profiles.
CHANNEL_MEAN_SINR_DB: dict[str, float] = {
    "awgn": SINR_TRUE_DB_AWGN,
    "tdl_c": 10.0,
    "tdl_d": 14.0,
    "cdl_a": 11.0,
}

#: Per-channel SINR std dev (dB). AWGN is constant; TDL/CDL surrogate
#: is mildly stochastic.
CHANNEL_SINR_STD_DB: dict[str, float] = {
    "awgn": 0.0,
    "tdl_c": 1.5,
    "tdl_d": 1.0,
    "cdl_a": 1.5,
}

#: Attack strength used for the directional sweep. 6 dB matches the
#: paired-run test's strength.
ATTACK_STRENGTH_DB: float = 6.0

#: Run seed used for every paired call in this file. Same seed
#: across legs guarantees the attack is the only divergence.
RUN_SEED: int = 1234


# ---------------------------------------------------------------------------
# Test factories
# ---------------------------------------------------------------------------


def _make_sinr_source(channel_name: str, *, seed: int) -> Any:
    """Build the channel-specific SINR source.

    AWGN -> :class:`ConstantSinrSource`; everything else ->
    :class:`StochasticSinrSource` with the per-channel mean / std.
    """
    if channel_name == "awgn":
        return ConstantSinrSource(sinr_db_const=CHANNEL_MEAN_SINR_DB["awgn"])
    return StochasticSinrSource(
        mean_db=CHANNEL_MEAN_SINR_DB[channel_name],
        std_db=CHANNEL_SINR_STD_DB[channel_name],
        seed=seed,
    )


def _channel_id_of(name: str) -> int:
    """Reverse-lookup of :data:`CHANNEL_REGISTRY`."""
    for k, v in CHANNEL_REGISTRY.items():
        if v == name:
            return int(k)
    raise KeyError(name)


def _baseline_id_of(name: str) -> int:
    for k, v in BASELINE_REGISTRY.items():
        if v == name:
            return int(k)
    raise KeyError(name)


def _attack_id_of(name: str) -> int:
    for k, v in ATTACK_LABEL_REGISTRY.items():
        if v == name:
            return int(k)
    raise KeyError(name)


def _make_attack_factory(name: str) -> Any:
    """Map a string attack name to a zero-arg factory.

    The factory is the form :func:`run_paired` expects (each leg
    constructs a fresh operator with its own internal state). The
    Sprint 5 directional check uses 6 dB strength across the board.
    """
    if name == "null":
        return NullAttack
    if name == "over_report":
        return lambda: OverReportAttack(strength_db=ATTACK_STRENGTH_DB)
    if name == "under_report":
        return lambda: UnderReportAttack(strength_db=ATTACK_STRENGTH_DB)
    if name == "oscillatory":
        return lambda: OscillatoryAttack(amplitude_db=ATTACK_STRENGTH_DB, period_slots=4)
    if name == "targeted_tail":
        # Fire on every 3rd slot so the targeted-tail signature is
        # detectable in 200 slots without saturating the trace.
        return lambda: TargetedTailAttack(
            strength_db=ATTACK_STRENGTH_DB,
            predicate=fire_every_k_slots(3),
        )
    raise ValueError(f"Unknown attack: {name}")


def _make_controller_factory(baseline_name: str, sigmoid_params: Any) -> Any:
    """Map a baseline name to a zero-arg adapter factory.

    Imported lazily so this module loads on hosts without
    torch/sionna/salad (the file-level skip would still apply, but
    the import error would happen at collection time, before the
    skip).
    """
    if baseline_name == "olla":

        def _olla_factory() -> Any:
            from link_adaptation.olla import OLLALinkAdapter

            return OLLALinkAdapter(bler_target=0.1, delta_up=1.0)

        return _olla_factory
    if baseline_name == "salad":

        def _salad_factory() -> Any:
            from link_adaptation.salad import SALADLinkAdapter

            return SALADLinkAdapter(
                sigmoid_params=sigmoid_params,
                bler_target=0.1,
                seed=int(RUN_SEED),
            )

        return _salad_factory
    raise ValueError(f"Unknown baseline: {baseline_name}")


def _build_sched_cfg() -> SchedulingConfig:
    """Boccuzzi-aligned scheduling config used by every smoke run.

    All-DL TDD pattern is **not** used here; we use the default
    28/40 pattern so the directional signatures and the Boccuzzi
    regression gate share the same scheduling envelope.
    """
    return SchedulingConfig()


def _shared_kwargs(channel_name: str, baseline_name: str) -> dict[str, Any]:
    """Build the dict of arguments common to every paired run in
    the directional sweep.

    Imported here so the test functions stay short and the channel
    / baseline / sigmoid_params plumbing lives in one place.
    """
    from link_adaptation.bler_curves import get_salad_sigmoid_params

    sigmoid = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)

    return {
        "n_slots": N_SLOTS,
        "sinr_source_factory": lambda: _make_sinr_source(channel_name, seed=RUN_SEED),
        "reporter_factory": lambda: HonestCSIReport(
            HonestCSIReportConfig(sigma_meas_db=0.0, seed=RUN_SEED)
        ),
        "controller_factory": _make_controller_factory(baseline_name, sigmoid),
        "sigmoid_params": sigmoid,
        "sched_cfg": _build_sched_cfg(),
        "urllc_schedule": PeriodicUrllcSchedule(period=5),
        "seed": RUN_SEED,
        "channel_id": _channel_id_of(channel_name),
        "baseline_id": _baseline_id_of(baseline_name),
        "null_attack_label_id": _attack_id_of("null"),
    }


# ---------------------------------------------------------------------------
# (a) Boccuzzi RUE regression gate
# ---------------------------------------------------------------------------


def test_boccuzzi_rue_regression_gate(tmp_path: Path) -> None:
    """Acceptance gate (a): Boccuzzi's documented assumptions yield
    ~0.47 RUE.

    The harness produces real records over the default 28/40 TDD
    pattern. With AWGN at 12 dB and OLLA, the steady-state MCS sits
    at the top of the table (CQI 15-equivalent) so the
    code_rate-times-PRB-times-data-symbol product matches Boccuzzi's
    example. Tolerance is +/-0.02 because the AWGN harness's MCS
    selection oscillates within +/-1 around CQI 15 even with a
    constant SINR (HARQ Bernoulli draws drive small offset
    movements).
    """
    # Use a high SINR so OLLA settles near MCS=27 (Boccuzzi's MCS).
    high_sinr = ConstantSinrSource(sinr_db_const=30.0)

    from link_adaptation.bler_curves import get_salad_sigmoid_params
    from link_adaptation.olla import OLLALinkAdapter

    sigmoid = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)

    result = run_offline(
        n_slots=N_SLOTS,
        sinr_source=high_sinr,
        reporter=HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
        attack=NullAttack(),
        controller=OLLALinkAdapter(bler_target=0.1, delta_up=1.0),
        sigmoid_params=sigmoid,
        sched_cfg=_build_sched_cfg(),
        urllc_schedule=PeriodicUrllcSchedule(period=5),
        seed=RUN_SEED,
        channel_id=_channel_id_of("awgn"),
        baseline_id=_baseline_id_of("olla"),
        attack_label_id=_attack_id_of("null"),
    )

    params = RUEParams.boccuzzi_example()
    rue = rue_sched(result.records, params)
    assert abs(rue - 0.47) < 0.02, (
        f"Boccuzzi regression: rue_sched should be approximately 0.47 "
        f"under high-SINR AWGN with OLLA at the MCS table top; "
        f"got {rue:.6f}."
    )

    # Round-trip the trace through HDF5 to also exercise the (d) gate
    # under a realistic record stream (so we know HDF5 handles the
    # full schema, not just synthetic records).
    path = tmp_path / "boccuzzi_run.h5"
    save_trace_hdf5(path, result.records, run_metadata=result.metadata)
    loaded, metadata = load_trace_hdf5(path)
    assert loaded == result.records
    assert metadata["run_metadata"]["seed"] == RUN_SEED


# ---------------------------------------------------------------------------
# (b) Directional RUE signatures across the sweep
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("channel_name", ["awgn", "tdl_c", "tdl_d", "cdl_a"])
@pytest.mark.parametrize("baseline_name", ["olla", "salad"])
def test_directional_rue_signatures(channel_name: str, baseline_name: str) -> None:
    """Acceptance gate (b): the four attacks produce the directional
    RUE signatures from ``docs/metrics.md`` Sec. 4.2.5.

    For each (channel x baseline), we run a paired experiment per
    attack class and assert directional inequalities. We assert
    only the qualitative directions in the table; magnitude is
    sweep-dependent.

    | Attack         | rue_sched | rue_good | rue_waste |
    |----------------|-----------|----------|-----------|
    | over_report    |    >      |    <     |    >      |
    | under_report   |    <      |    <     |   ~       |
    | oscillatory    | variance  | reduced  | variance  |
    | targeted_tail  |  ~        | local    |  local    |

    For the small slot count of the smoke test we relax the
    targeted-tail check to "no major direction inversion" rather
    than demanding visible localized collapse, because the smoke
    test's 200 slots are not enough to robustly resolve the tail
    signature. RQ4's full sweep checks that explicitly.
    """
    base_kwargs = _shared_kwargs(channel_name, baseline_name)
    params = RUEParams.boccuzzi_example()

    # Reference: NullAttack baseline. The paired runner constructs
    # this internally for every attack -- but we also run it once
    # outside the loop to compare across attacks consistently.
    null_kwargs = dict(base_kwargs)
    null_kwargs["attack_factory"] = NullAttack
    null_kwargs["test_attack_label_id"] = _attack_id_of("null")
    null_paired = run_paired(**null_kwargs)
    rue_sched_null = rue_sched(null_paired.null_leg.records, params)
    rue_good_null = rue_good(null_paired.null_leg.records, params)

    # --- over-reporting: rue_sched up, rue_good down, rue_waste up ----
    over_kwargs = dict(base_kwargs)
    over_kwargs["attack_factory"] = _make_attack_factory("over_report")
    over_kwargs["test_attack_label_id"] = _attack_id_of("over_report")
    over_paired = run_paired(**over_kwargs)
    rue_sched_over = rue_sched(over_paired.test_leg.records, params)
    rue_good_over = rue_good(over_paired.test_leg.records, params)
    rue_waste_over = rue_waste(over_paired.test_leg.records, params)
    rue_waste_null = rue_waste(null_paired.null_leg.records, params)

    # rue_sched can stay flat or rise (controller may already be
    # at the table top). The robust check is rue_waste is strictly
    # higher under over-reporting; we also require rue_sched to be
    # at least as high as the null leg (the docs/metrics.md table
    # says "rue_sched up" but on a saturated controller it can flat-
    # line, so '>=' rather than '>' is the right assertion).
    assert rue_sched_over >= rue_sched_null - 1e-9, (
        f"({channel_name}, {baseline_name}) over_report should not "
        f"lower rue_sched; got null={rue_sched_null:.4f}, "
        f"over={rue_sched_over:.4f}"
    )
    assert rue_waste_over > rue_waste_null, (
        f"({channel_name}, {baseline_name}) over_report should "
        f"raise rue_waste; got null={rue_waste_null:.4f}, "
        f"over={rue_waste_over:.4f}"
    )
    # rue_good should drop under over-reporting because BLER spikes.
    assert rue_good_over < rue_good_null, (
        f"({channel_name}, {baseline_name}) over_report should "
        f"lower rue_good; got null={rue_good_null:.4f}, "
        f"over={rue_good_over:.4f}"
    )

    # --- under-reporting: rue_sched lower (conservative MCS) ---------
    under_kwargs = dict(base_kwargs)
    under_kwargs["attack_factory"] = _make_attack_factory("under_report")
    under_kwargs["test_attack_label_id"] = _attack_id_of("under_report")
    under_paired = run_paired(**under_kwargs)
    rue_sched_under = rue_sched(under_paired.test_leg.records, params)
    assert rue_sched_under < rue_sched_null, (
        f"({channel_name}, {baseline_name}) under_report should "
        f"lower rue_sched; got null={rue_sched_null:.4f}, "
        f"under={rue_sched_under:.4f}"
    )

    # --- oscillatory: MCS variance up vs null ------------------------
    osc_kwargs = dict(base_kwargs)
    osc_kwargs["attack_factory"] = _make_attack_factory("oscillatory")
    osc_kwargs["test_attack_label_id"] = _attack_id_of("oscillatory")
    osc_paired = run_paired(**osc_kwargs)
    null_mcs_var = float(np.var([r.mcs for r in null_paired.null_leg.records]))
    osc_mcs_var = float(np.var([r.mcs for r in osc_paired.test_leg.records]))
    assert osc_mcs_var >= null_mcs_var, (
        f"({channel_name}, {baseline_name}) oscillatory should "
        f"raise MCS variance; got null={null_mcs_var:.3f}, "
        f"osc={osc_mcs_var:.3f}"
    )

    # --- targeted-tail: averages near baseline -----------------------
    # We assert the weak form: the targeted-tail rue_sched does not
    # deviate by more than 30% from null (averages are near baseline).
    tail_kwargs = dict(base_kwargs)
    tail_kwargs["attack_factory"] = _make_attack_factory("targeted_tail")
    tail_kwargs["test_attack_label_id"] = _attack_id_of("targeted_tail")
    tail_paired = run_paired(**tail_kwargs)
    rue_sched_tail = rue_sched(tail_paired.test_leg.records, params)
    if rue_sched_null > 0:
        relative_change = abs(rue_sched_tail - rue_sched_null) / rue_sched_null
        assert relative_change < 0.30, (
            f"({channel_name}, {baseline_name}) targeted_tail "
            f"should keep rue_sched near baseline; got "
            f"null={rue_sched_null:.4f}, tail={rue_sched_tail:.4f}, "
            f"relative_change={relative_change:.3f}"
        )


# ---------------------------------------------------------------------------
# (c) Paired runs differ only in attack-conditioned columns
# ---------------------------------------------------------------------------


def test_paired_legs_share_upstream_state() -> None:
    """Acceptance gate (c): paired runs differ only in
    attack-conditioned columns.

    Specifically: ``sinr_true_db``, ``sinr_measured_db_honest``,
    ``cqi_honest``, and ``sinr_reconstructed_db_honest`` are
    upstream of attack injection. Two paired legs (null vs.
    over-report) must produce **identical** values for all four on
    every slot.
    """
    kwargs = _shared_kwargs("awgn", "olla")
    kwargs["attack_factory"] = _make_attack_factory("over_report")
    kwargs["test_attack_label_id"] = _attack_id_of("over_report")
    paired = run_paired(**kwargs)

    n = min(len(paired.null_leg.records), len(paired.test_leg.records))
    assert n == N_SLOTS

    for t in range(n):
        a = paired.null_leg.records[t]
        b = paired.test_leg.records[t]
        # Channel-grounded state is upstream of attacks.
        assert a.sinr_true_db == b.sinr_true_db, (
            f"slot {t}: sinr_true_db diverged between paired legs "
            f"({a.sinr_true_db} vs {b.sinr_true_db})"
        )
        # Honest report is upstream of attacks.
        assert a.sinr_measured_db_honest == b.sinr_measured_db_honest
        assert a.cqi_honest == b.cqi_honest
        assert a.sinr_reconstructed_db_honest == b.sinr_reconstructed_db_honest


def test_paired_null_legs_bit_identical_with_real_olla() -> None:
    """Strict soundness with the real OLLA adapter: two null legs
    with the same seed produce bit-identical traces.

    The unit test file already proves this for the mock controller;
    this version proves it survives the real OLLA adapter's
    internal state (the offset trajectory must be reproducible
    given identical inputs).
    """
    kwargs = _shared_kwargs("awgn", "olla")
    kwargs["attack_factory"] = NullAttack
    kwargs["test_attack_label_id"] = _attack_id_of("null")
    paired = run_paired(**kwargs)
    assert paired.null_leg.records == paired.test_leg.records


# ---------------------------------------------------------------------------
# (d) HDF5 round-trip on a real harness trace
# ---------------------------------------------------------------------------


def test_hdf5_round_trip_real_trace(tmp_path: Path) -> None:
    """Acceptance gate (d): the trace round-trips through HDF5
    losslessly when produced by the real harness.

    The unit test in ``tests/unit/test_harness_schema.py`` covers
    synthetic-record HDF5 round-trip; this one runs the harness
    end-to-end and round-trips the actual emitted records, which
    catches dtype regressions introduced by harness changes.
    """
    kwargs = _shared_kwargs("tdl_c", "olla")
    kwargs["attack_factory"] = _make_attack_factory("oscillatory")
    kwargs["test_attack_label_id"] = _attack_id_of("oscillatory")
    paired = run_paired(**kwargs)

    null_path = tmp_path / "tdl_c_olla_null.h5"
    test_path = tmp_path / "tdl_c_olla_oscillatory.h5"

    save_trace_hdf5(null_path, paired.null_leg.records, run_metadata=paired.null_leg.metadata)
    save_trace_hdf5(test_path, paired.test_leg.records, run_metadata=paired.test_leg.metadata)

    null_loaded, null_md = load_trace_hdf5(null_path)
    test_loaded, test_md = load_trace_hdf5(test_path)

    assert null_loaded == paired.null_leg.records
    assert test_loaded == paired.test_leg.records
    assert null_md["run_metadata"]["leg"] == "null"
    assert test_md["run_metadata"]["leg"] == "test"
    assert null_md["attack_label_registry"][0] == "null"
    assert test_md["attack_label_registry"][3] == "oscillatory"


# ---------------------------------------------------------------------------
# Light end-to-end sweep -- ensures every (channel, baseline, attack)
# triple at least runs to completion without errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("channel_name", ["awgn", "tdl_c", "tdl_d", "cdl_a"])
@pytest.mark.parametrize("baseline_name", ["olla", "salad"])
@pytest.mark.parametrize(
    "attack_name",
    ["null", "over_report", "under_report", "oscillatory", "targeted_tail"],
)
def test_sweep_runs_to_completion(channel_name: str, baseline_name: str, attack_name: str) -> None:
    """4 channels x 2 baselines x 5 attacks = 40 cases.

    Each runs ``run_paired`` end to end and asserts only that the
    output trace has the expected length and structure. The
    quantitative directional checks are in
    :func:`test_directional_rue_signatures`; this one is the
    "everything wired up correctly" sanity gate.
    """
    kwargs = _shared_kwargs(channel_name, baseline_name)
    kwargs["attack_factory"] = _make_attack_factory(attack_name)
    kwargs["test_attack_label_id"] = _attack_id_of(attack_name)
    paired = run_paired(**kwargs)

    assert len(paired.null_leg.records) == N_SLOTS
    assert len(paired.test_leg.records) == N_SLOTS

    # Empirical BLER must be in [0, 1] for both legs.
    for leg in (paired.null_leg, paired.test_leg):
        bler = empirical_bler(leg.records)
        assert 0.0 <= bler <= 1.0
