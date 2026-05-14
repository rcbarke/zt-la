"""Phase 4 Sprint 9.7 Phase B -- SALAD HARQ-feedback-pairing diagnostic.

Why this exists
---------------
Sprint 9.7 Finding 2 attributed vanilla SALAD's degraded null-leg
BLER to the ``StudentSINREstimator`` not converging at
``learning_rate_init=1.0``. The companion script
``diagnose_salad_student_convergence.py`` refutes that RCA: fed a
correctly paired ``(is_nack, mcs)`` stream, the real vendored
estimator closes ~95% of the cold-start gap in a 140-slot run. The
estimator mechanism is fine.

The actual defect is at the adapter/harness boundary, in
``src/link_adaptation/salad.py``. The closing-the-loop offline
runner delivers a transmission's HARQ outcome on the *following*
slot via ``state.last_harq_feedback`` (a delta=1 carry), and
overwrites it with MISSING (-1) once that slot is stepped. When the
following slot is a non-DL ("S"/"U") TDD slot, ``select_mcs`` took
an early-return that *discarded* ``harq_feedback`` -- so the HARQ
outcome of the LAST DL slot of every TDD period was lost.

Two source facts make that fatal:

  * ``SALAD.__call__`` (third_party/salad/algos/template.py:174)
    maintains ``mcs_unackned`` as ``mcs_unackned[len(is_nack):] +
    [mcs]`` -- it pops ``len(is_nack)`` entries and appends one. A
    call with ``is_nack == []`` (what a dropped outcome leaves the
    next DL slot with) appends WITHOUT popping, so the FIFO grows by
    one every TDD period.
  * ``SALAD._process_harq_feedback`` (algos/salad.py:98) pairs the
    feedback with ``mcs_unackned[:len(is_nack)]`` -- the OLDEST
    entries. Once the FIFO has desynced, every HARQ outcome SALAD
    processes is attributed to a progressively staler MCS; the
    student-SINR gradient and the bias-score history are computed
    against the wrong sigmoid.

The Sprint 9.7 fix consumes the carried HARQ on non-scheduled slots
(running only the feedback half of ``SALAD.__call__`` and popping
the resolved entry) instead of dropping it.

What this script does
---------------------
It drives the *genuine* ``SALADLinkAdapter`` / ``SALADCQILinkAdapter``
-- whatever code is currently in the tree -- through the offline
runner's real 28D/1S/11U TDD pattern with a faithful delta=1 HARQ
carry, and reports SALAD's ``mcs_unackned`` FIFO depth slot by slot
plus the HARQ-delivery accounting. Alongside it runs a ``legacy``
reference: a local model of the pre-fix drop-behaviour (raw SALAD,
per-period last-DL outcome discarded) so the broken-vs-fixed
contrast is visible on a single machine regardless of which code
the tree currently has.

  * If the tree still has the bug, the ``observed`` rows match the
    ``legacy`` reference: FIFO depth climbs 1 -> 2 -> 3 ... and the
    verdict is FAIL.
  * If the tree has the Sprint 9.7 fix, the ``observed`` FIFO stays
    pinned at 1, every DL transmission's HARQ reaches SALAD exactly
    once, and the verdict is PASS.

Dependency-light: needs ``torch`` and the vendored SALAD source --
both present in the ``wheatley-csi`` env -- but NOT Sionna, no GPU,
no LFS-pulled shards. It is the fast companion to the in-harness
confirmation path (a full-runner re-trace, which this script cannot
do and which is still required -- see the verdict's next-step note).

Run
---
::

    python scripts/infra/diagnose_salad_harq_pairing.py
    python scripts/infra/diagnose_salad_harq_pairing.py --n-total-slots 400
    python scripts/infra/diagnose_salad_harq_pairing.py \\
        --output results/rq1/salad_harq_pairing.json

Exit codes: 0 = both adapters PASS (FIFO bounded, no dropped HARQ);
1 = at least one adapter FAILs (the bug is present in the tree);
2 = could not import torch or the vendored SALAD source.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# The offline runner's TDD slot pattern -- see
# src/harness/offline_runner.py SchedulingConfig.tdd_pattern. 28 DL +
# 1 special + 11 UL, period 40. The SALAD adapter is invoked-with-
# effect only on the "D" slots; the runner carries MISSING (-1) on
# every non-DL slot.
_TDD_PATTERN: tuple[str, ...] = ("D",) * 28 + ("S",) + ("U",) * 11
_DEFAULT_TOTAL_SLOTS = 200

# Sprint 9.7 claims base seed 17 (seeds 0-16 are claimed through
# Sprint 9.6). This script is read-only and writes no shard, but it
# uses 17 so the HARQ realisation is consistent with the seed the
# Phase B adapter wiring will claim.
_BASE_SEED = 17

# A benign constant true-SINR channel: high enough that ACKs dominate
# (so the FIFO-growth signal is not masked by estimator thrash) yet
# inside SALAD's sigmoid-table support. The pairing defect is
# structural -- it does not depend on the channel -- so a fixed
# constant channel keeps the diagnostic deterministic and fast.
_TRUE_SINR_DB = 18.0


def _load_salad() -> tuple[Any, Any]:
    """Import the vendored SALAD ``algos`` / ``utils`` via the same
    ``ctl._third_party`` entry point the adapter uses.
    """
    from ctl._third_party import import_salad

    return import_salad()


def _load_sigmoid_params() -> Any:
    """Load the canonical PDSCH / table=1 / CBS=2000 SALAD sigmoid
    params -- the configuration ``_build_controller`` and the other
    Sprint 9.x SALAD diagnostics use.
    """
    from link_adaptation.bler_curves import get_salad_sigmoid_params

    return get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)


def _true_bler(row: int, sinr_db: float, sigmoid_params: Any) -> float:
    """True BLER for one MCS row at one true SINR using SALAD's own
    sigmoid model -- ``1 - sigmoid((sinr - center) / scale)``.
    """
    center = float(sigmoid_params["center"][row])
    scale = float(sigmoid_params["scale"][row])
    z = (float(sinr_db) - center) / scale
    likelihood = 1.0 / (1.0 + np.exp(-z))
    return float(np.clip(1.0 - likelihood, 1e-16, 1.0 - 1e-16))


def _scheduled_mask(n: int) -> list[bool]:
    """Per-slot DL-scheduled mask for ``n`` slots of the TDD pattern."""
    return [_TDD_PATTERN[t % len(_TDD_PATTERN)] == "D" for t in range(n)]


# ----------------------------------------------------------------------
# Leg 1: the real adapter (whatever code is in the tree).
# ----------------------------------------------------------------------


def _run_real_adapter(
    adapter_name: str,
    salad_algos: Any,
    salad_utils: Any,
    sigmoid_params: Any,
    *,
    n_slots: int,
    seed: int,
) -> dict[str, Any]:
    """Drive the genuine ``SALADLinkAdapter`` / ``SALADCQILinkAdapter``
    through the TDD pattern with a faithful delta=1 HARQ carry.

    The carry exactly mirrors ``offline_runner.step()``: a DL slot
    produces a Bernoulli HARQ outcome that is delivered on the
    following slot via ``last_harq_feedback``; a non-DL slot carries
    MISSING (-1). ``num_allocated_re`` is non-zero only on DL slots,
    so the adapter's own scheduling guard decides what happens on the
    non-DL slots -- which is precisely the code path under test.
    """
    del salad_algos, salad_utils  # adapter imports SALAD itself
    import torch

    from link_adaptation.bler_curves import get_salad_sigmoid_params
    from link_adaptation.salad import SALADCQILinkAdapter, SALADLinkAdapter

    sp = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)
    if adapter_name == "salad":
        adapter = SALADLinkAdapter(sp, sinr_init_db=10.0, learning_rate_init=1.0, seed=seed)
    elif adapter_name == "salad_cqi":
        adapter = SALADCQILinkAdapter(sp, sinr_init_db=0.0, learning_rate_init=1.0, seed=seed)
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(f"unknown adapter_name {adapter_name!r}")

    harq_rng = np.random.default_rng(int(seed) + 10_000)
    scheduled = _scheduled_mask(n_slots)

    fifo_depth_at_dl: list[int] = []
    last_harq = -1
    n_dl = 0
    for t in range(n_slots):
        is_dl = scheduled[t]
        num_re = torch.tensor(100 if is_dl else 0)
        mcs_tensor = adapter.select_mcs(
            num_allocated_re=num_re,
            sinr_eff_db_reported=15.0,
            harq_feedback=torch.tensor(int(last_harq)),
        )
        if is_dl:
            n_dl += 1
            fifo_depth_at_dl.append(len(adapter._salad.mcs_unackned))
            mcs_row = int(adapter.last_mcs_row)
            bler = _true_bler(mcs_row, _TRUE_SINR_DB, sigmoid_params)
            decoded = bool(float(harq_rng.random()) >= bler)
            last_harq = 1 if decoded else 0
        else:
            # The runner overwrites last_harq_feedback with MISSING on
            # every non-DL slot, regardless of what the adapter did
            # with the value it was just handed.
            last_harq = -1
        del mcs_tensor

    n_harq_seen = int(adapter.n_acks_seen) + int(adapter.n_nacks_seen)
    return {
        "leg": "observed",
        "adapter": adapter_name,
        "seed": int(seed),
        "fifo_depth_at_dl": fifo_depth_at_dl,
        "fifo_depth_max": max(fifo_depth_at_dl) if fifo_depth_at_dl else 0,
        "fifo_depth_final": fifo_depth_at_dl[-1] if fifo_depth_at_dl else 0,
        "n_dl_slots": n_dl,
        "n_harq_outcomes_seen": n_harq_seen,
        "n_harq_outcomes_dropped": n_dl - n_harq_seen,
    }


# ----------------------------------------------------------------------
# Leg 2: the legacy (pre-fix) drop-behaviour, modelled on raw SALAD.
# ----------------------------------------------------------------------


def _run_legacy_reference(
    salad_algos: Any,
    salad_utils: Any,
    sigmoid_params: Any,
    *,
    n_slots: int,
    seed: int,
) -> dict[str, Any]:
    """Reproduce the pre-Sprint-9.7 adapter behaviour with raw SALAD.

    The pre-fix ``select_mcs`` early-returned on every non-scheduled
    slot WITHOUT consuming ``harq_feedback``. This leg models exactly
    that: the underlying ``SALAD`` controller is invoked only on DL
    slots, and the HARQ outcome carried into the first non-DL slot of
    each TDD period is silently discarded (the runner then clobbers
    the carry with MISSING). It is the broken-vs-fixed reference --
    no adapter, no torch, just the vendored ``SALAD`` core.
    """
    np.random.seed(int(seed))  # noqa: NPY002 -- mirrors SALADLinkAdapter
    harq_rng = np.random.default_rng(int(seed) + 10_000)

    student = salad_utils.StudentSINREstimator(
        bler_sigmoid_params=sigmoid_params,
        sinr_init=10.0,
        learning_rate_init=1.0,
    )
    salad = salad_algos.SALAD(
        bler_target=0.1,
        bler_sigmoid_params=sigmoid_params,
        sinr_estimator=student,
    )

    scheduled = _scheduled_mask(n_slots)
    fifo_depth_at_dl: list[int] = []
    n_dl = 0
    n_harq_seen = 0
    # last_harq_feedback as the runner carries it: -1 == MISSING,
    # 0 == NACK, 1 == ACK.
    last_harq = -1
    for t in range(n_slots):
        if not scheduled[t]:
            # Pre-fix adapter: early-return, harq_feedback dropped.
            last_harq = -1
            continue

        # Invert the carried HARQ to SALAD's is_nack, byte-identically
        # to SALADLinkAdapter._harq_to_is_nack_list (MISSING dropped).
        if last_harq == -1:
            is_nack_list: list[int] = []
        elif last_harq == 0:
            is_nack_list = [1]
        else:
            is_nack_list = [0]
        n_harq_seen += len(is_nack_list)

        mcs_row = int(salad(is_nack=is_nack_list))
        n_dl += 1
        fifo_depth_at_dl.append(len(salad.mcs_unackned))

        bler = _true_bler(mcs_row, _TRUE_SINR_DB, sigmoid_params)
        decoded = bool(float(harq_rng.random()) >= bler)
        last_harq = 1 if decoded else 0

    return {
        "leg": "legacy",
        "adapter": "salad",
        "seed": int(seed),
        "fifo_depth_at_dl": fifo_depth_at_dl,
        "fifo_depth_max": max(fifo_depth_at_dl) if fifo_depth_at_dl else 0,
        "fifo_depth_final": fifo_depth_at_dl[-1] if fifo_depth_at_dl else 0,
        "n_dl_slots": n_dl,
        "n_harq_outcomes_seen": n_harq_seen,
        "n_harq_outcomes_dropped": n_dl - n_harq_seen,
    }


# ----------------------------------------------------------------------
# Reporting.
# ----------------------------------------------------------------------


def _period_boundary_dl_indices(n_slots: int) -> list[int]:
    """DL-call indices that land on the first DL slot of each TDD
    period -- the calls where a pre-fix FIFO grows.
    """
    scheduled = _scheduled_mask(n_slots)
    period = len(_TDD_PATTERN)
    out: list[int] = []
    dl_idx = -1
    for t in range(n_slots):
        if scheduled[t]:
            dl_idx += 1
            if t % period == 0:
                out.append(dl_idx)
    return out


def _print_leg(result: dict[str, Any], boundary_idx: list[int]) -> None:
    """Print one leg's FIFO trajectory at the TDD-period boundaries."""
    depths = result["fifo_depth_at_dl"]
    cells = [f"p{pos}:{depths[bi]}" for pos, bi in enumerate(boundary_idx) if bi < len(depths)]
    trail = "  ".join(cells)
    verdict = "PASS" if result["fifo_depth_max"] <= 1 else "FAIL"
    print(
        f"  {result['leg']:<9} {result['adapter']:<10} "
        f"max_depth={result['fifo_depth_max']:<3d} "
        f"final={result['fifo_depth_final']:<3d} "
        f"harq_seen={result['n_harq_outcomes_seen']:>3d}/"
        f"{result['n_dl_slots']:<3d} "
        f"dropped={result['n_harq_outcomes_dropped']:<3d} [{verdict}]"
    )
    print(f"            FIFO depth at period starts: {trail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "SALAD HARQ-feedback-pairing diagnostic (Sprint 9.7 Phase B). "
            "Drives the real SALAD adapters through the offline runner's "
            "TDD pattern and reports mcs_unackned FIFO growth."
        )
    )
    parser.add_argument(
        "--n-total-slots",
        type=int,
        default=_DEFAULT_TOTAL_SLOTS,
        help=(
            "Total TDD slots to drive (default 200 == one offline-runner shard == 5 TDD periods)."
        ),
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=3,
        help="Number of HARQ seeds, base seed 17 (default 3).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for a JSON report.",
    )
    args = parser.parse_args(argv)

    try:
        import torch  # noqa: F401 -- availability probe
    except ImportError:
        print(
            "ERROR: torch is not importable. This diagnostic exercises the "
            "real SALAD adapters, which need torch (present in the "
            "wheatley-csi env). Activate it and retry.",
            file=sys.stderr,
        )
        return 2

    try:
        salad_algos, salad_utils = _load_salad()
        sigmoid_params = _load_sigmoid_params()
    except Exception as exc:  # report-and-exit on any load failure
        print(
            f"ERROR: could not load the vendored SALAD source: {exc}",
            file=sys.stderr,
        )
        return 2

    n_slots = int(args.n_total_slots)
    seeds = [_BASE_SEED + i for i in range(int(args.n_seeds))]
    boundary_idx = _period_boundary_dl_indices(n_slots)
    n_dl_total = sum(_scheduled_mask(n_slots))

    print("=" * 88)
    print("SALAD HARQ-feedback-pairing diagnostic (Sprint 9.7 Phase B)")
    print(
        f"  TDD pattern: 28D/1S/11U (period {len(_TDD_PATTERN)})   "
        f"total slots: {n_slots}   DL slots: {n_dl_total}"
    )
    print(
        f"  HARQ seeds: {seeds[0]}..{seeds[-1]} ({len(seeds)})   "
        f"true SINR: constant {_TRUE_SINR_DB:.1f} dB"
    )
    print(
        "  'observed' = the real adapter in this tree; 'legacy' = a "
        "model of the pre-fix drop-behaviour."
    )
    print(
        "  Healthy FIFO depth is 1 at every period start. Pre-fix it "
        "climbs 1,2,3,... (one dropped HARQ per period)."
    )
    print("=" * 88)

    all_results: list[dict[str, Any]] = []
    legacy_fail = False
    observed_fail = False

    # Legacy reference (raw SALAD; one seed is representative -- the
    # growth is structural, not stochastic -- but we run all seeds for
    # parity with the observed legs).
    print("\nlegacy reference (pre-Sprint-9.7 drop-behaviour, raw SALAD core)")
    print("-" * 88)
    for seed in seeds:
        r = _run_legacy_reference(
            salad_algos, salad_utils, sigmoid_params, n_slots=n_slots, seed=seed
        )
        all_results.append(r)
        _print_leg(r, boundary_idx)
        if r["fifo_depth_max"] > 1:
            legacy_fail = True

    # Observed: the genuine adapters as currently coded.
    for adapter_name in ("salad", "salad_cqi"):
        print(f"\nobserved -- {adapter_name} (genuine adapter in this tree)")
        print("-" * 88)
        for seed in seeds:
            r = _run_real_adapter(
                adapter_name,
                salad_algos,
                salad_utils,
                sigmoid_params,
                n_slots=n_slots,
                seed=seed,
            )
            all_results.append(r)
            _print_leg(r, boundary_idx)
            if r["fifo_depth_max"] > 1:
                observed_fail = True

    # ------------------------------------------------------------------
    # Verdict.
    # ------------------------------------------------------------------
    print()
    print("VERDICT")
    print("-" * 88)
    if observed_fail:
        print(
            "  FAIL: the SALAD adapter(s) in this tree DROP the HARQ outcome "
            "of the last DL slot of every TDD period. SALAD's mcs_unackned "
            "FIFO grows without bound and _process_harq_feedback pairs every "
            "later outcome with a progressively staler MCS. This is the "
            "Sprint 9.7 Phase B root cause -- the defect is the adapter's "
            "non-scheduled-slot HARQ handling in src/link_adaptation/"
            "salad.py, NOT the StudentSINREstimator learning rate."
        )
        print(
            "  FIX: on a non-scheduled slot, consume the carried HARQ -- run "
            "only the feedback half of SALAD.__call__ (_process_harq_feedback "
            "+ pop the resolved mcs_unackned entry) -- instead of "
            "early-returning. No new MCS is selected or appended; nothing is "
            "transmitted on a non-scheduled slot."
        )
    else:
        print(
            "  PASS: the SALAD adapter(s) in this tree consume the carried "
            "HARQ on non-scheduled slots. mcs_unackned stays pinned at depth "
            "1 across every TDD period and every DL transmission's HARQ "
            "outcome reaches SALAD exactly once -- compare the 'observed' "
            "rows against the 'legacy' reference above to see the defect "
            "that was fixed."
        )
    if legacy_fail:
        print(
            "  (The 'legacy' reference FAILs as expected -- it is the "
            "pre-fix behaviour, included as the broken-vs-fixed contrast.)"
        )
    print()
    print(
        "  This diagnostic isolates the adapter/harness FIFO contract. It "
        "does NOT prove the in-harness BLER magnitude -- for that, re-trace\n"
        "  a failing cell with the full Sionna runner and compare the "
        "SALAD null-leg BLER before/after the fix:\n"
        "    python scripts/01_generate_wheatley_csi.py <failing-cell> "
        "--baseline salad\n"
        "  and inspect results/rq1/salad_trace_<channel>.json. The pairing "
        "fix changes SALAD and SALAD-CQI outputs, so their Phase 3/4\n"
        "  baseline shards and any gate pinned to the pre-fix numbers need "
        "regeneration (OLLA is untouched -- separate adapter, separate gate)."
    )

    if args.output is not None:
        payload = {
            "sprint": "9.7-phase-b",
            "diagnostic": "salad_harq_pairing",
            "tdd_pattern": "".join(_TDD_PATTERN),
            "n_total_slots": n_slots,
            "n_dl_slots": n_dl_total,
            "seeds": seeds,
            "true_sinr_db": _TRUE_SINR_DB,
            "observed_fail": observed_fail,
            "legacy_fail": legacy_fail,
            "results": all_results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote JSON report to {args.output}")

    return 1 if observed_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
