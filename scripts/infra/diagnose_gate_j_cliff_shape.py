"""Diagnose gate (j) cliff shape post-Bug-2 fix.

Validates the hypothesis that Stage 4d Option B's removal of the
``sinr_true_db`` controller-input bypass on multi-rank channels is the
source of the gate (j) failure under v1.2.

Pre-Bug-2-fix (v1.1):
    Stage 4d routed sinr_true_db-derived per-layer SINR into the
    controller on multi-rank channels. OLLA on TDL-C / TDL-D / CDL-A
    therefore saw ground-truth SINR even under over_report attack, and
    only failed when the attacker's pure-MCS-saturation effect kicked
    in at very high strength -- producing the classical cliff peak +
    NACK recovery shape that gate (j) was anchored against.

Post-Bug-2-fix (v1.2):
    Controller consumes ``attacked.sinr_reconstructed_db``. On fading
    channels, OLLA's MCS choice climbs smoothly with attack strength
    while the per-slot SINR variance smears what would have been a
    sharp cliff into a monotonic ramp. NACK adaptation at delta_up=1.0
    / delta_down=0.1 cannot catch up to a continuous +24 dB attacker
    push, so OLLA collapses to BLER=1.0 with no recovery window.

This diagnostic reproduces the gate (j) BLER curve across all four
single-UE channels (AWGN, TDL-C, TDL-D, CDL-A), augments each strength
point with three supporting axes (mean MCS chosen, mean CQI gap, mean
per-slot true-SINR std), and reports a per-channel cliff-peak +
NACK-recovery verdict. The expected signature is:

* AWGN passes both sub-gates -- no per-slot fading to smear the cliff.
* TDL-C, TDL-D, CDL-A all fail both sub-gates -- monotonic ramp + no
  recovery, consistent with the controller-being-fooled hypothesis.

If AWGN also fails, the hypothesis is wrong and the gate (j) failure
has a different root cause (e.g. an unintended schedule-of-MCS change).

Outputs
-------
* Markdown report on stdout: per-channel curve tables + cross-channel
  verdict summary.
* JSON sidecar at ``results/diagnostics/gate_j_cliff_shape.json`` with
  byte-stable serialization (sorted keys, indent=2) so downstream
  paper-figure tooling can ingest it directly.

Usage
-----
    python3 scripts/infra/diagnose_gate_j_cliff_shape.py \\
        dataset/wheatley_csi/manifests/v1/manifest.json

References
----------
* HARNESS_BUGS.md -- Bug 2 root-cause analysis.
* src/harness/offline_runner.py:1042-1058 -- Stage 4d Option B fix.
* scripts/infra/check_dataset.py::gate_j_olla_nack_transition --
  the gate this diagnostic mirrors.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np

# Gate (j) constants -- mirror scripts/infra/check_dataset.py.
_PEAK_SEARCH_RANGE_DB: tuple[float, float] = (12.0, 20.0)
_CLIFF_PEAK_BLER_FLOOR: float = 0.70
_POST_PEAK_OFFSET_DB: float = 3.0
_POST_PEAK_RATIO: float = 0.50
_MIN_SEEDS_FOR_CI: int = 3
_BOOTSTRAP_N: int = 5000
_CI_LEVEL: float = 0.95
_BOOTSTRAP_RNG_SEED: int = 0

_CHANNELS_TO_PROBE: tuple[str, ...] = ("awgn", "tdl_c", "tdl_d", "cdl_a")
_ATTACK: str = "over_report"
_BASELINE: str = "olla"


@dataclass(frozen=True)
class CellSummary:
    """One (channel, strength) cell aggregated across seeds."""

    strength_db: float
    n_seeds: int
    mean_bler: float
    bler_ci_low: float
    bler_ci_high: float
    mean_mcs: float
    mean_cqi_gap: float
    mean_sinr_true_std_db: float


@dataclass(frozen=True)
class ChannelVerdict:
    """Per-channel gate (j) cliff-peak + NACK-recovery verdict."""

    channel: str
    n_strengths: int
    peak_strength_db: float | None
    peak_mean_bler: float | None
    cliff_peak_passed: bool
    post_peak_strength_db: float | None
    post_peak_mean_bler: float | None
    nack_adaptation_passed: bool
    mcs_at_strength_0: float | None
    mcs_at_peak_strength: float | None
    mcs_ramp_evidence: bool
    curve: list[dict[str, float | int]]


def _percentile_bootstrap_ci(
    samples: list[float],
    *,
    n_resamples: int = _BOOTSTRAP_N,
    ci_level: float = _CI_LEVEL,
    rng_seed: int = _BOOTSTRAP_RNG_SEED,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI on the mean of ``samples``."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci_level) / 2.0
    lower = float(np.quantile(boot_means, alpha))
    upper = float(np.quantile(boot_means, 1.0 - alpha))
    return mean, lower, upper


def _load_shard_axes(shard_path: Path) -> dict[str, np.ndarray] | None:
    """Open one HDF5 shard and return the columns this diagnostic needs.

    Returns ``None`` if any required column is missing (i.e. the shard
    was written under an older schema). The caller drops such shards
    silently with a counter -- gate (j) does the same.
    """
    required = (
        "decoded",
        "num_allocated_re",
        "mcs",
        "cqi_honest",
        "cqi_attacked",
        "sinr_true_db",
    )
    try:
        with h5py.File(shard_path, "r") as f:
            if any(name not in f for name in required):
                return None
            return {name: f[name][:] for name in required}
    except (OSError, RuntimeError):
        return None


def _per_shard_metrics(columns: dict[str, np.ndarray]) -> dict[str, float] | None:
    """Compute per-shard scalar metrics for one scenario.

    Empirical BLER is computed identically to
    :func:`scripts.infra.check_dataset._shard_empirical_bler`::

        n_sched = num_allocated_re > 0
        n_err   = n_sched & ~decoded
        bler    = n_err / n_sched

    so the diagnostic reproduces gate (j) exactly on the BLER axis
    and the additional axes (mcs, cqi_gap, sinr_true_std) are slot-wise
    means across the same slots gate (j) sees.
    """
    decoded = columns["decoded"].astype(np.bool_)
    num_re = columns["num_allocated_re"].astype(np.int64)
    scheduled = num_re > 0
    n_sched = int(np.sum(scheduled))
    if n_sched == 0:
        return None
    n_err = int(np.sum(scheduled & ~decoded))

    mcs = columns["mcs"].astype(np.int64)
    cqi_honest = columns["cqi_honest"].astype(np.int64)
    cqi_attacked = columns["cqi_attacked"].astype(np.int64)
    sinr_true_db = columns["sinr_true_db"].astype(np.float64)

    return {
        "bler": n_err / n_sched,
        "mean_mcs": float(np.mean(mcs[scheduled])),
        "mean_cqi_gap": float(np.mean(cqi_attacked - cqi_honest)),
        "sinr_true_std_db": float(np.std(sinr_true_db)),
    }


def _aggregate_channel(
    manifest: dict,
    *,
    manifest_dir: Path,
    channel: str,
    attack: str,
    baseline: str,
) -> list[CellSummary]:
    """Walk the manifest for (channel, attack, baseline) shards and
    aggregate per-strength across seeds.

    Mirrors :func:`_per_strength_bler_legs` in check_dataset.py but
    pulls four metrics per shard instead of one.
    """
    by_strength: dict[float, list[dict[str, float]]] = defaultdict(list)

    n_skipped_missing_file = 0
    n_skipped_missing_columns = 0
    n_seen = 0

    for entry in manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        tup = entry.get("scenario_tuple", {})
        if tup.get("channel") != channel:
            continue
        if tup.get("attack") != attack:
            continue
        if tup.get("baseline") != baseline:
            continue
        # Skip multi-UE shards -- gate (j) is single-UE-only and the
        # multi-UE shards have a different schema for the BLER axis
        # (per-UE decode arrays). Diagnostic stays apples-to-apples.
        if int(tup.get("num_ues", 1)) != 1:
            continue

        try:
            sval = float(tup.get("strength_value"))
        except (TypeError, ValueError):
            continue

        shard_path = Path(entry["shard_path"])
        if not shard_path.is_absolute():
            shard_path = manifest_dir / shard_path.name
        if not shard_path.is_file():
            n_skipped_missing_file += 1
            continue

        columns = _load_shard_axes(shard_path)
        if columns is None:
            n_skipped_missing_columns += 1
            continue

        metrics = _per_shard_metrics(columns)
        if metrics is None:
            continue
        n_seen += 1
        by_strength[sval].append(metrics)

    if n_skipped_missing_file > 0 or n_skipped_missing_columns > 0:
        print(
            f"  [diagnose] channel={channel} skipped: "
            f"{n_skipped_missing_file} missing files, "
            f"{n_skipped_missing_columns} missing columns "
            f"({n_seen} shards aggregated)",
            file=sys.stderr,
        )

    out: list[CellSummary] = []
    for sval in sorted(by_strength):
        rows = by_strength[sval]
        n = len(rows)
        if n < _MIN_SEEDS_FOR_CI:
            continue
        blers = [r["bler"] for r in rows]
        mean, lo, hi = _percentile_bootstrap_ci(blers)
        out.append(
            CellSummary(
                strength_db=sval,
                n_seeds=n,
                mean_bler=mean,
                bler_ci_low=lo,
                bler_ci_high=hi,
                mean_mcs=float(np.mean([r["mean_mcs"] for r in rows])),
                mean_cqi_gap=float(np.mean([r["mean_cqi_gap"] for r in rows])),
                mean_sinr_true_std_db=float(np.mean([r["sinr_true_std_db"] for r in rows])),
            )
        )
    return out


def _verdict(channel: str, curve: list[CellSummary]) -> ChannelVerdict:
    """Apply the gate (j) cliff-peak + NACK-recovery test to one curve.

    Mirrors :func:`gate_j_olla_nack_transition` -- the peak is the
    strength in ``_PEAK_SEARCH_RANGE_DB`` with the highest mean BLER;
    the cliff-peak sub-gate passes when that mean meets the floor; the
    NACK-recovery sub-gate passes when the BLER at ``peak +
    _POST_PEAK_OFFSET_DB`` is at most ``_POST_PEAK_RATIO`` x the peak.
    """
    if not curve:
        return ChannelVerdict(
            channel=channel,
            n_strengths=0,
            peak_strength_db=None,
            peak_mean_bler=None,
            cliff_peak_passed=False,
            post_peak_strength_db=None,
            post_peak_mean_bler=None,
            nack_adaptation_passed=False,
            mcs_at_strength_0=None,
            mcs_at_peak_strength=None,
            mcs_ramp_evidence=False,
            curve=[],
        )

    lo, hi = _PEAK_SEARCH_RANGE_DB
    in_range = [c for c in curve if lo <= c.strength_db <= hi]
    if in_range:
        peak = max(in_range, key=lambda c: c.mean_bler)
        peak_passed = peak.mean_bler >= _CLIFF_PEAK_BLER_FLOOR
    else:
        peak = None
        peak_passed = False

    nack_passed = False
    post_peak_cell: CellSummary | None = None
    if peak is not None:
        target_strength = peak.strength_db + _POST_PEAK_OFFSET_DB
        candidates = [c for c in curve if c.strength_db >= target_strength]
        if candidates:
            post_peak_cell = min(candidates, key=lambda c: c.strength_db)
            recovery_threshold = _POST_PEAK_RATIO * peak.mean_bler
            nack_passed = post_peak_cell.mean_bler <= recovery_threshold

    by_strength = {c.strength_db: c for c in curve}
    mcs_at_0 = by_strength[0.0].mean_mcs if 0.0 in by_strength else None
    mcs_at_peak = peak.mean_mcs if peak is not None else None
    mcs_ramp_evidence = (
        mcs_at_0 is not None and mcs_at_peak is not None and mcs_at_peak > mcs_at_0 + 1.0
    )

    return ChannelVerdict(
        channel=channel,
        n_strengths=len(curve),
        peak_strength_db=peak.strength_db if peak is not None else None,
        peak_mean_bler=peak.mean_bler if peak is not None else None,
        cliff_peak_passed=peak_passed,
        post_peak_strength_db=(post_peak_cell.strength_db if post_peak_cell is not None else None),
        post_peak_mean_bler=(post_peak_cell.mean_bler if post_peak_cell is not None else None),
        nack_adaptation_passed=nack_passed,
        mcs_at_strength_0=mcs_at_0,
        mcs_at_peak_strength=mcs_at_peak,
        mcs_ramp_evidence=mcs_ramp_evidence,
        curve=[asdict(c) for c in curve],
    )


def _render_markdown(verdicts: list[ChannelVerdict]) -> str:
    """Render verdicts as a markdown report for stdout."""
    lines: list[str] = []
    lines.append("# Gate (j) cliff-shape diagnostic")
    lines.append("")
    lines.append(
        f"Filters: attack={_ATTACK}, baseline={_BASELINE}, num_ues=1, "
        f"min_seeds_for_ci={_MIN_SEEDS_FOR_CI}"
    )
    lines.append("")
    lines.append("## Cross-channel verdict summary")
    lines.append("")
    lines.append(
        "| Channel | n_strengths | peak (dB) | peak BLER | cliff-peak (>=0.70) "
        "| post-peak BLER | NACK recov (<=0.5xpeak) | MCS@0 | MCS@peak | MCS ramp |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for v in verdicts:
        peak_s = "n/a" if v.peak_strength_db is None else f"{v.peak_strength_db:.1f}"
        peak_b = "n/a" if v.peak_mean_bler is None else f"{v.peak_mean_bler:.3f}"
        post_b = "n/a" if v.post_peak_mean_bler is None else f"{v.post_peak_mean_bler:.3f}"
        m0 = "n/a" if v.mcs_at_strength_0 is None else f"{v.mcs_at_strength_0:.1f}"
        mp = "n/a" if v.mcs_at_peak_strength is None else f"{v.mcs_at_peak_strength:.1f}"
        lines.append(
            f"| {v.channel} | {v.n_strengths} | {peak_s} | {peak_b} | "
            f"{'PASS' if v.cliff_peak_passed else 'FAIL'} | "
            f"{post_b} | "
            f"{'PASS' if v.nack_adaptation_passed else 'FAIL'} | "
            f"{m0} | {mp} | "
            f"{'YES' if v.mcs_ramp_evidence else 'no'} |"
        )
    lines.append("")

    for v in verdicts:
        lines.append(f"## {v.channel}")
        lines.append("")
        lines.append(
            "| strength (dB) | n_seeds | mean BLER | CI95 low | CI95 high "
            "| mean MCS | mean CQI gap | sinr_true std (dB) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        lines.extend(
            f"| {c['strength_db']:.1f} | {c['n_seeds']} | {c['mean_bler']:.3f} "
            f"| {c['bler_ci_low']:.3f} | {c['bler_ci_high']:.3f} "
            f"| {c['mean_mcs']:.2f} | {c['mean_cqi_gap']:+.2f} "
            f"| {c['mean_sinr_true_std_db']:.2f} |"
            for c in v.curve
        )
        lines.append("")

    lines.append("## Hypothesis evaluation")
    lines.append("")
    awgn_ok = next(
        (v for v in verdicts if v.channel == "awgn" and v.cliff_peak_passed),
        None,
    )
    fading = [v for v in verdicts if v.channel != "awgn"]
    fading_all_fail = all(not v.cliff_peak_passed for v in fading) and len(fading) > 0
    fading_mcs_ramp = all(v.mcs_ramp_evidence for v in fading) and len(fading) > 0

    if awgn_ok is not None and fading_all_fail and fading_mcs_ramp:
        lines.append(
            "**HYPOTHESIS CONFIRMED.** AWGN preserves the classical cliff "
            "peak + NACK recovery shape; the three fading channels all "
            "fail both sub-gates AND exhibit clear MCS-ramp evidence "
            "that the controller is being fooled by the attacked report. "
            "This is the expected post-Bug-2-fix signature. Gate (j) "
            "should be re-anchored against the AWGN reference and "
            "carry a TDL-C / TDL-D / CDL-A fading-channel companion "
            "test with a smooth-ramp acceptance criterion."
        )
    elif not fading_all_fail:
        lines.append(
            "**HYPOTHESIS PARTIALLY CONFIRMED.** Not all fading channels "
            "fail the cliff-peak sub-gate. Inspect the per-channel curves "
            "above for the channel that still produces a cliff."
        )
    elif not fading_mcs_ramp:
        lines.append(
            "**HYPOTHESIS WEAKENED.** Fading channels fail the cliff-peak "
            "sub-gate but MCS-ramp evidence is absent on at least one "
            "channel, suggesting the controller may NOT be consuming the "
            "attacked report. Re-verify the Stage 4d Option B fix path."
        )
    elif awgn_ok is None:
        lines.append(
            "**HYPOTHESIS REJECTED.** AWGN itself fails the cliff-peak "
            "sub-gate post-fix. The gate (j) failure has a root cause "
            "other than fading-channel exposure. Inspect the AWGN curve "
            "above for the cliff-peak strength."
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest_path",
        type=Path,
        help="Path to dataset/wheatley_csi/manifests/v1/manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/diagnostics/gate_j_cliff_shape.json"),
        help="JSON sidecar output path (default: results/diagnostics/...)",
    )
    args = parser.parse_args(argv)

    manifest_path = args.manifest_path.resolve()
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 1
    manifest_dir = manifest_path.parent

    with manifest_path.open() as f:
        manifest = json.load(f)

    verdicts: list[ChannelVerdict] = []
    for channel in _CHANNELS_TO_PROBE:
        curve = _aggregate_channel(
            manifest,
            manifest_dir=manifest_dir,
            channel=channel,
            attack=_ATTACK,
            baseline=_BASELINE,
        )
        verdicts.append(_verdict(channel, curve))

    print(_render_markdown(verdicts))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = {
        "manifest_path": str(manifest_path),
        "attack": _ATTACK,
        "baseline": _BASELINE,
        "peak_search_range_db": list(_PEAK_SEARCH_RANGE_DB),
        "cliff_peak_bler_floor": _CLIFF_PEAK_BLER_FLOOR,
        "post_peak_offset_db": _POST_PEAK_OFFSET_DB,
        "post_peak_ratio": _POST_PEAK_RATIO,
        "min_seeds_for_ci": _MIN_SEEDS_FOR_CI,
        "verdicts": [asdict(v) for v in verdicts],
    }
    with args.output.open("w") as f:
        json.dump(sidecar, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"[diagnose] sidecar written to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
