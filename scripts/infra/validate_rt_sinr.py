"""Phase 4 Sprint 9.5 Phase A -- pre-regen RT SINR validation harness.

Runs the EXACT SINR pipeline the runner executes
(``urban_street_canyon_preset`` -> ``generate_rt_cfr`` ->
normalization -> ``compute_effective_sinr_per_slot``) for the
``urban_canyon_multiue`` channel YAML, WITHOUT running the full sweep.

Purpose: validate the channel-grounded operating point straight from
the config file so the third dataset regeneration is confirmed correct
*before* the GPU hours are spent -- not after.

It checks four contracts and exits non-zero if any fails:

  C1  Per-UE linear-mean SINR ~ mean_snr_db
      For each UE, 10*log10(mean over the trajectory of the linear
      per-slot SINR) must be within --linear-tol of the channel
      YAML's mean_snr_db. This is the contract
      compute_effective_sinr_per_slot's docstring promises and the
      one the correct (per-UE) normalization can actually deliver.

  C2  Per-UE arithmetic-mean (dB-domain) SINR floor
      For each UE, the arithmetic mean of per-slot sinr_true_db
      (the quantity gate (k) / BLER actually see) must be at least
      --db-mean-floor. This is the contract the GLOBAL normalization
      violates and the one a shadow-trajectory UE can still violate
      even under per-UE normalization -- so this check is what tells
      you whether normalization alone is sufficient or whether the
      trajectory bank itself needs revising.

  C3  Per-UE trajectory dynamic range
      max-min per-slot sinr_true_db per UE must not exceed
      --max-range-db. A UE that swings 35+ dB is driving through
      deep NLoS shadow; flag it so the trajectory bank can be fixed
      rather than silently shipping un-decodable slots.

  C4  Seed diversity
      Builds the scene two consecutive sweep seeds would produce
      (the runner forwards seed_idx=int(spec.seed) to the preset,
      which selects a trajectory variant) and asserts the two
      channels are NOT byte-identical. If they are identical, the
      sweep's seed axis provides no channel diversity for RT
      scenarios and the preset/runner wiring must be fixed.

The harness is normalization-strategy aware: pass --normalization to
test {global, per_ue, none} so you can see, before regenerating,
exactly what each strategy produces.

Run (fast: 8-12 slots is enough to validate the operating point):
    python scripts/infra/validate_rt_sinr.py \\
        --channel-yaml configs/channels/urban_canyon_multiue.yaml \\
        --num-slots 12 --normalization per_ue

Exit code 0 = all contracts hold; 1 = at least one failed; 2 = setup error.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _load_channel_yaml(path: Path) -> dict[str, Any]:
    import yaml  # PyYAML; already a repo dependency

    with path.open() as fh:
        return yaml.safe_load(fh)


def _normalize(h_freq, strategy: str):
    """Apply the chosen normalization strategy to a 7-D CFR.

    * ``global``  -- the current (buggy) one-scalar-over-whole-tensor
                     normalize_cfr_to_unit_power.
    * ``per_ue``  -- one scalar per UE, reduced over every axis except
                     the UE axis (dim=1). Matches Sionna's own
                     paths.cfr(normalize=True) per-receiver semantics.
    * ``none``    -- pass through unchanged (what the PHY-driven
                     channels do; useful as a control).
    """
    import torch

    if strategy == "none":
        return h_freq
    if strategy == "global":
        from channel.sionna_models import normalize_cfr_to_unit_power

        return normalize_cfr_to_unit_power(h_freq)
    if strategy == "per_ue":
        absq = (h_freq.real.square() + h_freq.imag.square()).to(torch.float64)
        # Reduce over every axis EXCEPT the UE axis (dim=1).
        per_ue_mean = absq.mean(dim=(0, 2, 3, 4, 5, 6), keepdim=True)
        per_ue_mean = torch.clamp(per_ue_mean, min=1e-30)
        scale = (1.0 / per_ue_mean.sqrt()).to(h_freq.real.dtype)
        return h_freq * scale
    raise ValueError(f"unknown normalization strategy {strategy!r}")


def _per_ue_stats(sinr_db: np.ndarray) -> dict[int, dict[str, float]]:
    """sinr_db has shape [num_slots, num_ut]; compute per-UE trajectory stats."""
    out: dict[int, dict[str, float]] = {}
    n_ut = sinr_db.shape[1]
    for u in range(n_ut):
        col = sinr_db[:, u]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        lin = np.power(10.0, col / 10.0)
        lin_mean = float(lin.mean())
        out[u] = {
            "mean_db": float(col.mean()),
            "lin_mean_db": (float(10.0 * math.log10(lin_mean)) if lin_mean > 0 else float("nan")),
            "std_db": float(col.std()),
            "min_db": float(col.min()),
            "max_db": float(col.max()),
            "range_db": float(col.max() - col.min()),
        }
    return out


def validate(
    channel_yaml: Path,
    *,
    num_slots: int,
    normalization: str,
    seed: int,
    linear_tol_db: float,
    db_mean_floor_db: float,
    max_range_db: float,
) -> int:
    cfg = _load_channel_yaml(channel_yaml)

    source_family = str(cfg.get("source_family", ""))
    if source_family != "rt":
        print(
            f"error: {channel_yaml} has source_family={source_family!r}, "
            "this validator only handles RT channels.",
            file=sys.stderr,
        )
        return 2

    scene_preset = str(cfg.get("scene_preset", ""))
    num_vehicle_ues = int(cfg.get("num_vehicle_ues", 1))
    bs_power_dbm = float(cfg.get("bs_power_dbm", 10.0))
    grid = cfg.get("mean_snr_db_grid", [12.0])
    mean_snr_db = float(grid[0]) if grid else 12.0

    print(f"channel YAML : {channel_yaml}")
    print(f"  scene_preset    = {scene_preset}")
    print(f"  num_vehicle_ues = {num_vehicle_ues}")
    print(f"  bs_power_dbm    = {bs_power_dbm}")
    print(f"  mean_snr_db     = {mean_snr_db}")
    print(f"  normalization   = {normalization}")
    print(f"  num_slots       = {num_slots}  seed = {seed}")
    print()

    # --- Build the pipeline objects exactly as the runner does ---
    try:
        from sionna.phy.ofdm import ResourceGrid

        from channel.sionna_models import compute_effective_sinr_per_slot
        from channel.sionna_rt_scenes import (
            generate_rt_cfr,
            urban_street_canyon_preset,
        )
    except Exception as exc:  # pragma: no cover -- env without Sionna
        print(f"error: could not import Sionna pipeline: {exc!r}", file=sys.stderr)
        return 2

    if scene_preset != "urban_street_canyon":
        print(
            f"error: scene_preset={scene_preset!r} not supported by this "
            "validator (only 'urban_street_canyon').",
            file=sys.stderr,
        )
        return 2

    # Mirror scripts/01_generate_wheatley_csi.py::_build_default_resource_grid.
    rg = ResourceGrid(
        num_ofdm_symbols=14,
        fft_size=64,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=1,
    )
    # Mirror _execute_multiue_scenario: the runner forwards
    # seed_idx=int(spec.seed) to the preset, so the trajectory variant
    # (and therefore the channel realization) is selected by seed.
    scene_config = urban_street_canyon_preset(
        num_vehicle_ues=num_vehicle_ues,
        seed_idx=int(seed),
        bs_power_dbm=bs_power_dbm,
    )

    # --- Generate CFR + reduce to per-slot SINR ---
    h_freq = generate_rt_cfr(
        scene_config,
        num_slots=int(num_slots),
        resource_grid=rg,
        seed=int(seed),
        device="cpu",
    )
    h_norm = _normalize(h_freq, normalization)
    sinr_db = compute_effective_sinr_per_slot(
        h_norm, mean_snr_db=mean_snr_db, reduction="linear_mean", eps_db=-60.0
    )
    stats = _per_ue_stats(np.asarray(sinr_db))

    # --- C1/C2/C3 per-UE contracts ---
    failures: list[str] = []
    print("per-UE trajectory SINR stats:")
    hdr = f"  {'UE':>3s} {'mean_db':>9s} {'lin_mean':>9s} {'std':>7s} {'min':>8s} {'max':>8s} {'range':>7s}"
    print(hdr)
    for u in sorted(stats):
        s = stats[u]
        print(
            f"  {u:>3d} {s['mean_db']:>9.2f} {s['lin_mean_db']:>9.2f} "
            f"{s['std_db']:>7.2f} {s['min_db']:>8.2f} {s['max_db']:>8.2f} "
            f"{s['range_db']:>7.2f}"
        )
        # C1: linear-mean must be near mean_snr_db
        if (
            not math.isfinite(s["lin_mean_db"])
            or abs(s["lin_mean_db"] - mean_snr_db) > linear_tol_db
        ):
            failures.append(
                f"C1 UE{u}: lin_mean_db={s['lin_mean_db']:.2f} not within "
                f"{linear_tol_db} of mean_snr_db={mean_snr_db}"
            )
        # C2: dB-domain arithmetic mean floor
        if s["mean_db"] < db_mean_floor_db:
            failures.append(f"C2 UE{u}: mean_db={s['mean_db']:.2f} below floor {db_mean_floor_db}")
        # C3: trajectory dynamic range
        if s["range_db"] > max_range_db:
            failures.append(f"C3 UE{u}: range_db={s['range_db']:.2f} exceeds {max_range_db}")
    print()

    # --- C4 seed diversity ---
    # The runner forwards seed_idx=int(spec.seed) to the preset, so
    # distinct sweep seeds select distinct trajectory variants. The
    # path-solver `seed` kwarg is inert for this specular scene, so
    # diversity MUST come from seed_idx. This check builds the scene
    # the NEXT seed would produce and confirms the channel differs.
    next_seed = int(seed) + 1
    scene_config_next = urban_street_canyon_preset(
        num_vehicle_ues=num_vehicle_ues,
        seed_idx=next_seed,
        bs_power_dbm=bs_power_dbm,
    )
    h_next = generate_rt_cfr(
        scene_config_next,
        num_slots=int(num_slots),
        resource_grid=rg,
        seed=next_seed,
        device="cpu",
    )
    same_shape = tuple(h_next.shape) == tuple(h_freq.shape)
    if same_shape:
        max_abs = float((h_next - h_freq).abs().max().item())
        denom = float(h_freq.abs().max().item()) or 1.0
        rel = max_abs / denom
    else:
        max_abs = float("inf")
        rel = float("inf")
    seed_identical = same_shape and rel < 1e-6
    print(f"C4 seed diversity: channel(seed_idx={seed}) vs channel(seed_idx={next_seed})")
    print(f"  max abs diff = {max_abs:.3e}  relative = {rel:.3e}")
    if seed_identical:
        failures.append(
            f"C4: channel is byte-identical for seed_idx {seed} and "
            f"{next_seed} -- distinct sweep seeds produce NO channel "
            "diversity. Check that the runner forwards seed_idx and that "
            "the trajectory-variant bank has distinct entries."
        )
        print("  >>> IDENTICAL -- seed axis is non-functional for RT scenarios.")
    else:
        print("  >>> distinct -- distinct sweep seeds vary the channel.")
    print()

    # --- Verdict ---
    print("=" * 70)
    if failures:
        print(f"VALIDATION FAILED -- {len(failures)} contract violation(s):")
        for fmsg in failures:
            print(f"  [FAIL] {fmsg}")
        print()
        print("Do NOT regenerate until these are resolved.")
        return 1
    print("VALIDATION PASSED -- all contracts hold for this config + normalization.")
    print("Safe to proceed with regeneration for this channel.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--channel-yaml",
        type=Path,
        required=True,
        help="Path to the RT channel YAML (e.g. configs/channels/urban_canyon_multiue.yaml)",
    )
    p.add_argument("--num-slots", type=int, default=12, help="Slots to generate (default 12)")
    p.add_argument("--seed", type=int, default=0, help="Path-solver seed (default 0)")
    p.add_argument(
        "--normalization",
        choices=("global", "per_ue", "none"),
        default="per_ue",
        help="Normalization strategy to test (default per_ue, the proposed fix)",
    )
    p.add_argument(
        "--linear-tol-db",
        type=float,
        default=2.0,
        help="C1 tolerance: per-UE linear-mean SINR must be within this of mean_snr_db",
    )
    p.add_argument(
        "--db-mean-floor-db",
        type=float,
        default=3.0,
        help="C2 floor: per-UE arithmetic-mean (dB) SINR must be at least this",
    )
    p.add_argument(
        "--max-range-db",
        type=float,
        default=30.0,
        help="C3 cap: per-UE trajectory min-max SINR range must not exceed this",
    )
    args = p.parse_args(argv)

    if not args.channel_yaml.is_file():
        print(f"error: channel YAML not found: {args.channel_yaml}", file=sys.stderr)
        return 2

    return validate(
        args.channel_yaml,
        num_slots=int(args.num_slots),
        normalization=str(args.normalization),
        seed=int(args.seed),
        linear_tol_db=float(args.linear_tol_db),
        db_mean_floor_db=float(args.db_mean_floor_db),
        max_range_db=float(args.max_range_db),
    )


if __name__ == "__main__":
    raise SystemExit(main())
