"""Diagnose f_ch fade depth on the RT urban canyon (Sprint R0.2 RCA).

Context: ``tests/unit/test_sionna_rt_fch.py::TestRTUrbanCanyonReal``
asserted ``n_deep_fade_subcarriers > 0`` somewhere along a 10-slot
single-UE trajectory and the host run measured zero deep fades on
every slot while selectivity stayed clearly non-sentinel. Hypothesis:
the 1.92 MHz generation grid (64 x 30 kHz) samples a fraction of one
two-path fading cycle (null spacing ``1/delta_tau`` = 2-10 MHz for
canyon-scale delay spreads), and the variant-0 trajectory is
LoS-dominant (high Rician K), so per-subcarrier ripple of a few dB
never crosses the 10 dB deep-fade threshold. This script measures the
actual margin instead of arguing about it.

For every trajectory variant (``seed_idx`` 0..4) and UE it reports,
per slot aggregated over the trajectory:

* selectivity (median / max) -- the R0.4 non-sentinel predicate,
* freq spread (max),
* fade depth ``x_db - min(sc_db)`` (median / max) -- how far the
  deepest subcarrier sits below the slot mean; the deep-fade counter
  fires only when this exceeds the threshold,
* deep-fade slot coverage at 6 / 8 / 10 dB thresholds -- how the
  count responds if the criterion were relaxed.

The per-subcarrier reduction below intentionally mirrors the R0.2
seam (``compute_fch_block``): per-RE SINR -> mean over OFDM symbols
-> clamp -> dB. It is a diagnostic-only duplicate; the production
block itself is also computed through the real seam for cross-check.

Usage (host, wheatley-csi env)::

    python scripts/infra/diagnose_rt_fch_fade_depth.py \
        --num-slots 50 --num-ues 1
    python scripts/infra/diagnose_rt_fch_fade_depth.py \
        --num-slots 50 --num-ues 4   # multi-UE: NLoS UEs, if any

Exit code 0 always -- this is a measurement, not a gate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

_NUM_SYM = 14
_NUM_SC = 64
_THRESHOLDS_DB = (6.0, 8.0, 10.0)


def _per_sc_db(h_freq, mean_snr_db: float, eps_db: float) -> tuple[np.ndarray, np.ndarray]:
    """Diagnostic mirror of the compute_fch_block reduction.

    Returns ``(x_db, sc_db)`` with shapes ``[slots, ut]`` and
    ``[slots, ut, sc]``.
    """
    import torch

    abs_sq = (
        (h_freq.real.square() + h_freq.imag.square()) if h_freq.is_complex() else h_freq.square()
    )
    per_re = abs_sq.mean(dim=(2, 3, 4)) * float(10.0 ** (mean_snr_db / 10.0))
    floor = float(10.0 ** (eps_db / 10.0))
    x_db = (
        (10.0 * torch.log10(torch.clamp(per_re.mean(dim=(2, 3)), min=floor)))
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    sc_db = (
        (10.0 * torch.log10(torch.clamp(per_re.mean(dim=2), min=floor)))
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    return x_db, sc_db


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-slots", type=int, default=50)
    parser.add_argument("--num-ues", type=int, default=1)
    parser.add_argument("--variants", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    parser.add_argument("--mean-snr-db", type=float, default=12.0)
    parser.add_argument("--eps-db", type=float, default=-60.0)
    args = parser.parse_args()

    from sionna.phy.ofdm import ResourceGrid

    from channel.sionna_models import (
        FCH_BLOCK_FIELDS,
        compute_fch_block,
        normalize_cfr_to_unit_power,
    )
    from channel.sionna_rt_scenes import generate_rt_cfr, urban_street_canyon_preset

    rg = ResourceGrid(
        num_ofdm_symbols=_NUM_SYM,
        fft_size=_NUM_SC,
        subcarrier_spacing=30e3,
    )
    idx = {name: i for i, name in enumerate(FCH_BLOCK_FIELDS)}
    bw_mhz = _NUM_SC * 30e3 / 1e6
    print(f"grid: {_NUM_SC} sc x 30 kHz = {bw_mhz:.2f} MHz observation bandwidth")
    print(
        "two-path null spacing 1/delta_tau: 200 ns -> 5.0 MHz, "
        "500 ns -> 2.0 MHz (vs the window above)"
    )
    print()

    header = (
        f"{'var':>3} {'ue':>2} | {'sel med':>7} {'sel max':>7} {'spread max':>10} "
        f"{'depth med':>9} {'depth max':>9} | "
        + " ".join(f">{int(t)}dB slots" for t in _THRESHOLDS_DB)
    )
    print(header)
    print("-" * len(header))

    for variant in args.variants:
        scene = urban_street_canyon_preset(num_vehicle_ues=int(args.num_ues), seed_idx=int(variant))
        h = generate_rt_cfr(
            scene,
            num_slots=int(args.num_slots),
            resource_grid=rg,
            seed=int(variant),
        )
        h = normalize_cfr_to_unit_power(h, per_ue=True)
        x_db, sc_db = _per_sc_db(h, args.mean_snr_db, args.eps_db)
        block = compute_fch_block(h, mean_snr_db=args.mean_snr_db, eps_db=args.eps_db)

        # Cross-check the diagnostic mirror against the production seam.
        spread_ref = sc_db.max(axis=2) - sc_db.min(axis=2)
        assert np.allclose(
            block[:, :, idx["sinr_freq_spread_db"]], spread_ref
        ), "diagnostic mirror diverged from compute_fch_block -- fix the mirror"

        depth = x_db - sc_db.min(axis=2)  # dB below slot mean, deepest subcarrier
        for ue in range(sc_db.shape[1]):
            sel = block[:, ue, idx["sinr_selectivity_std_db"]]
            spread = block[:, ue, idx["sinr_freq_spread_db"]]
            counts = [
                f"{int((depth[:, ue] > t).sum()):>4d}/{args.num_slots:<4d}" for t in _THRESHOLDS_DB
            ]
            print(
                f"{variant:>3} {ue:>2} | {np.median(sel):>7.3f} {sel.max():>7.3f} "
                f"{spread.max():>10.3f} {np.median(depth[:, ue]):>9.3f} "
                f"{depth[:, ue].max():>9.3f} | " + " ".join(counts)
            )
    print()
    print(
        "Interpretation: 'depth max' is the deepest subcarrier below the slot\n"
        "mean anywhere on the trajectory. If it never exceeds 10 dB, the RT\n"
        "urban canyon cannot populate n_deep_fade_subcarriers on this grid\n"
        "regardless of implementation -- the deep-fade-existence assertion\n"
        "belongs on the NLoS PHY channels (CDL-A) and synthetic fixtures only,\n"
        "and the RT non-sentinel gate keys on selectivity > 0 (the R0.4\n"
        "coverage predicate)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
