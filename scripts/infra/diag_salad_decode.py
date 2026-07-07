"""One-shot diagnostic: confirm SigmoidDecodeModel over the real SALAD table.

Run from the repo root in the wheatley-csi env (SALAD submodule
initialized):

    PYTHONPATH=src python diag_salad_decode.py

Verifies, against the vendored SALAD sigmoid table:

1. ``get_salad_sigmoid_params`` returns center/scale as dict keys and
   ``mcs_index`` as an attribute (the KeyError we just fixed), and prints
   the table's MCS floor/ceiling so we know the inner-loop LUT's lowest
   selectable MCS.
2. ``SigmoidDecodeModel.mcs_from_sinr`` is monotone-nondecreasing over a
   SINR sweep (higher SINR never selects a lower MCS).
3. ``SigmoidDecodeModel.decode`` returns a well-formed outcome
   (``bler in [0, 1]``, ``decoded`` a bool, ``code_rate > 0``) at the
   chosen MCS, and its per-slot RNG is byte-stable (same seed -> same
   decode stream).

Exits nonzero on the first failed check so it can gate a sprint.
"""

from __future__ import annotations

import sys

import numpy as np

from harness.mcs_tables import mcs_to_code_rate
from link_adaptation.bler_curves import get_salad_sigmoid_params
from ppo_zt_la.env import SigmoidDecodeModel

TABLE_INDEX = 1


def main() -> int:
    model = SigmoidDecodeModel()

    # 1. Params contract + MCS coverage.
    params = get_salad_sigmoid_params(category="PDSCH", table_index=TABLE_INDEX, cbs=2000)
    print(f"[1] dict keys           : {sorted(params.keys())}")
    print(f"[1] mcs_index (attr)    : {params.mcs_index.tolist()}")
    print(f"[1] MCS floor / ceiling : {params.mcs_min} / {params.mcs_max}")

    # 2. Inner-loop LUT monotonicity + reserved-exclusion over a SINR sweep.
    sinr_sweep = np.arange(-5.0, 35.0, 1.0)
    mcs_curve = [model.mcs_from_sinr(float(s), mcs_table_index=TABLE_INDEX) for s in sinr_sweep]
    monotone = all(mcs_curve[i] <= mcs_curve[i + 1] for i in range(len(mcs_curve) - 1))
    reserved_hits = [
        (float(sinr_sweep[i]), m)
        for i, m in enumerate(mcs_curve)
        if mcs_to_code_rate(m, mcs_table_index=TABLE_INDEX) <= 0.0
    ]
    print(f"[2] mcs_from_sinr sweep : {mcs_curve[0]} .. {mcs_curve[-1]} (monotone={monotone})")
    print(f"[2] reserved selections : {reserved_hits if reserved_hits else 'none'}")
    if not monotone:
        offenders = [
            (float(sinr_sweep[i]), mcs_curve[i], float(sinr_sweep[i + 1]), mcs_curve[i + 1])
            for i in range(len(mcs_curve) - 1)
            if mcs_curve[i] > mcs_curve[i + 1]
        ]
        print(f"    NON-MONOTONE at: {offenders}")
        return 1
    if reserved_hits:
        print("    RESERVED MCS SELECTED (must never happen)")
        return 1

    # 3. decode well-formedness + RNG byte-stability.
    mcs = model.mcs_from_sinr(18.0, mcs_table_index=TABLE_INDEX)
    per_layer = np.array([18.0, 15.0])

    def stream(seed: int) -> list[bool]:
        rng = np.random.default_rng(seed)
        return [
            model.decode(
                mcs=mcs, per_layer_sinr_db=per_layer, rng=rng, mcs_table_index=TABLE_INDEX
            ).decoded
            for _ in range(16)
        ]

    out = model.decode(
        mcs=mcs,
        per_layer_sinr_db=per_layer,
        rng=np.random.default_rng(0),
        mcs_table_index=TABLE_INDEX,
    )
    print(
        f"[3] decode @ MCS {mcs}       : bler={out.bler:.6f} decoded={out.decoded} "
        f"code_rate={out.code_rate:.6f}"
    )
    well_formed = (0.0 <= out.bler <= 1.0) and isinstance(out.decoded, bool) and out.code_rate > 0.0
    byte_stable = stream(7) == stream(7)
    print(f"[3] well_formed={well_formed}  rng_byte_stable={byte_stable}")
    if not (well_formed and byte_stable):
        return 1

    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
