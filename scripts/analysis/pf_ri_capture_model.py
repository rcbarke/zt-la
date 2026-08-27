"""PF-EWMA capture model under rank-inflation, validated against measured win shares.

The ICEET rewrite replaces the OAI on/off burst derivation (PF edge
e^{T_off/tau}) with a served-but-undelivered derivation: a UE whose
reported rank exceeds the channel's supportable rank is scheduled but
fails first-attempt decode on the weakest layer, so its delivered bits
b_i(t) -> 0 while it keeps consuming grants. Its PF denominator
T_i(t) = (1-beta) T_i(t-1) + beta b_i(t) then decays every slot exactly
as if the UE were idle, but without the UE ever going idle. The PF
score s_i = SE_i / (T_i + eps) converges to its ceiling SE_i / eps, and
the honest contenders are only served once their own T_j has decayed
below eps (SE_j / SE_i - 1)_+, which takes

    n_starve(j) = ceil( ln( T_j^serve / (eps * max(SE_j/SE_i - 1, eps_floor)) ) / -ln(1-beta) )

slots, where T_j^serve = beta * b_j is the honest UE's denominator
immediately after one served-and-decoded slot. With b_j ~ 1e4 bits and
eps = 1 this is O(100) slots, i.e. the honest UEs are starved for
tens of milliseconds per served slot at mu = 1.

This script (i) evaluates that closed form per shard from the
per-UE means emitted by ``pf_ri_starvation_slot_time.py`` and (ii)
runs a Monte Carlo of the exact PF recurrence with Bernoulli decodes
at the measured per-UE decode rates. It reports predicted vs measured
win share and predicted vs measured longest zero-grant run, per cell,
so the derivation is anchored to the ledger rather than asserted.

Inputs
------
``<results>/pf_ri_per_shard.jsonl`` (from pf_ri_starvation_slot_time.py)

Outputs
-------
``<results>/pf_ri_capture_model.json`` and ``.md``

Usage
-----
    python scripts/analysis/pf_ri_capture_model.py --results results/iceet
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

PF_BETA = 0.05
PF_EPSILON = 1.0
N_SLOTS = 200
TDD_DL = np.array(([True] * 28 + [False] * 12) * 5)
MC_REPEATS = 20
MC_SEED = 20260912
SE_RATIO_FLOOR = 1e-3


def se_proxy(sinr_db: float) -> float:
    return float(math.log2(1.0 + 10.0 ** (sinr_db / 10.0)))


def closed_form_starve_slots(*, se_i: float, se_j: float, bits_j: float) -> float:
    """Slots honest UE j waits after one served slot before it can beat attacker i."""
    t_serve = PF_BETA * bits_j
    ratio = max(se_j / se_i - 1.0, SE_RATIO_FLOOR)
    target = PF_EPSILON * ratio
    if t_serve <= target:
        return 0.0
    return math.log(t_serve / target) / -math.log(1.0 - PF_BETA)


def monte_carlo(
    *,
    se: np.ndarray,
    decode_p: np.ndarray,
    bits_served: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Run the exact winner-take-all PF recurrence with Bernoulli decodes.

    Returns (per-UE win share over DL slots, longest zero-grant run over
    UEs with decode_p >= 0.5, i.e. the honest/spared contenders).
    """
    n = se.size
    t_u = np.zeros(n)
    wins = np.zeros(n)
    zero_run = np.zeros(n, dtype=np.int64)
    longest = 0
    honest = decode_p >= 0.5
    n_dl = 0
    for t in range(N_SLOTS):
        bits = np.zeros(n)
        if TDD_DL[t]:
            w = int(np.argmax(se / (t_u + PF_EPSILON)))
            wins[w] += 1
            n_dl += 1
            if rng.random() < decode_p[w]:
                bits[w] = bits_served[w]
            zero_run += 1
            zero_run[w] = 0
            if honest.any():
                longest = max(longest, int(zero_run[honest].max()))
        t_u = (1.0 - PF_BETA) * t_u + PF_BETA * bits
    return wins / max(n_dl, 1), longest


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=Path("results/iceet"))
    args = ap.parse_args()

    shards = [
        json.loads(line)
        for line in (args.results / "pf_ri_per_shard.jsonl").read_text().splitlines()
    ]
    shards = [s for s in shards if s["allocator"] == "pf"]
    rng = np.random.default_rng(MC_SEED)

    cells: dict[str, dict[str, Any]] = {}
    for s in shards:
        se = np.array([se_proxy(x) for x in s["mean_sinr_true_db"]])
        p = np.nan_to_num(np.array(s["decode_rate"], dtype=np.float64), nan=0.0)
        bits = np.array(s["mean_bits_per_served_slot"], dtype=np.float64)
        measured = np.array(s["win_share"], dtype=np.float64)

        mc_share = np.zeros_like(measured)
        mc_longest = 0.0
        for _ in range(MC_REPEATS):
            share, longest = monte_carlo(se=se, decode_p=p, bits_served=bits, rng=rng)
            mc_share += share / MC_REPEATS
            mc_longest += longest / MC_REPEATS

        # Closed form: attacker = UE with lowest decode rate; report starve slots for each honest UE.
        i = int(np.argmin(p))
        starve = [
            closed_form_starve_slots(se_i=float(se[i]), se_j=float(se[j]), bits_j=float(bits[j]))
            for j in range(se.size)
            if j != i
        ]

        regime = "selective" if s["target_ue"] >= 0 else "lockstep"
        key = f"{regime}|{s['channel']}|{s['attack']}|s={s['strength']:g}|target={s['target_ue']}"
        c = cells.setdefault(
            key,
            {
                "n": 0,
                "abs_err_win_share": [],
                "measured_longest": [],
                "mc_longest": [],
                "closed_form_starve_slots_mean": [],
                "measured_attacker_share": [],
                "mc_attacker_share": [],
            },
        )
        c["n"] += 1
        c["abs_err_win_share"].append(float(np.abs(mc_share - measured).mean()))
        c["measured_longest"].append(float(s["longest_zero_grant_run"]))
        c["mc_longest"].append(float(mc_longest))
        c["closed_form_starve_slots_mean"].append(float(np.mean(starve)) if starve else 0.0)
        c["measured_attacker_share"].append(float(measured[i]))
        c["mc_attacker_share"].append(float(mc_share[i]))

    out: dict[str, Any] = {}
    lines = [
        "# PF capture model vs ledger (PF cells only)",
        "",
        "| cell | n | MAE win share | attacker share meas/MC | longest 0-grant meas/MC (slots) | closed-form starve (slots) |",
        "|---|---|---|---|---|---|",
    ]
    for key in sorted(cells):
        c = cells[key]
        summ = {
            "n": c["n"],
            "mae_win_share": float(np.mean(c["abs_err_win_share"])),
            "measured_attacker_share": float(np.mean(c["measured_attacker_share"])),
            "mc_attacker_share": float(np.mean(c["mc_attacker_share"])),
            "measured_longest_mean": float(np.mean(c["measured_longest"])),
            "mc_longest_mean": float(np.mean(c["mc_longest"])),
            "closed_form_starve_slots_mean": float(np.mean(c["closed_form_starve_slots_mean"])),
        }
        out[key] = summ
        lines.append(
            f"| {key} | {summ['n']} | {summ['mae_win_share']:.3f} | "
            f"{summ['measured_attacker_share']:.3f}/{summ['mc_attacker_share']:.3f} | "
            f"{summ['measured_longest_mean']:.1f}/{summ['mc_longest_mean']:.1f} | "
            f"{summ['closed_form_starve_slots_mean']:.1f} |"
        )
    payload = {
        "cells": out,
        "constants": {
            "pf_beta": PF_BETA,
            "pf_epsilon": PF_EPSILON,
            "mc_repeats": MC_REPEATS,
            "mc_seed": MC_SEED,
            "n_slots": N_SLOTS,
        },
    }
    (args.results / "pf_ri_capture_model.json").write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="ascii"
    )
    (args.results / "pf_ri_capture_model.md").write_text("\n".join(lines) + "\n", encoding="ascii")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
