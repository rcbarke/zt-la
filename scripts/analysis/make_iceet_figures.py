"""Build the ICEET figures from results/iceet (replaces the pooled fig_4).

Fig. 2 (figure*, 2x2) -- selective rank inflation on the rank-2 geometry, PF vs RR,
x-axis Delta_r in {0,1,2,3}, target-UE cells pooled (4 targets x 15 shards = 60 per point):
  (a) attacker win share (== strict starvation fraction under winner-take-all)
  (b) 200-slot PRB Jain, RR ceiling at 1.0
  (c) longest honest zero-grant run, mean and max, in ms, 70 ms censoring line
  (d) min windowed PRB Jain J_20, 1/n floor
All panels carry 95% percentile-bootstrap CIs over shards (5,000 resamples, frozen seed).

Fig. 3 (column, optional, --shard) -- one-shard ledger strip: per-slot PRB share, honest-UE
grant impulses, and the reconstructed PF EWMA R_i(t) on a log axis, replayed with the same
all-slot recurrence that matches the recorded schedule at 1.000.

Fig. 4 (column, optional, --with-over-report) -- CQI over-report comparison on the rank-1
geometry: target win share vs bias dB, PF vs RR. Same denominator path, partial engagement.

Reads only: results/iceet/pf_ri_per_shard.jsonl (and one HDF5 shard for Fig. 3).
Writes: <out>/fig2_ri_capture.{pdf,png}, fig3_ledger_strip.*, fig4_over_report.*,
plus fig_anchors.json with every plotted number (the claim ledger source).

Usage (repo root, wheatley-csi venv):
    python scripts/analysis/make_iceet_figures.py --results results/iceet --out results/iceet/figures
    python scripts/analysis/make_iceet_figures.py --results results/iceet --out results/iceet/figures \
        --shard dataset/wheatley_csi/manifests/v1/tierA__ch_urban_canyon_multiue_mimo__atk_ri_inflate__strength_1__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf__sel_ue_0.h5 \
        --with-over-report
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SLOT_MS = 0.5
N_DL_SLOTS = 140
CENSOR_MS = N_DL_SLOTS * SLOT_MS
N_UES = 4
PF_BETA = 0.05
PF_EPSILON = 1.0
BOOT_N = 5000
BOOT_SEED = 20260912

C_PF = "#1f77b4"
C_RR = "#ff7f0e"
C_UE = ("#d62728", "#1f77b4", "#2ca02c", "#9467bd")  # target red, honest blue/green/purple


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_shards(results: Path) -> list[dict[str, Any]]:
    path = results / "pf_ri_per_shard.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def boot_ci(v: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, v.size, size=(BOOT_N, v.size))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def stratify(
    shards: list[dict[str, Any]],
    *,
    channel: str,
    attack: str,
    selective: bool,
    allocator: str,
    metric,
    rng: np.random.Generator,
) -> dict[float, tuple[float, float, float, float, int]]:
    """strength -> (mean, lo, hi, max, n) for a scalar metric over pooled target UEs."""
    by_s: dict[float, list[float]] = defaultdict(list)
    for s in shards:
        if s["channel"] != channel or s["attack"] != attack or s["allocator"] != allocator:
            continue
        if (s["target_ue"] >= 0) != selective:
            continue
        by_s[float(s["strength"])].append(float(metric(s)))
    out = {}
    for k in sorted(by_s):
        v = np.asarray(by_s[k], dtype=np.float64)
        mean, lo, hi = boot_ci(v, rng)
        out[k] = (mean, lo, hi, float(np.nanmax(v)), int(v.size))
    return out


def target_share(s: dict[str, Any]) -> float:
    return float(s["win_share"][s["target_ue"]]) if s["target_ue"] >= 0 else float("nan")


# ---------------------------------------------------------------------------
# Fig. 2
# ---------------------------------------------------------------------------


def _errbar(ax, series: dict, *, color: str, label: str, scale: float = 1.0, marker: str = "o"):
    xs = sorted(series)
    m = np.array([series[x][0] for x in xs]) * scale
    lo = np.array([series[x][1] for x in xs]) * scale
    hi = np.array([series[x][2] for x in xs]) * scale
    ax.errorbar(
        xs,
        m,
        yerr=[m - lo, hi - m],
        color=color,
        marker=marker,
        ms=5,
        lw=1.6,
        capsize=3,
        label=label,
    )
    return xs, m


def make_fig2(shards, out: Path, rng, anchors: dict) -> None:
    import matplotlib.pyplot as plt

    ch = "urban_canyon_multiue_mimo"
    kw = dict(channel=ch, attack="ri_inflate", selective=True, rng=rng)
    S = {}
    for alloc in ("pf", "round_robin"):
        S[alloc] = {
            "win": stratify(shards, allocator=alloc, metric=target_share, **kw),
            "prb_jain": stratify(shards, allocator=alloc, metric=lambda s: s["prb_jain_200"], **kw),
            "tput_jain": stratify(
                shards, allocator=alloc, metric=lambda s: s["tput_jain_200"], **kw
            ),
            "longest": stratify(
                shards, allocator=alloc, metric=lambda s: s["longest_zero_grant_run"], **kw
            ),
            "min_j20": stratify(shards, allocator=alloc, metric=lambda s: s["min_jain_w20"], **kw),
            "gt_tau": stratify(
                shards, allocator=alloc, metric=lambda s: s["benign_runs_gt_tau_pct"], **kw
            ),
        }
    anchors["fig2"] = {
        a: {k: {str(x): v for x, v in d.items()} for k, d in S[a].items()} for a in S
    }

    fig, axs = plt.subplots(2, 2, figsize=(7.16, 5.0))
    (a, b), (c, d) = axs
    lab = {"pf": "proportional-fair (PF)", "round_robin": "round-robin (RR)"}
    col = {"pf": C_PF, "round_robin": C_RR}

    # (a) capture
    for alloc in ("pf", "round_robin"):
        _errbar(a, S[alloc]["win"], color=col[alloc], label=lab[alloc])
    a.axhline(1.0 / N_UES, ls=":", color="0.4", lw=1)
    a.text(2.0, 1.0 / N_UES + 0.03, "fair share 1/4", fontsize=7, color="0.3", ha="center")
    pf1 = S["pf"]["win"][1.0][0]
    a.annotate(
        f"{pf1:.2f} at $\\Delta_r{{=}}1$;\nsaturates",
        xy=(1, pf1),
        xytext=(1.6, 0.72),
        fontsize=7,
        arrowprops=dict(arrowstyle="->", lw=0.8),
    )
    a.set_ylim(0, 1.05)
    a.set_ylabel("attacker share of DL slots")
    a.set_title("(a) PRB capture (= strict-starvation fraction)", fontsize=9)
    a.legend(fontsize=7, loc="center right", frameon=False)

    # (b) PRB Jain
    for alloc in ("pf", "round_robin"):
        _errbar(b, S[alloc]["prb_jain"], color=col[alloc], label=lab[alloc])
    b.axhline(1.0, ls="--", color=C_RR, lw=0.8)
    b.axhline(1.0 / N_UES, ls=":", color="0.4", lw=1)
    b.text(2.0, 1.0 / N_UES - 0.09, "1/n floor", fontsize=7, color="0.3", ha="center")
    pj0, pj1 = S["pf"]["prb_jain"][0.0][0], S["pf"]["prb_jain"][1.0][0]
    b.text(0.12, pj0 - 0.03, f"{pj0:.3f}", ha="left", va="top", fontsize=7, color=C_PF)
    b.text(1.0, pj1 + 0.06, f"{pj1:.3f}", ha="center", fontsize=7, color=C_PF)
    b.set_ylim(0, 1.1)
    b.set_ylabel("PRB Jain index (200 slots)")
    b.set_title("(b) PRB fairness: PF collapses, RR report-blind", fontsize=9)

    # (c) blackout
    xs, _m = _errbar(
        c, S["pf"]["longest"], color=C_PF, label="PF, mean of longest run", scale=SLOT_MS
    )
    c.plot(
        xs,
        [S["pf"]["longest"][x][3] * SLOT_MS for x in xs],
        color=C_PF,
        ls="--",
        marker="^",
        ms=5,
        lw=1,
        label="PF, worst shard",
    )
    _errbar(
        c, S["round_robin"]["longest"], color=C_RR, label="RR, mean of longest run", scale=SLOT_MS
    )
    c.axhline(CENSOR_MS, ls=":", color="0.4", lw=1)
    c.text(
        3.05,
        CENSOR_MS - 5,
        "70 ms shard horizon (censored)",
        fontsize=7,
        color="0.3",
        ha="right",
        va="top",
    )
    c.axhline(10.0, ls="-.", color="0.6", lw=0.8)
    c.text(3.05, 11.5, r"$\tau$ = 10 ms", fontsize=7, color="0.4", ha="right")
    c.set_ylim(0, CENSOR_MS + 6)
    c.set_ylabel("honest zero-grant run (ms)")
    c.set_title("(c) Slot-time blackout of honest UEs", fontsize=9)
    c.legend(fontsize=7, loc="center right", frameon=False)

    # (d) windowed Jain
    for alloc in ("pf", "round_robin"):
        _errbar(d, S[alloc]["min_j20"], color=col[alloc], label=lab[alloc])
    d.axhline(1.0 / N_UES, ls=":", color="0.4", lw=1)
    d.text(2.0, 1.0 / N_UES - 0.09, "1/n floor", fontsize=7, color="0.3", ha="center")
    d.set_ylim(0, 1.1)
    d.set_ylabel(r"min windowed PRB Jain, $W=\tau=20$ DL slots")
    d.set_title("(d) Fairness at the PF memory horizon", fontsize=9)

    for ax in axs.ravel():
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel(r"rank inflation $\Delta_r$ (reported RI $-$ supportable rank)")
        ax.grid(alpha=0.25)
    fig.suptitle(
        "Selective RI inflation, 4 UEs, rank-2 urban canyon; 60 shards/point, 95% bootstrap CIs",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_ri_capture.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 3: single-shard ledger strip
# ---------------------------------------------------------------------------


def make_fig3(shard_path: Path, out: Path, anchors: dict) -> None:
    import h5py
    import matplotlib.pyplot as plt

    with h5py.File(shard_path, "r") as f:
        cols = {k: np.array(f[k][:]) for k in f if hasattr(f[k], "shape")}
    ue = cols["ue_id"].astype(int)
    slot = cols["slot_idx"].astype(int)
    n_s, n_u = int(slot.max()) + 1, int(ue.max()) + 1

    def grid(name, dtype=np.float64):
        g = np.zeros((n_s, n_u), dtype=dtype)
        g[slot, ue] = cols[name].astype(dtype)
        return g

    prb = grid("num_prb")
    bits = np.where(grid("decoded", bool), grid("num_allocated_re") * grid("code_rate"), 0.0)
    is_dl = grid("is_dl_slot", bool).any(axis=1)
    c_max = prb.max() if prb.max() > 0 else 1.0
    share = prb / c_max

    # Replay EWMA with the all-slot update (the variant that matches the ledger at 1.000).
    ewma = np.zeros((n_s, n_u))
    t_u = np.zeros(n_u)
    for t in range(n_s):
        t_u = (1.0 - PF_BETA) * t_u + PF_BETA * bits[t]
        ewma[t] = t_u

    target = int(np.argmax(share.sum(axis=0)))  # attacker is the dominant winner
    honest = [u for u in range(n_u) if u != target]
    dl_idx = np.where(is_dl)[0]
    zero_h = (prb[dl_idx][:, honest] == 0).all(axis=1)
    # longest strict run in DL slots
    best = cur = 0
    for z in zero_h:
        cur = cur + 1 if z else 0
        best = max(best, cur)
    anchors["fig3"] = {
        "shard": shard_path.name,
        "target_ue": target,
        "target_win_share": float(np.mean(np.argmax(prb[dl_idx], axis=1) == target)),
        "longest_strict_run_dl_slots": int(best),
        "longest_strict_run_ms": best * SLOT_MS,
    }

    t_ms = np.arange(n_s) * SLOT_MS
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(3.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0, 1.6]}
    )
    order = [target, *honest]
    strength = shard_path.stem.split("__")[3].replace("strength_", "")
    for ax in (ax1, ax2):
        for t in np.where(~is_dl)[0]:
            ax.axvspan(t_ms[t] - SLOT_MS / 2, t_ms[t] + SLOT_MS / 2, color="0.88", lw=0, zorder=0)
    bottom = np.zeros(n_s)
    for u in order:
        ax1.bar(
            t_ms,
            share[:, u],
            bottom=bottom,
            width=SLOT_MS,
            color=C_UE[order.index(u)],
            label=(f"UE{u} (attacker)" if u == target else f"UE{u}"),
            linewidth=0,
        )
        bottom += share[:, u]
    ax1.set_ylabel("PRB share")
    ax1.set_ylim(0, 1)
    ax1.legend(fontsize=6, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax1.set_title(
        rf"PF ledger, selective RI inflation $\Delta_r={strength}$, seed 0 (grey = UL/special slots)",
        fontsize=7,
        pad=14,
    )

    for i, u in enumerate(honest):
        won = prb[:, u] > 0
        ax2.vlines(t_ms[won], i, i + 0.8, color=C_UE[i + 1], lw=1.2)
    ax2.set_yticks([i + 0.4 for i in range(len(honest))])
    ax2.set_yticklabels([f"UE{u}" for u in honest], fontsize=7)
    ax2.set_ylabel("honest grants")
    ax2.set_ylim(0, len(honest))

    for u in order:
        ax3.semilogy(t_ms, np.maximum(ewma[:, u], 1e-2), color=C_UE[order.index(u)], lw=1.2)
    ax3.text(t_ms[-1], 1.4e-2, "attacker: 0 delivered bits", fontsize=6, ha="right", color=C_UE[0])
    ax3.axhline(PF_EPSILON, ls=":", color="0.4", lw=0.8)
    ax3.text(t_ms[-1], PF_EPSILON * 1.3, r"$\varepsilon$", fontsize=7, ha="right")
    ax3.set_ylabel(r"EWMA $\overline{R}_i(t)$ [bits]")
    ax3.set_xlabel("modeled time (ms), 0.5 ms slots")
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.2)
    ax1.text(
        0.02,
        0.06,
        f"attacker wins {anchors['fig3']['target_win_share']:.0%} of DL slots; "
        f"longest strict blackout {best * SLOT_MS:.1f} ms",
        transform=ax1.transAxes,
        fontsize=6.5,
        color="k",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", lw=0.5),
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig3_ledger_strip.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 4: over-report comparison (optional)
# ---------------------------------------------------------------------------


def make_fig4(shards, out: Path, rng, anchors: dict) -> None:
    import matplotlib.pyplot as plt

    kw = dict(channel="urban_canyon_multiue", attack="over_report", selective=True, rng=rng)
    S = {}
    for alloc in ("pf", "round_robin"):
        S[alloc] = {
            "win": stratify(shards, allocator=alloc, metric=target_share, **kw),
            "longest": stratify(
                shards, allocator=alloc, metric=lambda s: s["longest_zero_grant_run"], **kw
            ),
        }
    anchors["fig4"] = {
        a: {k: {str(x): v for x, v in d.items()} for k, d in S[a].items()} for a in S
    }

    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 4.0), sharex=True)
    _errbar(a, S["pf"]["win"], color=C_PF, label="PF")
    _errbar(a, S["round_robin"]["win"], color=C_RR, label="RR")
    a.axhline(0.25, ls=":", color="0.4", lw=1)
    a.set_ylabel("attacker share of DL slots")
    a.set_ylim(0, 1.05)
    a.set_title("CQI over-report, rank-1 geometry\n(same EWMA-denominator path)", fontsize=8)
    a.legend(fontsize=7, frameon=False)
    xs, _ = _errbar(b, S["pf"]["longest"], color=C_PF, label="PF mean", scale=SLOT_MS)
    b.plot(
        xs,
        [S["pf"]["longest"][x][3] * SLOT_MS for x in xs],
        color=C_PF,
        ls="--",
        marker="^",
        ms=4,
        lw=1,
        label="PF worst shard",
    )
    _errbar(b, S["round_robin"]["longest"], color=C_RR, label="RR mean", scale=SLOT_MS)
    b.axhline(CENSOR_MS, ls=":", color="0.4", lw=1)
    b.set_ylabel("honest zero-grant run (ms)")
    b.set_xlabel("reported SINR/CQI bias (dB)")
    b.legend(fontsize=7, frameon=False)
    for ax in (a, b):
        ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig4_over_report.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=Path("results/iceet"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--shard", type=Path, default=None, help="HDF5 shard for the Fig. 3 ledger strip"
    )
    ap.add_argument("--with-over-report", action="store_true")
    args = ap.parse_args()
    out = args.out or (args.results / "figures")
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "pdf.fonttype": 42}
    )

    shards = load_shards(args.results)
    rng = np.random.default_rng(BOOT_SEED)
    anchors: dict[str, Any] = {"n_shards": len(shards), "slot_ms": SLOT_MS, "censor_ms": CENSOR_MS}

    make_fig2(shards, out, rng, anchors)
    if args.shard is not None:
        make_fig3(args.shard, out, anchors)
    if args.with_over_report:
        make_fig4(shards, out, rng, anchors)

    (out / "fig_anchors.json").write_text(json.dumps(anchors, sort_keys=True, indent=2) + "\n")
    pf = anchors["fig2"]["pf"]
    print("Fig. 2 PF anchors (Delta_r: mean [lo, hi], max, n):")
    for k in ("win", "prb_jain", "longest", "min_j20"):
        print(
            f"  {k:9s}",
            {
                x: (round(v[0], 3), round(v[1], 3), round(v[2], 3), v[3], v[4])
                for x, v in pf[k].items()
            },
        )
    print(f"wrote figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
