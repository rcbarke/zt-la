"""Verify the fig_4.png claim anchors against results/rq1/jain_fairness*.json.

The ICEET rewrite re-uses the multi-UE fairness figure (fig_4.png) that
was cut from the INFOCOM manuscript. Every number the new paper prints
from that figure must be recomputed from the committed rq1 emit, not
read off the PNG. This script recomputes the panel values and asserts
the anchors the draft cites.

Anchors (from table_2_multiue_jain_fairness and the INFOCOM Sec. V text)
-------------------------------------------------------------------------
A1  PF throughput Jain: null 0.9993 -> ri_inflate 0.8312
A2  RR throughput Jain: null 0.9946 -> ri_inflate 0.8474
A3  Difference-in-differences (PF drop - RR drop) = +0.0209
A4  PF PRB Jain under ri_inflate = 0.5661; RR PRB Jain = 1.0000 (report-blind)
A5  Lockstep hierarchy: ri_inflate < over_report < harq_tamper ~ null (both allocators)
A6  Selective ri_inflate on the rank-2 channel: cell-wide 0.786-0.797 (PF),
    0.810-0.811 (RR); spared-only >= 0.9647 (PF), >= 0.9975 (RR)
A7  Inversion: under ri_inflate RR > PF on throughput Jain; under
    over_report / harq_tamper PF >= RR (panel c sign pattern)

Usage
-----
    python scripts/analysis/verify_fig4_anchors.py \
        --rq1 results/rq1 [--fig results/figures/fig_4.png]

Exit code 0 iff every anchor holds to the stated tolerance. Prints a
Markdown block ready to paste into the ICEET draft's claim ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

TOL = 5e-4


def _load(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if text.startswith("version https://git-lfs"):
        raise SystemExit(f"{path} is an LFS pointer; run 'git lfs pull' first")
    return json.loads(text)


def _cells(payload: Any) -> list[dict[str, Any]]:
    """Normalize the emit payload to a flat list of cell dicts."""
    if isinstance(payload, dict):
        for key in ("cells", "rows", "table"):
            if key in payload and isinstance(payload[key], list):
                return payload[key]
        # dict-of-cells keyed by "allocator|attack"
        vals = [v for v in payload.values() if isinstance(v, dict) and "allocator" in v]
        if vals:
            return vals
    if isinstance(payload, list):
        return payload
    raise SystemExit("unrecognized jain_fairness payload shape; inspect keys and adjust _cells()")


def _mean(cell: dict[str, Any], form: str) -> float:
    """Pull the bootstrap mean for ``form`` in {'throughput', 'prb', 'cell', 'spared'}.

    Key names mirror ``attacks.impact.jain_fairness._cell_to_jsonable`` /
    ``_selective_cell_to_jsonable``: ``<form>_jain_ci = {mean, lower, upper}``.
    """
    ci = cell.get(f"{form}_jain_ci")
    if not isinstance(ci, dict) or "mean" not in ci:
        raise KeyError(f"no {form}_jain_ci in cell keys {sorted(cell)}")
    return float(ci["mean"])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--rq1", type=Path, default=Path("results/rq1"))
    ap.add_argument("--fig", type=Path, default=None)
    args = ap.parse_args()

    lock = _cells(_load(args.rq1 / "jain_fairness.json"))
    sel = _cells(_load(args.rq1 / "jain_fairness_selective.json"))

    def lk(allocator: str, attack: str) -> dict[str, Any]:
        for c in lock:
            if c.get("allocator") == allocator and c.get("attack") == attack:
                return c
        raise SystemExit(f"lockstep cell {allocator}/{attack} missing")

    def sk(allocator: str, attack: str, target: int) -> dict[str, Any]:
        for c in sel:
            if (
                c.get("allocator") == allocator
                and c.get("attack") == attack
                and int(c.get("target_ue_id", -1)) == target
            ):
                return c
        raise SystemExit(f"selective cell {allocator}/{attack}/ue{target} missing")

    checks: list[tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))

    pf_null = _mean(lk("pf", "null"), "throughput")
    pf_ri = _mean(lk("pf", "ri_inflate"), "throughput")
    rr_null = _mean(lk("round_robin", "null"), "throughput")
    rr_ri = _mean(lk("round_robin", "ri_inflate"), "throughput")
    chk(
        "A1 PF null->ri",
        abs(pf_null - 0.9993) < TOL and abs(pf_ri - 0.8312) < TOL,
        f"{pf_null:.4f}->{pf_ri:.4f}",
    )
    chk(
        "A2 RR null->ri",
        abs(rr_null - 0.9946) < TOL and abs(rr_ri - 0.8474) < TOL,
        f"{rr_null:.4f}->{rr_ri:.4f}",
    )
    did = (pf_null - pf_ri) - (rr_null - rr_ri)
    chk("A3 DiD", abs(did - 0.0209) < TOL, f"{did:+.4f}")
    pf_prb = _mean(lk("pf", "ri_inflate"), "prb")
    rr_prb = _mean(lk("round_robin", "ri_inflate"), "prb")
    chk(
        "A4 PRB Jain",
        abs(pf_prb - 0.5661) < TOL and abs(rr_prb - 1.0) < TOL,
        f"PF {pf_prb:.4f} RR {rr_prb:.4f}",
    )
    for alloc in ("pf", "round_robin"):
        t = {
            a: _mean(lk(alloc, a), "throughput")
            for a in ("null", "harq_tamper", "over_report", "ri_inflate")
        }
        ok = (
            t["ri_inflate"] < t["over_report"] < t["harq_tamper"]
            and abs(t["harq_tamper"] - t["null"]) < 0.01
        )
        chk(f"A5 hierarchy {alloc}", ok, " > ".join(f"{a}={v:.4f}" for a, v in t.items()))
    for alloc, lo_cw, hi_cw, lo_sp in (
        ("pf", 0.786, 0.797, 0.9647),
        ("round_robin", 0.810, 0.811, 0.9975),
    ):
        cw = [_mean(sk(alloc, "ri_inflate", u), "cell") for u in range(4)]
        sp = [_mean(sk(alloc, "ri_inflate", u), "spared") for u in range(4)]
        ok = lo_cw - TOL <= min(cw) and max(cw) <= hi_cw + TOL and min(sp) >= lo_sp - TOL
        chk(
            f"A6 selective {alloc}",
            ok,
            f"cell-wide {min(cw):.4f}-{max(cw):.4f}; spared >= {min(sp):.4f}",
        )
    drops = {}
    for a in ("harq_tamper", "over_report", "ri_inflate"):
        drops[a] = (pf_null - _mean(lk("pf", a), "throughput")) - (
            rr_null - _mean(lk("round_robin", a), "throughput")
        )
    ok = drops["ri_inflate"] > 0 and drops["over_report"] <= 0 and drops["harq_tamper"] <= 0.002
    chk("A7 panel-c signs", ok, " ".join(f"{a}:{d:+.4f}" for a, d in drops.items()))

    if args.fig is not None and args.fig.is_file():
        sha = hashlib.sha256(args.fig.read_bytes()).hexdigest()
        chk("fig_4.png present", True, f"sha256={sha[:12]}")

    print("| anchor | ok | value |")
    print("|---|---|---|")
    for name, ok, detail in checks:
        print(f"| {name} | {'yes' if ok else 'NO'} | {detail} |")
    failed = [n for n, ok, _ in checks if not ok]
    if failed:
        print(f"\nFAILED: {failed}", file=sys.stderr)
        return 1
    print("\nall anchors hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
