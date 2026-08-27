"""Slot-time PRB-starvation metrics for the ICEET PF/RI-inflation rewrite.

Ports the scheduler-native denial metrics from the OAI PRB-starvation
paper (starved-slot %, strict blackout run lengths, windowed Jain J(t))
onto the Wheatley-CSI v1 multi-UE shards, stratified by allocator,
attack, strength, and (for selective shards) target UE.

Why this exists
---------------
``results/rq1/jain_fairness*.json`` reports one per-shard Jain index
(200-slot aggregate). The PRB-starvation paper's argument lives at slot
cadence: contiguous zero-grant runs and windowed fairness. This script
computes those quantities from the per-slot ledger that every
Wheatley-CSI multi-UE shard already carries (``ue_id``, ``slot_idx``,
``num_prb``, ``num_allocated_re``, ``decoded``, ``code_rate``,
``sinr_true_db``, ``is_dl_slot``).

It also replays the PF decision offline from the recorded per-UE
delivered bits and channel-grounded SINR (beta = 0.05, epsilon = 1.0,
winner-take-all) and reports the fraction of DL slots where the
replayed argmax matches the recorded winner. That match rate is the
claim-anchoring gate for the RI threat-surface derivation: it proves
the rank-inflation harm reaches the allocator only through the EWMA
denominator (delivered bits), never through the numerator (true SINR).

Outputs (byte-stable, sort_keys=True, indent=2)
-----------------------------------------------
``<out>/pf_ri_starvation_slot_time.json``  -- per-cell metrics + CIs
``<out>/pf_ri_starvation_slot_time.csv``   -- flat table for LaTeX
``<out>/pf_ri_starvation_slot_time.md``    -- human-readable table
``<out>/pf_ri_per_shard.jsonl``            -- one line per shard (raw)

Usage (is-win-14, wheatley-csi venv)
------------------------------------
    python scripts/analysis/pf_ri_starvation_slot_time.py \
        --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<sha>.json \
        --output results/iceet

Paste back the .md and .json (the .jsonl is optional; it feeds
``pf_ri_capture_model.py``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from attacks.impact.replay import FrozenRelease, load_frozen_release

# PF allocator constants -- mirror harness.offline_runner.ProportionalFairPRBAllocator
PF_BETA = 0.05
PF_EPSILON = 1.0
PF_TAU_SLOTS = round(1.0 / PF_BETA)  # 20 slots = 10 ms at mu=1

# Windows (slots) for the rolling PRB-Jain. tau, 2 tau, and the 40-slot TDD period.
JAIN_WINDOWS_SLOTS = (PF_TAU_SLOTS, 2 * PF_TAU_SLOTS, 40)

# Attacks in the lockstep and selective blocks. Strength stratified where present.
LOCKSTEP_CHANNEL = "urban_canyon_multiue"
SELECTIVE_CHANNEL = "urban_canyon_multiue_mimo"
LOCKSTEP_ATTACKS = ("null", "harq_tamper", "over_report", "ri_inflate")
SELECTIVE_ATTACKS = ("pmi_randomize", "ri_inflate")
# Selective CQI attacks on the rank-1 channel: the contrast showing PF protects on CQI paths.
SELECTIVE_CQI_ATTACKS = ("over_report",)
ALLOCATORS = ("pf", "round_robin")

BOOTSTRAP_N = 5000
BOOTSTRAP_SEED = 20260912  # ICEET deadline as a seed; frozen
CI_LEVEL = 0.95


# ---------------------------------------------------------------------------
# Per-shard ledger reconstruction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ledger:
    """Per-slot per-UE PRB ledger for one shard.

    Arrays are shaped ``(n_slots, n_ues)``. ``prb`` is the granted PRB
    count; ``bits`` is the first-attempt delivered-bits proxy
    (``num_allocated_re * code_rate * decoded``); ``sinr_db`` is the
    channel-grounded SINR the PF allocator scores on; ``is_dl`` is the
    per-slot downlink mask.
    """

    prb: np.ndarray
    bits: np.ndarray
    sinr_db: np.ndarray
    decoded: np.ndarray
    scheduled_rank: np.ndarray
    is_dl: np.ndarray
    n_prb_max: int

    @property
    def n_slots(self) -> int:
        return int(self.prb.shape[0])

    @property
    def n_ues(self) -> int:
        return int(self.prb.shape[1])


def _load_columns(shard_path: Path) -> dict[str, np.ndarray]:
    import h5py

    columns: dict[str, np.ndarray] = {}
    with h5py.File(shard_path, "r") as f:
        for name in f:
            dset = f[name]
            if hasattr(dset, "shape"):
                columns[name] = np.array(dset[:], copy=True)
    return columns


def build_ledger(columns: dict[str, np.ndarray]) -> Ledger:
    ue_id = columns["ue_id"].astype(np.int64)
    slot = columns["slot_idx"].astype(np.int64)
    n_ues = int(ue_id.max()) + 1
    n_slots = int(slot.max()) + 1
    if ue_id.size != n_ues * n_slots:
        raise ValueError(
            f"ledger is not dense: {ue_id.size} records for {n_ues} UEs x {n_slots} slots"
        )

    def grid(name: str, dtype: Any) -> np.ndarray:
        g = np.zeros((n_slots, n_ues), dtype=dtype)
        g[slot, ue_id] = columns[name].astype(dtype)
        return g

    prb = grid("num_prb", np.int64)
    re_alloc = grid("num_allocated_re", np.float64)
    code_rate = grid("code_rate", np.float64)
    decoded = grid("decoded", np.bool_)
    sinr_db = grid("sinr_true_db", np.float64)
    rank = (
        grid("scheduled_rank", np.int64) if "scheduled_rank" in columns else grid("rank", np.int64)
    )
    is_dl_grid = grid("is_dl_slot", np.bool_)
    is_dl = is_dl_grid.any(axis=1)
    bits = np.where(decoded, re_alloc * code_rate, 0.0)
    n_prb_max = int(prb.max()) if prb.size else 0
    return Ledger(
        prb=prb,
        bits=bits,
        sinr_db=sinr_db,
        decoded=decoded,
        scheduled_rank=rank,
        is_dl=is_dl,
        n_prb_max=n_prb_max,
    )


# ---------------------------------------------------------------------------
# Slot-time metrics (ported from the OAI PRB-starvation paper Sec. III)
# ---------------------------------------------------------------------------


def jains_index(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=np.float64)
    s = float(v.sum())
    if s <= 0.0:
        return float("nan")
    return float(s * s / (v.size * float((v * v).sum())))


def run_lengths(mask: np.ndarray) -> list[int]:
    """Lengths of maximal True runs in a boolean 1-D mask."""
    out: list[int] = []
    n = 0
    for m in mask:
        if m:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def windowed_prb_jain(prb_dl: np.ndarray, window: int) -> np.ndarray:
    """Rolling PRB Jain over ``window`` consecutive DL slots.

    Winner-take-all allocation makes the instantaneous J(t) = 1/n on
    every DL slot regardless of policy, so the slot-time fairness
    signal is carried by short windows. ``window = tau = 20`` DL slots
    is the PF memory horizon and the natural choice.
    """
    n = prb_dl.shape[0]
    if n < window:
        return np.full(0, np.nan)
    c = np.cumsum(np.vstack([np.zeros((1, prb_dl.shape[1])), prb_dl]), axis=0)
    sums = c[window:] - c[:-window]
    return np.array([jains_index(row) for row in sums], dtype=np.float64)


def replay_pf_match(ledger: Ledger, *, update_on_all_slots: bool) -> tuple[float, int]:
    """Replay the PF argmax from recorded evidence; return (match rate, n DL slots).

    ``update_on_all_slots`` selects whether the EWMA advances on UL/S
    slots (with zero delivered bits) or only on DL slots. The harness
    calls ``allocate``/``update`` every slot, so ``True`` is the
    expected match; both are reported so the gate is self-diagnosing.
    """
    t_u = np.zeros(ledger.n_ues, dtype=np.float64)
    matched = 0
    n_dl = 0
    for t in range(ledger.n_slots):
        if ledger.is_dl[t]:
            se = np.log2(1.0 + 10.0 ** (ledger.sinr_db[t] / 10.0))
            scores = se / (t_u + PF_EPSILON)
            pred = int(np.argmax(scores))
            rec_prb = ledger.prb[t]
            rec = int(np.argmax(rec_prb)) if rec_prb.max() > 0 else -1
            n_dl += 1
            matched += int(pred == rec)
        if ledger.is_dl[t] or update_on_all_slots:
            t_u = (1.0 - PF_BETA) * t_u + PF_BETA * ledger.bits[t]
    return (matched / n_dl if n_dl else float("nan")), n_dl


@dataclass(frozen=True)
class ShardMetrics:
    scenario_id: str
    channel: str
    allocator: str
    attack: str
    strength: float
    seed: int
    target_ue: int
    n_ues: int
    n_dl_slots: int
    # Allocation / capture
    win_share: tuple[float, ...]  # fraction of DL slots each UE won
    max_sinr_win_share: float  # fraction of DL slots won by the best-true-SINR UE
    target_win_share: float  # selective: target UE's win share; lockstep: nan
    prb_jain_200: float
    tput_jain_200: float
    # Starvation (per-UE zero-grant runs over DL slots, in slots)
    starved_slot_pct_all_benign: float  # % DL slots where ALL non-target UEs get 0 PRB
    benign_runs_gt_tau_pct: float  # % of benign zero-grant runs longer than tau (20 slots)
    longest_zero_grant_run: int  # max over UEs (lockstep) / over spared UEs (selective)
    p95_zero_grant_run: float
    # Windowed fairness
    min_jain_w20: float
    med_jain_w20: float
    min_jain_w40: float
    # Reliability path (why the EWMA denominator collapses)
    decode_rate: tuple[float, ...]  # per-UE first-attempt decode rate over won DL slots
    mean_scheduled_rank: tuple[float, ...]
    mean_sinr_true_db: tuple[float, ...]  # per-UE channel-grounded SINR (PF numerator input)
    mean_bits_per_served_slot: tuple[float, ...]  # per-UE delivered bits on won+decoded slots
    # PF replay gate
    pf_replay_match_all_slots: float
    pf_replay_match_dl_only: float


def compute_shard(entry: dict[str, Any], ledger: Ledger) -> ShardMetrics:
    tup = entry.get("scenario_tuple", {})
    target = tup.get("selective_target_ue_id")
    target_ue = int(target) if target is not None else -1
    dl = ledger.is_dl
    prb_dl = ledger.prb[dl]
    bits_dl = ledger.bits[dl]
    sinr_dl = ledger.sinr_db[dl]
    n_dl = int(prb_dl.shape[0])
    n_ues = ledger.n_ues

    winners = np.argmax(prb_dl, axis=1)
    has_grant = prb_dl.max(axis=1) > 0
    win_share = tuple(
        float(np.mean((winners == u) & has_grant)) if n_dl else float("nan") for u in range(n_ues)
    )
    best_sinr = np.argmax(sinr_dl, axis=1)
    max_sinr_win = float(np.mean((winners == best_sinr) & has_grant)) if n_dl else float("nan")

    benign = [u for u in range(n_ues) if u != target_ue]
    zero = prb_dl[:, benign] == 0
    all_benign = float(100.0 * np.mean(zero.all(axis=1))) if n_dl else float("nan")
    runs: list[int] = []
    for j, _u in enumerate(benign):
        runs.extend(run_lengths(zero[:, j]))
    longest = int(max(runs)) if runs else 0
    gt_tau = float(100.0 * np.mean(np.array(runs) > PF_TAU_SLOTS)) if runs else 0.0
    p95 = float(np.percentile(runs, 95)) if runs else 0.0

    j20 = windowed_prb_jain(prb_dl, 20)
    j40 = windowed_prb_jain(prb_dl, 40)

    decode_rate = []
    for u in range(n_ues):
        won = (winners == u) & has_grant
        decode_rate.append(float(ledger.decoded[dl][won, u].mean()) if won.any() else float("nan"))
    mean_rank = tuple(float(ledger.scheduled_rank[dl][:, u].mean()) for u in range(n_ues))
    mean_sinr = tuple(float(sinr_dl[:, u].mean()) for u in range(n_ues))
    bits_served = []
    for u in range(n_ues):
        won_ok = (winners == u) & has_grant & ledger.decoded[dl][:, u]
        bits_served.append(float(bits_dl[won_ok, u].mean()) if won_ok.any() else 0.0)

    m_all, _ = replay_pf_match(ledger, update_on_all_slots=True)
    m_dl, _ = replay_pf_match(ledger, update_on_all_slots=False)
    is_pf = tup.get("allocator") == "pf"

    return ShardMetrics(
        scenario_id=str(entry.get("scenario_id", "")),
        channel=str(tup.get("channel", "")),
        allocator=str(tup.get("allocator", "")),
        attack=str(tup.get("attack", "")),
        strength=float(tup.get("strength_value", 0.0) or 0.0),
        seed=int(tup.get("seed", -1)),
        target_ue=target_ue,
        n_ues=n_ues,
        n_dl_slots=n_dl,
        win_share=win_share,
        max_sinr_win_share=max_sinr_win,
        target_win_share=win_share[target_ue] if target_ue >= 0 else float("nan"),
        prb_jain_200=jains_index(prb_dl.sum(axis=0)),
        tput_jain_200=jains_index(bits_dl.sum(axis=0)),
        starved_slot_pct_all_benign=all_benign,
        benign_runs_gt_tau_pct=gt_tau,
        longest_zero_grant_run=longest,
        p95_zero_grant_run=p95,
        min_jain_w20=float(np.nanmin(j20)) if j20.size else float("nan"),
        med_jain_w20=float(np.nanmedian(j20)) if j20.size else float("nan"),
        min_jain_w40=float(np.nanmin(j40)) if j40.size else float("nan"),
        decode_rate=tuple(decode_rate),
        mean_scheduled_rank=mean_rank,
        mean_sinr_true_db=mean_sinr,
        mean_bits_per_served_slot=tuple(bits_served),
        pf_replay_match_all_slots=m_all if is_pf else float("nan"),
        pf_replay_match_dl_only=m_dl if is_pf else float("nan"),
    )


# ---------------------------------------------------------------------------
# Cell aggregation
# ---------------------------------------------------------------------------

CELL_SCALARS = (
    "prb_jain_200",
    "tput_jain_200",
    "max_sinr_win_share",
    "target_win_share",
    "starved_slot_pct_all_benign",
    "benign_runs_gt_tau_pct",
    "longest_zero_grant_run",
    "p95_zero_grant_run",
    "min_jain_w20",
    "med_jain_w20",
    "min_jain_w40",
    "pf_replay_match_all_slots",
    "pf_replay_match_dl_only",
)


def bootstrap_ci(v: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float(v[0]), float(v[0])
    idx = rng.integers(0, v.size, size=(BOOTSTRAP_N, v.size))
    means = v[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * (1 - CI_LEVEL) / 2))
    hi = float(np.percentile(means, 100 * (1 + CI_LEVEL) / 2))
    return float(v.mean()), lo, hi


def select(
    release: FrozenRelease, *, channel: str, allocator: str, attack: str, selective: bool
) -> list[dict]:
    """Lockstep cells have ``selective_target_ue_id is None``; selective cells carry an int."""
    out = []
    for e in release.manifest.get("scenarios", []):
        if e.get("error") is not None:
            continue
        tup = e.get("scenario_tuple", {})
        if int(tup.get("num_ues", 1)) <= 1:
            continue
        if tup.get("channel") != channel or tup.get("allocator") != allocator:
            continue
        if tup.get("attack") != attack:
            continue
        if (tup.get("selective_target_ue_id") is not None) != selective:
            continue
        out.append(e)
    out.sort(key=lambda e: str(e.get("scenario_id", "")))
    return out


def resolve_shard(release: FrozenRelease, entry: dict[str, Any]) -> Path:
    """Resolve by basename against the manifest dir first.

    The frozen manifest records absolute paths captured on the generating
    checkout (e.g. /home/ryan/closing-the-loop/...); after a repo move those
    paths no longer exist even though the shards sit next to the manifest.
    """
    local = release.manifest_dir / Path(entry["shard_path"]).name
    if local.is_file():
        return local
    return release.resolve_shard_path(entry)


def aggregate(shards: list[ShardMetrics], rng: np.random.Generator) -> dict[str, Any]:
    cell: dict[str, Any] = {"n_shards": len(shards)}
    for name in CELL_SCALARS:
        v = np.array([getattr(s, name) for s in shards], dtype=np.float64)
        mean, lo, hi = bootstrap_ci(v, rng)
        cell[name] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
    # Per-UE vectors: mean over shards
    for name in (
        "win_share",
        "decode_rate",
        "mean_scheduled_rank",
        "mean_sinr_true_db",
        "mean_bits_per_served_slot",
    ):
        rows = np.array([getattr(s, name) for s in shards], dtype=np.float64)
        cell[name] = [float(x) for x in np.nanmean(rows, axis=0)] if rows.size else []
    # Worst-case blackout across shards (the paper's headline run-length statistic)
    cell["longest_zero_grant_run_max"] = int(
        max((s.longest_zero_grant_run for s in shards), default=0)
    )
    return cell


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=_REPO_ROOT / "results" / "iceet")
    ap.add_argument("--max-shards-per-cell", type=int, default=0, help="0 = all (debug aid)")
    args = ap.parse_args()

    release = load_frozen_release(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    per_shard_path = args.output / "pf_ri_per_shard.jsonl"
    cells: dict[str, Any] = {}
    n_total = 0
    with per_shard_path.open("w", encoding="ascii") as fh:
        blocks = [
            (LOCKSTEP_CHANNEL, LOCKSTEP_ATTACKS, False),
            (SELECTIVE_CHANNEL, SELECTIVE_ATTACKS, True),
            (LOCKSTEP_CHANNEL, SELECTIVE_CQI_ATTACKS, True),
        ]
        for channel, attacks, selective in blocks:
            for allocator in ALLOCATORS:
                for attack in attacks:
                    entries = select(
                        release,
                        channel=channel,
                        allocator=allocator,
                        attack=attack,
                        selective=selective,
                    )
                    if args.max_shards_per_cell:
                        entries = entries[: args.max_shards_per_cell]
                    by_stratum: dict[tuple[float, int], list[ShardMetrics]] = {}
                    for e in entries:
                        path = resolve_shard(release, e)
                        if not path.is_file():
                            print(f"[skip] missing shard {path}", file=sys.stderr)
                            continue
                        ledger = build_ledger(_load_columns(path))
                        m = compute_shard(e, ledger)
                        fh.write(json.dumps(asdict(m), sort_keys=True) + "\n")
                        by_stratum.setdefault((m.strength, m.target_ue), []).append(m)
                        n_total += 1
                    for (strength, target), shards in sorted(by_stratum.items()):
                        regime = "selective" if selective else "lockstep"
                        key = f"{regime}|{channel}|{allocator}|{attack}|s={strength:g}|target={target}"
                        cells[key] = aggregate(shards, rng)
                        cells[key].update(
                            {
                                "channel": channel,
                                "allocator": allocator,
                                "attack": attack,
                                "strength": strength,
                                "target_ue": target,
                            }
                        )
                    print(f"{channel:28s} {allocator:12s} {attack:14s} shards={len(entries)}")

    payload = {
        "cells": cells,
        "constants": {
            "pf_beta": PF_BETA,
            "pf_epsilon": PF_EPSILON,
            "pf_tau_slots": PF_TAU_SLOTS,
            "jain_windows_slots": list(JAIN_WINDOWS_SLOTS),
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "ci_level": CI_LEVEL,
        },
        "manifest_sha256": release.manifest_sha256,
        "n_shards": n_total,
    }
    json_path = args.output / "pf_ri_starvation_slot_time.json"
    json_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="ascii")

    # Flat CSV + MD
    cols = ["cell", "n_shards", *CELL_SCALARS, "longest_zero_grant_run_max"]
    csv_path = args.output / "pf_ri_starvation_slot_time.csv"
    with csv_path.open("w", newline="", encoding="ascii") as fh:
        w = csv.writer(fh)
        w.writerow([*cols, "win_share", "decode_rate", "mean_scheduled_rank"])
        for key, c in cells.items():
            row = [key, c["n_shards"]]
            row.extend(f"{c[name]['mean']:.4f}" for name in CELL_SCALARS)
            row.append(c["longest_zero_grant_run_max"])
            row.append(" ".join(f"{x:.3f}" for x in c["win_share"]))
            row.append(" ".join(f"{x:.3f}" for x in c["decode_rate"]))
            row.append(" ".join(f"{x:.2f}" for x in c["mean_scheduled_rank"]))
            w.writerow(row)

    md_path = args.output / "pf_ri_starvation_slot_time.md"
    hdr = (
        "| cell | n | PRB J | tput J | maxSINR win | target win | starved all % | runs>tau % | "
        "longest 0-grant (max) | min J_w20 | PF replay (all/dl) | win share | decode rate | rank |"
    )
    title = f"# Slot-time PF/RI starvation (manifest {release.short_sha})"
    lines = [title, "", hdr, "|" + "---|" * 14]
    for key, c in cells.items():

        def g(n: str, _c: dict[str, Any] = c) -> float:
            return float(_c[n]["mean"])

        lines.append(
            f"| {key} | {c['n_shards']} | {g('prb_jain_200'):.3f} | {g('tput_jain_200'):.3f} | "
            f"{g('max_sinr_win_share'):.3f} | {g('target_win_share'):.3f} | "
            f"{g('starved_slot_pct_all_benign'):.1f} | {g('benign_runs_gt_tau_pct'):.1f} | "
            f"{g('longest_zero_grant_run'):.1f} ({c['longest_zero_grant_run_max']}) | "
            f"{g('min_jain_w20'):.3f} | {g('pf_replay_match_all_slots'):.3f}/{g('pf_replay_match_dl_only'):.3f} | "
            f"{' '.join(f'{x:.2f}' for x in c['win_share'])} | "
            f"{' '.join(f'{x:.2f}' for x in c['decode_rate'])} | "
            f"{' '.join(f'{x:.1f}' for x in c['mean_scheduled_rank'])} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="ascii")

    sha = hashlib.sha256(json_path.read_bytes()).hexdigest()[:12]
    print(f"wrote {json_path} ({sha}), {csv_path}, {md_path}, {per_shard_path}; shards={n_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
