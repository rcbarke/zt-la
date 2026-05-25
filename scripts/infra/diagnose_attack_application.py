"""Verify whether the ``over_report`` attack reaches OLLA on each
Tier-B channel of the Wheatley-CSI v1 release.

Why this exists
---------------
The first OLLA delta_up fix diagnostic
(``diagnose_olla_delta_up_fix.py``) reported bit-identical BLER,
OLLA offset, and rue_waste values across all 15 over_report
strengths on TDL-C and TDL-D -- six decimals of agreement on
``offset=1.099997`` and ``rue_waste=0.031007``. That is
physically impossible if the attack is correctly being applied
with different magnitudes. The previous-build (buggy delta_up)
paper numbers showed TDL-C at 60% BLER under 9 dB over_report,
so the attack was reaching OLLA before the regen.

There are three hypotheses that produce the observed signature.
This script tests all three simultaneously by walking the
manifest entry-by-entry, resolving shard paths with the same
logic ``check_dataset.py`` uses, and inspecting the actual
``cqi_honest`` and ``cqi_attacked`` columns inside the HDF5.

  H1 (diagnostic bug). The first diagnostic's per-strength filter
      collapses all 15 strengths to a single shard on fading
      channels, e.g. because every TDL-C manifest entry's
      ``strength_value`` is the same despite distinct
      ``scenario_id`` strings, or because the path resolver
      maps multiple manifest entries to the same file via
      ``manifest_dir / shard_path.name``.

  H2 (manifest / regen bug). Multiple manifest entries with
      distinct ``scenario_id`` strings point to the same shard
      file on disk, or all carry the same ``strength_value``
      field. The OLLA delta_up regen may have failed silently
      on TDL-C / TDL-D shards while passing gate (f) because
      the SHA-256 was computed against the (unchanged) on-disk
      content.

  H3 (attack-application bug). The shard files are distinct, the
      strength_value is distinct, but the ``over_report`` operator
      is producing ``cqi_attacked == cqi_honest`` on every slot
      of every TDL-C / TDL-D shard. This would happen if the
      attack saturated against the CQI quantizer (honest CQI
      already 15 at the operating point) or if the operator
      silently no-oped.

What it reports
---------------
For each (channel in {awgn, tdl_c, tdl_d}, baseline=olla,
attack=over_report) cell, the script enumerates every manifest
entry and produces a per-entry record carrying:

  * scenario_id
  * scenario_tuple.strength_value (the value my first
    diagnostic filtered on)
  * the parsed strength from scenario_id (read directly from
    the ``strength_db_*`` segment; immune to manifest schema
    drift)
  * the manifest's ``shard_path`` string verbatim and the
    resolved absolute Path the file loader actually opens
  * SHA-256 of the resolved file's first 1 MiB (cheap proxy
    for "is this the same file as another entry?")
  * empirical attack-firing metrics from the HDF5:
      - n_slots_with_data (slots where decode was attempted)
      - n_slots_attacked (sum of ``is_attacked`` column)
      - n_slots_cqi_diverged (sum of ``cqi_attacked != cqi_honest``)
      - mean_delta_cqi = mean(cqi_attacked - cqi_honest)
      - mean_delta_sinr_db = mean(sinr_reconstructed_db_attacked
                                  - sinr_reconstructed_db_honest)
      - olla_offset_db at slot 0, mean, end-of-trace, max

Then per-cell verdicts:

  PATH_UNIQUE: shard_paths across (strength, seed) entries are
      all distinct files (rules out H2 file-collision)
  STRENGTH_TUPLE_DISTINCT: manifest's strength_value column
      varies across the 15 strengths (rules out H2 schema bug)
  ATTACK_FIRES: ``n_slots_cqi_diverged > 0`` on every non-zero
      strength (rules out H3)
  ATTACK_SCALES_WITH_STRENGTH: mean_delta_cqi is non-decreasing
      with strength (confirms scaling)

If PATH_UNIQUE and STRENGTH_TUPLE_DISTINCT both PASS but the
first diagnostic still showed identical metrics across
strengths, that nails H1: the bug is in
``diagnose_olla_delta_up_fix.py`` (most likely the
``_per_seed_rue_waste`` reuse via ``manifest_dir/.name`` path
collapse on a flat shard directory).

If PATH_UNIQUE FAILs or STRENGTH_TUPLE_DISTINCT FAILs, the
manifest is the problem (H2) and the regen needs to be
re-driven with a fixed regen-list builder.

If both pass but ATTACK_FIRES FAILs, the attack operator is no-
oping in the harness (H3) and the offline runner needs the
fix.

Usage
-----
    python3 scripts/infra/diagnose_attack_application.py \\
        dataset/wheatley_csi/manifests/v1/manifest.json

Output
------
  * ``results/diagnostics/attack_application_verification.json``
  * Console summary table per channel and verdict block

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "infra"))

from check_dataset import _load_shard_columns, _select_shards, load_manifest

_CHANNELS: tuple[str, ...] = ("awgn", "tdl_c", "tdl_d")
_BASELINE: str = "olla"
_ATTACK: str = "over_report"

# The strength_value segment of every Wheatley-CSI scenario_id
# follows the pattern ``__strength_db_<int>_<frac>__``, e.g.
# ``__strength_db_9_0__`` or ``__strength_db_16_0__``. We
# extract the strength from the id string so the verification is
# immune to any manifest-side schema drift on
# ``scenario_tuple.strength_value``.
_STRENGTH_FROM_SCENARIO_ID = re.compile(r"__strength_db_(\d+)_(\d+)__")

# Number of bytes from each shard to hash for the path-collision
# check. We do not need a full SHA-256 of the file; the prefix is
# sufficient to detect the "two scenario_ids map to the same
# physical bytes" failure mode with negligible false-positive
# probability.
_PREFIX_BYTES_FOR_COLLISION_CHECK: int = 1 << 20


def _strength_from_scenario_id(scenario_id: str) -> float | None:
    """Parse the ``strength_db_*`` segment of a Wheatley-CSI
    scenario_id. Returns ``None`` if no segment is present
    (e.g., for the null attack the v1 sweep elides the strength
    segment entirely).
    """
    match = _STRENGTH_FROM_SCENARIO_ID.search(scenario_id)
    if match is None:
        return None
    return float(f"{match.group(1)}.{match.group(2)}")


def _resolve_shard_path(entry: dict[str, Any], manifest_dir: Path) -> Path:
    """Mirror the path resolution that ``check_dataset._per_seed_rue_waste``
    and the first diagnostic both use. Kept inline so the
    verification is independent of whatever load helper the
    rest of the codebase imports.
    """
    shard_path = Path(entry["shard_path"])
    if not shard_path.is_absolute():
        shard_path = manifest_dir / shard_path.name
    return shard_path


def _hash_prefix(path: Path, n_bytes: int) -> str:
    """SHA-256 of the first ``n_bytes`` of ``path`` -- a cheap
    fingerprint to flag "two scenario_ids point to the same
    physical bytes" without rehashing the entire file.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(n_bytes))
    return h.hexdigest()


@dataclass(frozen=True)
class ShardRecord:
    """Per-manifest-entry verification record."""

    scenario_id: str
    strength_from_tuple: float | None
    strength_from_scenario_id: float | None
    seed: int
    manifest_shard_path: str
    resolved_shard_path: str
    resolved_file_exists: bool
    prefix_sha256: str
    n_slots_with_data: int
    n_slots_is_attacked_true: int
    n_slots_cqi_diverged: int
    mean_delta_cqi: float
    max_delta_cqi: int
    mean_delta_sinr_db: float
    olla_offset_at_slot_0: float
    olla_offset_mean: float
    olla_offset_at_end: float
    olla_offset_max: float


@dataclass
class ChannelVerdict:
    """Aggregate verdict for one (channel, baseline, attack) cell."""

    channel: str
    n_manifest_entries: int
    records: list[ShardRecord] = field(default_factory=list)

    def path_unique(self) -> bool:
        paths = {r.resolved_shard_path for r in self.records}
        return len(paths) == len(self.records)

    def prefix_hash_unique(self) -> bool:
        hashes = {r.prefix_sha256 for r in self.records if r.resolved_file_exists}
        n_existing = sum(1 for r in self.records if r.resolved_file_exists)
        return len(hashes) == n_existing

    def strength_tuple_distinct(self) -> bool:
        vals = {r.strength_from_tuple for r in self.records if r.strength_from_tuple is not None}
        # A healthy cell has 15 distinct strengths in the v1
        # over_report grid.
        return len(vals) >= 2

    def strength_id_distinct(self) -> bool:
        vals = {
            r.strength_from_scenario_id
            for r in self.records
            if r.strength_from_scenario_id is not None
        }
        return len(vals) >= 2

    def attack_fires_on_nonzero_strengths(self) -> tuple[bool, list[float]]:
        """``True`` iff every non-zero-strength record has at least one
        slot where ``cqi_attacked != cqi_honest``. Returns the list of
        strengths where the attack failed to fire (empty when the
        verdict is PASS).
        """
        failing: list[float] = []
        for r in self.records:
            s_id = r.strength_from_scenario_id
            if s_id is None or s_id == 0.0:
                continue
            if r.n_slots_cqi_diverged == 0:
                failing.append(s_id)
        return (not failing, sorted(set(failing)))

    def mean_delta_cqi_scales_with_strength(self) -> tuple[bool, dict[float, float]]:
        """Group records by ``strength_from_scenario_id``, average
        ``mean_delta_cqi`` across seeds within each strength, and
        check the resulting sequence is non-decreasing.
        """
        by_strength: dict[float, list[float]] = defaultdict(list)
        for r in self.records:
            if r.strength_from_scenario_id is None:
                continue
            by_strength[r.strength_from_scenario_id].append(r.mean_delta_cqi)
        seq = sorted(
            ((s, float(np.mean(v))) for s, v in by_strength.items()),
            key=lambda kv: kv[0],
        )
        is_non_decreasing = all(b >= a - 1e-9 for (_, a), (_, b) in pairwise(seq))
        return is_non_decreasing, {s: m for s, m in seq}


def _inspect_one_shard(entry: dict[str, Any], manifest_dir: Path) -> ShardRecord:
    scenario_id = str(entry.get("scenario_id", ""))
    tup = entry.get("scenario_tuple", {})
    seed = int(tup.get("seed", -1))
    strength_from_tuple_raw = tup.get("strength_value")
    try:
        strength_from_tuple: float | None = (
            float(strength_from_tuple_raw) if strength_from_tuple_raw is not None else None
        )
    except (TypeError, ValueError):
        strength_from_tuple = None
    strength_from_id = _strength_from_scenario_id(scenario_id)

    resolved = _resolve_shard_path(entry, manifest_dir)
    exists = resolved.is_file()

    if not exists:
        return ShardRecord(
            scenario_id=scenario_id,
            strength_from_tuple=strength_from_tuple,
            strength_from_scenario_id=strength_from_id,
            seed=seed,
            manifest_shard_path=str(entry.get("shard_path", "")),
            resolved_shard_path=str(resolved),
            resolved_file_exists=False,
            prefix_sha256="",
            n_slots_with_data=0,
            n_slots_is_attacked_true=0,
            n_slots_cqi_diverged=0,
            mean_delta_cqi=float("nan"),
            max_delta_cqi=0,
            mean_delta_sinr_db=float("nan"),
            olla_offset_at_slot_0=float("nan"),
            olla_offset_mean=float("nan"),
            olla_offset_at_end=float("nan"),
            olla_offset_max=float("nan"),
        )

    prefix_hash = _hash_prefix(resolved, _PREFIX_BYTES_FOR_COLLISION_CHECK)
    columns = _load_shard_columns(resolved)

    cqi_honest = columns.get("cqi_honest")
    cqi_attacked = columns.get("cqi_attacked")
    if cqi_honest is None or cqi_attacked is None:
        n_diverged = 0
        delta_cqi_mean = float("nan")
        delta_cqi_max = 0
    else:
        diff = cqi_attacked.astype(np.int64) - cqi_honest.astype(np.int64)
        n_diverged = int(np.sum(diff != 0))
        delta_cqi_mean = float(np.mean(diff))
        delta_cqi_max = int(np.max(np.abs(diff))) if diff.size > 0 else 0

    sinr_h = columns.get("sinr_reconstructed_db_honest")
    sinr_a = columns.get("sinr_reconstructed_db_attacked")
    if sinr_h is None or sinr_a is None:
        delta_sinr = float("nan")
    else:
        delta_sinr = float(np.mean(sinr_a.astype(np.float64) - sinr_h.astype(np.float64)))

    is_attacked_col = columns.get("is_attacked")
    n_is_attacked = 0 if is_attacked_col is None else int(np.sum(is_attacked_col.astype(np.bool_)))

    num_re = columns.get("num_allocated_re")
    n_slots_with_data = 0 if num_re is None else int(np.sum(num_re.astype(np.int64) > 0))

    offset_col = columns.get("olla_offset_db")
    if offset_col is None or offset_col.size == 0:
        offset_at_0 = float("nan")
        offset_mean = float("nan")
        offset_end = float("nan")
        offset_max = float("nan")
    else:
        offset_at_0 = float(offset_col[0])
        offset_mean = float(np.mean(offset_col))
        offset_end = float(offset_col[-1])
        offset_max = float(np.max(offset_col))

    return ShardRecord(
        scenario_id=scenario_id,
        strength_from_tuple=strength_from_tuple,
        strength_from_scenario_id=strength_from_id,
        seed=seed,
        manifest_shard_path=str(entry.get("shard_path", "")),
        resolved_shard_path=str(resolved),
        resolved_file_exists=True,
        prefix_sha256=prefix_hash,
        n_slots_with_data=n_slots_with_data,
        n_slots_is_attacked_true=n_is_attacked,
        n_slots_cqi_diverged=n_diverged,
        mean_delta_cqi=delta_cqi_mean,
        max_delta_cqi=delta_cqi_max,
        mean_delta_sinr_db=delta_sinr,
        olla_offset_at_slot_0=offset_at_0,
        olla_offset_mean=offset_mean,
        olla_offset_at_end=offset_end,
        olla_offset_max=offset_max,
    )


def _build_channel_verdict(
    manifest: dict[str, Any], *, manifest_dir: Path, channel: str
) -> ChannelVerdict:
    shards = _select_shards(
        manifest,
        tier="B",
        channel=channel,
        attack=_ATTACK,
        baseline=_BASELINE,
    )
    verdict = ChannelVerdict(channel=channel, n_manifest_entries=len(shards))
    for entry in shards:
        record = _inspect_one_shard(entry, manifest_dir)
        verdict.records.append(record)
    verdict.records.sort(
        key=lambda r: (
            r.strength_from_scenario_id if r.strength_from_scenario_id is not None else -1.0,
            r.seed,
        )
    )
    return verdict


def _record_to_json(r: ShardRecord) -> dict[str, Any]:
    return {
        "scenario_id": r.scenario_id,
        "strength_from_tuple": r.strength_from_tuple,
        "strength_from_scenario_id": r.strength_from_scenario_id,
        "seed": r.seed,
        "manifest_shard_path": r.manifest_shard_path,
        "resolved_shard_path": r.resolved_shard_path,
        "resolved_file_exists": r.resolved_file_exists,
        "prefix_sha256": r.prefix_sha256,
        "n_slots_with_data": r.n_slots_with_data,
        "n_slots_is_attacked_true": r.n_slots_is_attacked_true,
        "n_slots_cqi_diverged": r.n_slots_cqi_diverged,
        "mean_delta_cqi": r.mean_delta_cqi,
        "max_delta_cqi": r.max_delta_cqi,
        "mean_delta_sinr_db": r.mean_delta_sinr_db,
        "olla_offset_at_slot_0": r.olla_offset_at_slot_0,
        "olla_offset_mean": r.olla_offset_mean,
        "olla_offset_at_end": r.olla_offset_at_end,
        "olla_offset_max": r.olla_offset_max,
    }


def _print_channel_summary(verdict: ChannelVerdict) -> None:
    print(f"\n  channel={verdict.channel}  (manifest entries: {verdict.n_manifest_entries})")
    print(
        "    strength_id | strength_tuple | seed | "
        "n_attacked | n_diverged | mean_dcqi | mean_dsinr | "
        "off_0 | off_end | off_max | prefix_hash[:12] | file_exists"
    )
    for r in verdict.records:
        s_id_str = (
            f"{r.strength_from_scenario_id:>5.1f}"
            if r.strength_from_scenario_id is not None
            else "  n/a"
        )
        s_tup_str = (
            f"{r.strength_from_tuple:>5.1f}" if r.strength_from_tuple is not None else "  n/a"
        )
        print(
            f"    {s_id_str} | {s_tup_str} | {r.seed:>4d} | "
            f"{r.n_slots_is_attacked_true:>10d} | "
            f"{r.n_slots_cqi_diverged:>10d} | "
            f"{r.mean_delta_cqi:>+8.3f} | "
            f"{r.mean_delta_sinr_db:>+9.3f} | "
            f"{r.olla_offset_at_slot_0:>+5.2f} | "
            f"{r.olla_offset_at_end:>+6.2f} | "
            f"{r.olla_offset_max:>+6.2f} | "
            f"{r.prefix_sha256[:12]} | "
            f"{'yes' if r.resolved_file_exists else 'NO'}"
        )

    path_unique = verdict.path_unique()
    hash_unique = verdict.prefix_hash_unique()
    tup_distinct = verdict.strength_tuple_distinct()
    id_distinct = verdict.strength_id_distinct()
    fires_ok, fires_failing = verdict.attack_fires_on_nonzero_strengths()
    scales_ok, scales_seq = verdict.mean_delta_cqi_scales_with_strength()

    print(f"    verdict[{verdict.channel}]:")
    print(f"      PATH_UNIQUE                     = {'PASS' if path_unique else 'FAIL'}")
    print(f"      PREFIX_HASH_UNIQUE              = {'PASS' if hash_unique else 'FAIL'}")
    print(f"      STRENGTH_TUPLE_DISTINCT         = {'PASS' if tup_distinct else 'FAIL'}")
    print(f"      STRENGTH_FROM_SCENARIO_ID_DISTINCT = {'PASS' if id_distinct else 'FAIL'}")
    print(
        f"      ATTACK_FIRES_ON_NONZERO         = "
        f"{'PASS' if fires_ok else f'FAIL (no-op on strengths: {fires_failing})'}"
    )
    print(
        f"      ATTACK_SCALES_WITH_STRENGTH     = "
        f"{'PASS' if scales_ok else 'FAIL (non-monotone)'}; "
        f"mean_dcqi per strength: "
        + ", ".join(f"{s:.0f}dB:{m:+.2f}" for s, m in scales_seq.items())
    )


def _diagnose(payload: dict[str, Any]) -> dict[str, Any]:
    """Aggregate per-channel verdicts into a single hypothesis test."""
    out: dict[str, Any] = {"per_channel": {}, "hypothesis_test": {}}
    for channel, ch_payload in payload["per_channel"].items():
        out["per_channel"][channel] = {
            "path_unique": ch_payload["path_unique"],
            "prefix_hash_unique": ch_payload["prefix_hash_unique"],
            "strength_tuple_distinct": ch_payload["strength_tuple_distinct"],
            "strength_id_distinct": ch_payload["strength_id_distinct"],
            "attack_fires_on_nonzero": ch_payload["attack_fires_on_nonzero"],
            "attack_scales_with_strength": ch_payload["attack_scales_with_strength"],
        }

    fading = ("tdl_c", "tdl_d")
    awgn_block = out["per_channel"].get("awgn", {})
    fading_blocks = [out["per_channel"].get(ch, {}) for ch in fading]

    awgn_attack_fires = bool(awgn_block.get("attack_fires_on_nonzero", False))
    fading_attack_fires = all(bool(b.get("attack_fires_on_nonzero", False)) for b in fading_blocks)
    fading_paths_unique = all(bool(b.get("path_unique", False)) for b in fading_blocks)
    fading_hashes_unique = all(bool(b.get("prefix_hash_unique", False)) for b in fading_blocks)
    fading_tuple_distinct = all(
        bool(b.get("strength_tuple_distinct", False)) for b in fading_blocks
    )
    fading_id_distinct = all(bool(b.get("strength_id_distinct", False)) for b in fading_blocks)

    verdict_lines: list[str] = []
    if awgn_attack_fires and fading_attack_fires:
        verdict_lines.append(
            "ATTACK_FIRES_EVERYWHERE: over_report reaches OLLA on every channel. "
            "The first diagnostic's flat curves on fading channels were a bug "
            "in diagnose_olla_delta_up_fix.py, not in the dataset."
        )
        verdict_lines.append(
            "ROOT_CAUSE: H1 (diagnostic bug). Fix the per-strength filter or "
            "path resolution in the first diagnostic and re-run."
        )
    elif awgn_attack_fires and not fading_attack_fires:
        if not fading_paths_unique or not fading_hashes_unique:
            verdict_lines.append(
                "ATTACK_FIRES_ON_AWGN_ONLY + non-unique shard paths/hashes on "
                "fading: multiple manifest entries point to the same physical "
                "shard file on TDL-C / TDL-D."
            )
            verdict_lines.append(
                "ROOT_CAUSE: H2 (manifest / regen bug). The OLLA delta_up "
                "regen passed gate (f) because SHA-256 was computed against "
                "the (unchanged) on-disk content, but the regen never "
                "produced distinct files per strength on these channels. "
                "Re-driving the regen-list builder with a stricter "
                "per-strength filter is required."
            )
        elif not fading_tuple_distinct or not fading_id_distinct:
            verdict_lines.append(
                "ATTACK_FIRES_ON_AWGN_ONLY + collapsed strength field on "
                "fading: manifest entries have distinct scenario_ids but a "
                "single strength_value (or scenario_id strength segment) "
                "across all entries on TDL-C / TDL-D."
            )
            verdict_lines.append(
                "ROOT_CAUSE: H2 (materializer bug). The sweep materializer "
                "did not write the per-strength scenario_tuple field "
                "correctly for fading channels. Rebuild the manifest from "
                "the sweep YAML."
            )
        else:
            verdict_lines.append(
                "ATTACK_FIRES_ON_AWGN_ONLY + paths and strength fields "
                "look healthy: cqi_attacked == cqi_honest on every slot "
                "of every TDL-C / TDL-D over_report shard."
            )
            verdict_lines.append(
                "ROOT_CAUSE: H3 (attack-application bug). The over_report "
                "operator is no-oping on fading channels in the offline "
                "runner. Most likely: honest CQI is already saturated at 15 "
                "for the v1 mean-SINR operating point on these channels, "
                "so adding any positive bias clips back to 15 and produces "
                "no observable change. Verify by re-running with the "
                "saturating-eMBB traffic profile or by lowering the "
                "mean_snr_db_grid for these channels."
            )
    else:
        verdict_lines.append(
            "ATTACK_NOT_FIRING_ANYWHERE: the over_report operator is no-oping "
            "on AWGN too, which is inconsistent with the first diagnostic's "
            "AWGN BLER climb. Most likely a sysprompt / runner mismatch -- "
            "manual inspection of one AWGN shard's cqi_attacked column is "
            "warranted."
        )

    out["hypothesis_test"] = {
        "awgn_attack_fires": awgn_attack_fires,
        "fading_attack_fires": fading_attack_fires,
        "fading_paths_unique": fading_paths_unique,
        "fading_hashes_unique": fading_hashes_unique,
        "fading_tuple_distinct": fading_tuple_distinct,
        "fading_id_distinct": fading_id_distinct,
        "verdict_lines": verdict_lines,
    }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Per-shard verification that the over_report attack reaches "
            "OLLA on each Tier-B channel. Reports manifest path uniqueness, "
            "physical-shard prefix-hash uniqueness, strength-field distinctness, "
            "and the empirical cqi_attacked - cqi_honest column inside each "
            "HDF5. Distinguishes the diagnostic-bug, manifest-bug, and "
            "attack-application-bug hypotheses."
        ),
    )
    parser.add_argument(
        "manifest",
        type=Path,
        help="path to dataset/wheatley_csi/manifests/v1/manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "results" / "diagnostics" / "attack_application_verification.json",
        help="path to the emitted JSON summary",
    )
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    manifest_dir = args.manifest.resolve().parent

    payload: dict[str, Any] = {
        "manifest_path": str(args.manifest),
        "per_channel": {},
    }

    for channel in _CHANNELS:
        verdict = _build_channel_verdict(manifest, manifest_dir=manifest_dir, channel=channel)
        _print_channel_summary(verdict)

        fires_ok, fires_failing = verdict.attack_fires_on_nonzero_strengths()
        scales_ok, scales_seq = verdict.mean_delta_cqi_scales_with_strength()
        payload["per_channel"][channel] = {
            "n_manifest_entries": verdict.n_manifest_entries,
            "records": [_record_to_json(r) for r in verdict.records],
            "path_unique": verdict.path_unique(),
            "prefix_hash_unique": verdict.prefix_hash_unique(),
            "strength_tuple_distinct": verdict.strength_tuple_distinct(),
            "strength_id_distinct": verdict.strength_id_distinct(),
            "attack_fires_on_nonzero": fires_ok,
            "attack_fires_failing_strengths": fires_failing,
            "attack_scales_with_strength": scales_ok,
            "mean_delta_cqi_by_strength": scales_seq,
        }

    payload["hypothesis_test"] = _diagnose(payload)["hypothesis_test"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print("[diagnose_attack_application] hypothesis test:")
    for line in payload["hypothesis_test"]["verdict_lines"]:
        print(f"  {line}")
    print(f"\n[diagnose_attack_application] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
