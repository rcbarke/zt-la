"""Phase 4 Sprint 9.1 -- Flat-cell attestation CLI.

Walks a frozen Wheatley-CSI v1 release archive and classifies every
``(channel, attack, baseline, strength_value)`` cell that is
empirically byte-equal to its null leg on the scheduler-visible
columns. Emits ``results/rq1/flat_cell_attestation.json`` (or a
caller-supplied path) and, in ``--summary`` mode, prints a
Sprint 7-RCA-style verdict-class histogram with seed-budget
annotations.

The CLI is byte-stable under a fixed RNG seed (default 10, claimed
from the Sprint 9 allocation block). The output JSON is sorted-keys
with two-space indentation and a trailing newline so downstream
consumers can pin against a stable digest.

Acceptance gate
---------------
By default the CLI raises a ``RuntimeError`` if any cell is
empirically flat but does not match any of the five named
preconditions (verdict ``unexplained``). Pass ``--allow-unexplained``
to suppress the error; this is intended for diagnostic runs against
a new manifest before the Sprint 9.1 acceptance gate has been
discharged.

Usage
-----

.. code-block:: bash

    python scripts/infra/attest_flat_cells.py \\
        --release-archive dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__1b3778971f57.json \\
        --output results/rq1/flat_cell_attestation.json

    # summary mode -- prints histogram and skips JSON emit unless --output given
    python scripts/infra/attest_flat_cells.py \\
        --release-archive dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__1b3778971f57.json \\
        --summary

References
----------

* DEVELOPMENT.md Sprint 9.1 spec.
* :mod:`attacks.impact.flat_cell_diagnostic` for the classifier.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# -- src/ on path so we can import the diagnostic module --------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from attacks.impact.flat_cell_diagnostic import (
    DEFAULT_FLAT_CELL_RNG_SEED,
    FLAT_CELL_SCHEMA_VERSION,
    VERDICT_UNEXPLAINED,
    FlatCellVerdict,
    iter_flat_cell_verdicts,
    summarize_verdicts,
)
from attacks.impact.replay import FrozenRelease, load_frozen_release


def _verdict_to_jsonable(verdict: FlatCellVerdict) -> dict[str, Any]:
    """Convert a :class:`FlatCellVerdict` to a JSON-serialisable dict.

    The :class:`~attacks.impact.flat_cell_diagnostic.CellCoordinate`
    nested dataclass is converted via :func:`dataclasses.asdict`;
    the evidence dict is passed through unchanged (it is already
    composed of JSON-native scalars and lists by construction).
    """
    return {
        "coordinate": asdict(verdict.coordinate),
        "verdict_class": verdict.verdict_class,
        "precondition_check": verdict.precondition_check,
        "evidence": verdict.evidence,
        "n_seeds": verdict.n_seeds,
    }


def _release_identity_block(release: FrozenRelease) -> dict[str, Any]:
    """Carry the release-identity fields the attestation pins against.

    These match the release-identity block carried by every other
    Phase-4 emitter (per_attack_metrics, rue_table, three_way_separation,
    jain_fairness) so a downstream consumer can verify the
    attestation against the same frozen v1 snapshot.
    """
    return {
        "manifest_sha256": release.manifest_sha256,
        "short_sha": release.short_sha,
        "sweep_name": release.sweep_name,
        "schema_version": release.schema_version,
        "n_scenarios": release.n_scenarios,
        "frozen_at": release.frozen_at,
        "git_commit": release.git_commit,
    }


def _histogram_to_jsonable(histogram_rows: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "verdict_class": row.verdict_class,
            "n_cells": row.n_cells,
            "total_seed_budget": row.total_seed_budget,
        }
        for row in histogram_rows
    ]


def build_attestation_payload(
    *,
    release: FrozenRelease,
    verdicts: list[FlatCellVerdict],
    rng_seed: int,
) -> dict[str, Any]:
    """Assemble the on-disk attestation JSON payload.

    The shape is deliberately flat (no nested ``cells: [...]``
    wrapper around a single payload) so a reviewer reading the file
    can find the headline histogram on a quick scroll. The per-cell
    verdicts are sorted in the same lexicographic order as
    :func:`enumerate_candidate_cells`, which is the byte-stable
    order under the fixed RNG seed.
    """
    histogram = summarize_verdicts(verdicts)
    return {
        "schema_version": FLAT_CELL_SCHEMA_VERSION,
        "release": _release_identity_block(release),
        "rng_seed": int(rng_seed),
        "n_flat_cells": len(verdicts),
        "histogram": _histogram_to_jsonable(histogram),
        "verdicts": [_verdict_to_jsonable(v) for v in verdicts],
    }


def write_attestation(path: Path, payload: dict[str, Any]) -> None:
    """Write the attestation JSON at ``path`` with byte-stable formatting.

    Creates the parent directory if missing. Writes UTF-8 bytes with
    ``sort_keys=True``, ``indent=2``, and a trailing newline so the
    file's SHA-256 is stable across runs with the same input.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    path.write_bytes(text.encode("utf-8"))


def print_summary(histogram_rows: list[Any]) -> None:
    """Print the Sprint 7-RCA-style verdict-class histogram to stdout.

    Two-column fixed-width layout: verdict class on the left,
    ``n_cells (seed_budget=N)`` on the right. The empty
    ``unexplained`` row is always printed so a reviewer reading the
    summary cannot miss the acceptance-gate signal.
    """
    print("verdict_class                       n_cells   seed_budget")
    print("---------------------------------- --------- ------------")
    total_cells = 0
    total_seeds = 0
    for row in histogram_rows:
        print(f"{row.verdict_class:<34s} {row.n_cells:>9d} {row.total_seed_budget:>12d}")
        total_cells += row.n_cells
        total_seeds += row.total_seed_budget
    print("---------------------------------- --------- ------------")
    print(f"{'TOTAL':<34s} {total_cells:>9d} {total_seeds:>12d}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Classify flat cells in a frozen Wheatley-CSI v1 release. "
            "Emits results/rq1/flat_cell_attestation.json and "
            "optionally a Sprint 7-RCA-style histogram."
        )
    )
    parser.add_argument(
        "--release-archive",
        type=Path,
        required=True,
        help=(
            "Path to the frozen release archive JSON "
            "(e.g. dataset/wheatley_csi/manifests/v1/release/"
            "wheatley_csi_v1__1b3778971f57.json)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Path to write the attestation JSON. Defaults to "
            "results/rq1/flat_cell_attestation.json relative to the "
            "repo root. Pass --summary alone to skip the file write."
        ),
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=_REPO_ROOT / "configs",
        help=(
            "Path to the configs/ directory containing attacks/ and "
            "channels/ subdirectories. Defaults to <repo>/configs."
        ),
    )
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=DEFAULT_FLAT_CELL_RNG_SEED,
        help=(
            "Bootstrap RNG seed. Surfaced for byte-stability of the "
            "attestation across runs. Defaults to "
            f"{DEFAULT_FLAT_CELL_RNG_SEED} (Sprint 9.1's claim)."
        ),
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help=(
            "Print the verdict-class histogram to stdout. When "
            "--output is not supplied, skips the JSON file emit."
        ),
    )
    parser.add_argument(
        "--allow-unexplained",
        action="store_true",
        help=(
            "Do not raise on unexplained verdicts. By default the "
            "CLI exits with a non-zero status code if any cell is "
            "classified as 'unexplained', because the Sprint 9.1 "
            "acceptance gate requires that class to be empty on v1.1."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    release = load_frozen_release(args.release_archive)
    verdicts: list[FlatCellVerdict] = list(
        iter_flat_cell_verdicts(release, configs_root=args.configs_root)
    )

    payload = build_attestation_payload(release=release, verdicts=verdicts, rng_seed=args.rng_seed)

    # Decide on output behavior. Default: write the JSON. If --summary
    # is passed without --output, skip the write (the summary alone is
    # the requested artifact).
    output_path = args.output
    if output_path is None and not args.summary:
        output_path = _REPO_ROOT / "results" / "rq1" / "flat_cell_attestation.json"

    if output_path is not None:
        write_attestation(output_path, payload)
        print(f"wrote {output_path} ({len(verdicts)} flat cells classified)")

    if args.summary:
        histogram = summarize_verdicts(verdicts)
        print_summary(histogram)

    # Acceptance-gate check: the unexplained row must be empty on v1.1.
    unexplained = [v for v in verdicts if v.verdict_class == VERDICT_UNEXPLAINED]
    if unexplained and not args.allow_unexplained:
        msg_lines = [
            (
                f"flat_cell_attestation: {len(unexplained)} cell(s) fell through "
                "to the 'unexplained' verdict class; Sprint 9.1 acceptance gate "
                "fails."
            ),
            "First few offenders:",
        ]
        for verdict in unexplained[:5]:
            c = verdict.coordinate
            msg_lines.append(
                f"  - channel={c.channel} attack={c.attack} baseline={c.baseline} "
                f"strength_value={c.strength_value}"
            )
        raise RuntimeError("\n".join(msg_lines))

    return 0


if __name__ == "__main__":
    sys.exit(main())
