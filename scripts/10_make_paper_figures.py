"""Phase 4 Sprint 6 -- Paper-figure generation driver.

CLI entry point that loads the Sprint 1-5 result tables under
``results/rq1/`` and emits the Phase-4 portion of paper Sec. VI's
Fig. 3 panel set. Specifically:

* Fig. 3(a): BLER / outage vs tampering strength across the four
  attack families and the three implemented baselines (OLLA,
  vanilla SALAD, SALAD-with-CQI).
* Fig. 3(d): RUE family (``rue_sched``, ``rue_good``, ``rue_waste``,
  ``delta_rue_good``) across attack and defense.

Fig. 3(b) (throughput-BLER tradeoff under defenses) and Fig. 3(c)
(MCS / rank stability under oscillatory tampering) are Phase 8
deliverables: they require the PPO-ZT-LA controller from Phase 7.
The ``make_fig_3b()`` and ``make_fig_3c()`` entry points exist in
this script as ``NotImplementedError`` stubs so the CLI surface is
stable across phases.

Bit-equality contract
---------------------
The Sprint-6 acceptance gate is::

    scripts/10_make_paper_figures.py --check-bit-equality

reproducing a previously-emitted figure SVG byte-for-byte from the
same input release archive at the same git commit. The contract
flow is:

1. Run the script once (without ``--check-bit-equality``) to emit
   the canonical figure set.
2. Re-run with ``--check-bit-equality`` against the same input
   directory. The script regenerates the figures into a sibling
   tmp-dir and asserts SHA-256 equality against the previously
   emitted files.

Sprint 7's G3 gate consumes ``fig_metadata.json`` to verify the
contract without re-rendering.

Usage
-----
``scripts/10_make_paper_figures.py``::

    --input-dir <path>          Path to results/rq1/ containing
                                per_attack_metrics/, rue_table.json,
                                three_way_separation.json,
                                jain_fairness.json. Defaults to
                                ``<repo>/results/rq1/``.
    --output-dir <path>         Path to results/figures/ for the
                                emitted figures and metadata.
                                Defaults to ``<repo>/results/figures/``.
    --formats <csv>             Comma-separated subset of
                                {svg, pdf, png}. Defaults to all
                                three.
    --check-bit-equality        After emit, regenerate into a temp
                                dir and assert byte-equal SVG.
                                Returns 0 on equality, 1 on
                                mismatch, 2 on missing inputs.
    --no-emit                   Do not emit; only run the
                                bit-equality check (requires the
                                figures already exist on disk).
    --skip-3a / --skip-3d       Skip a specific figure. The other
                                still emits. Useful for iterative
                                development.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

# -- src/ + scripts/infra on path so we can import attacks.impact ----------
# -- without ``pip install -e .``. Mirrors the convention in --------------
# -- scripts/02_run_attack_impact.py and freeze_v1_release.py. -------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


_DEFAULT_FORMATS: tuple[str, ...] = ("svg", "pdf", "png")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 4 Sprint 6 paper-figure driver. Renders Fig. 3(a) "
            "(BLER/outage vs tampering strength) and Fig. 3(d) (RUE "
            "family) from the Sprint 1-5 result tables. Fig. 3(b) "
            "and Fig. 3(c) are Phase 8 deliverables."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing the Sprint 1-5 result tables. "
            "Defaults to <repo>/results/rq1/. Must contain "
            "per_attack_metrics/ (Sprint 2), rue_table.json (Sprint 3), "
            "three_way_separation.json (Sprint 4), and "
            "jain_fairness.json (Sprint 5)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for emitted figures and fig_metadata.json. "
            "Defaults to <repo>/results/figures/."
        ),
    )
    parser.add_argument(
        "--formats",
        type=str,
        default=",".join(_DEFAULT_FORMATS),
        help=(
            "Comma-separated subset of {svg, pdf, png}. Defaults to "
            "all three. SVG is the bit-equality anchor; PDF and PNG "
            "are emitted for paper inclusion."
        ),
    )
    parser.add_argument(
        "--check-bit-equality",
        action="store_true",
        help=(
            "After emit, regenerate the figures into a temporary "
            "directory and assert byte-equal SVG files against the "
            "previously emitted output. Returns 0 on byte-equal "
            "match, 1 on mismatch, 2 on missing input."
        ),
    )
    parser.add_argument(
        "--no-emit",
        action="store_true",
        help=(
            "Skip the emit step. Only useful with "
            "--check-bit-equality, in which case the script asserts "
            "that re-rendering reproduces the existing on-disk "
            "figures byte-for-byte."
        ),
    )
    parser.add_argument(
        "--skip-3a",
        action="store_true",
        help="Do not emit Fig. 3(a). Useful for iterative work on Fig. 3(d).",
    )
    parser.add_argument(
        "--skip-3d",
        action="store_true",
        help="Do not emit Fig. 3(d). Useful for iterative work on Fig. 3(a).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-figure progress logging on stdout.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Figure builders (Sprint 6 wires 3a + 3d; 3b + 3c are Phase 8 stubs)
# ---------------------------------------------------------------------------


def make_fig_3a(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = _DEFAULT_FORMATS,
) -> dict[str, Any]:
    """Emit Fig. 3(a) into ``output_dir``.

    Thin pass-through to :func:`attacks.impact.figures.make_fig_3a`,
    which loads the per-attack-metrics tables and renders the figure.
    Kept as a CLI-script-level shim so a downstream consumer can mock
    the figure generator at the script boundary.
    """
    from attacks.impact.figures import make_fig_3a as _make_fig_3a

    return _make_fig_3a(
        input_dir=input_dir,
        output_dir=output_dir,
        formats=formats,
    )


def make_fig_3d(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = _DEFAULT_FORMATS,
) -> dict[str, Any]:
    """Emit Fig. 3(d) into ``output_dir``.

    Thin pass-through to :func:`attacks.impact.figures.make_fig_3d`.
    """
    from attacks.impact.figures import make_fig_3d as _make_fig_3d

    return _make_fig_3d(
        input_dir=input_dir,
        output_dir=output_dir,
        formats=formats,
    )


def make_fig_3b(*, input_dir: Path, output_dir: Path, **kwargs: Any) -> dict[str, Any]:
    """Stub for Fig. 3(b): throughput-BLER tradeoff under defenses.

    Phase 8 deliverable. Requires the PPO-ZT-LA controller trained in
    Phase 7 plus the resilient-LA evaluation pipeline. The CLI
    surface is preserved here so a downstream consumer that wants to
    feature-flag Fig. 3(b) emission can do so without a code-shape
    change.
    """
    raise NotImplementedError("Phase 8 deliverable")


def make_fig_3c(*, input_dir: Path, output_dir: Path, **kwargs: Any) -> dict[str, Any]:
    """Stub for Fig. 3(c): MCS / rank stability under oscillatory.

    Phase 8 deliverable. Requires the PPO-ZT-LA controller trained in
    Phase 7 plus the oscillatory-attack stability replay pipeline.
    See ``DEVELOPMENT.md`` Sprint 6 spec for the reasoning.
    """
    raise NotImplementedError("Phase 8 deliverable")


# ---------------------------------------------------------------------------
# Bit-equality check
# ---------------------------------------------------------------------------


def _check_bit_equality(
    *,
    canonical_dir: Path,
    input_dir: Path,
    formats: tuple[str, ...],
    skip_3a: bool,
    skip_3d: bool,
    quiet: bool = False,
) -> tuple[bool, list[str]]:
    """Re-render figures into a tmpdir and assert SVG byte-equality.

    Returns ``(all_match, [mismatch_messages])``. ``all_match`` is
    True iff every requested figure's SVG bytes match. PDF and PNG
    are not checked (they are sensitive to matplotlib patch
    versions); only SVG bit-equality is the Sprint 7 G3 gate.
    """
    if "svg" not in formats:
        return True, ["[bit-equality] SVG not in --formats; cannot run bit-equality check."]
    canonical_dir = Path(canonical_dir).resolve()
    if not canonical_dir.is_dir():
        return False, [f"canonical_dir does not exist: {canonical_dir}"]

    mismatches: list[str] = []
    expected_files: list[str] = []
    if not skip_3a:
        expected_files.append("fig_3a.svg")
    if not skip_3d:
        expected_files.append("fig_3d.svg")
    for fname in expected_files:
        path = canonical_dir / fname
        if not path.is_file():
            mismatches.append(f"missing canonical figure: {path}")
    if mismatches:
        return False, mismatches

    # Re-render into a tmp dir and compare. We only emit the SVG to
    # keep the bit-equality check fast; PDF and PNG are not part of
    # the contract.
    with tempfile.TemporaryDirectory(prefix="ctl_fig_bit_eq_") as tmpdir:
        tmp_out = Path(tmpdir)
        if not skip_3a:
            make_fig_3a(input_dir=input_dir, output_dir=tmp_out, formats=("svg",))
        if not skip_3d:
            make_fig_3d(input_dir=input_dir, output_dir=tmp_out, formats=("svg",))

        from attacks.impact.figures import sha256_of_file

        for fname in expected_files:
            canon = canonical_dir / fname
            regen = tmp_out / fname
            if not regen.is_file():
                mismatches.append(f"regenerated figure missing: {regen}")
                continue
            canon_sha = sha256_of_file(canon)
            regen_sha = sha256_of_file(regen)
            if canon_sha != regen_sha:
                mismatches.append(
                    f"SVG SHA-256 mismatch on {fname}: " f"canonical={canon_sha} regen={regen_sha}"
                )
            elif not quiet:
                print(f"[bit-equality] {fname} byte-equal (sha256={canon_sha[:12]}...)")
    return len(mismatches) == 0, mismatches


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _resolve_formats(formats_csv: str) -> tuple[str, ...]:
    """Parse the ``--formats`` CSV into a sorted-then-deduplicated tuple.

    Sorted in :data:`_DEFAULT_FORMATS` order so the figure-saver
    iterates in a deterministic order regardless of CLI argument
    ordering.
    """
    raw = {f.strip().lower() for f in formats_csv.split(",") if f.strip()}
    valid = {"svg", "pdf", "png"}
    invalid = raw - valid
    if invalid:
        raise SystemExit(f"unknown format(s): {sorted(invalid)}")
    return tuple(f for f in _DEFAULT_FORMATS if f in raw)


def _build_sources_record(
    *,
    input_dir: Path,
    skip_3a: bool,
    skip_3d: bool,
) -> dict[str, dict[str, Any]]:
    """Walk the input directory and record per-source SHA-256s.

    Records the Sprint 2-5 source-table digests that
    ``fig_metadata.json`` pins. Sources used by skipped figures are
    still recorded if present on disk, because Sprint 7 G3's
    metadata-pinning contract operates on the union.
    """
    from attacks.impact.figures import (
        load_jain_fairness,
        load_per_attack_metrics_dir,
        load_rue_table,
        load_three_way_separation,
    )

    sources: dict[str, dict[str, Any]] = {}
    pa_dir = input_dir / "per_attack_metrics"
    if pa_dir.is_dir():
        try:
            pa = load_per_attack_metrics_dir(pa_dir)
            sources["per_attack_metrics"] = {
                "filename": "per_attack_metrics/index.json",
                "sha256": pa["source_sha256"],
                "n_files": len(pa["files"]),
            }
        except (FileNotFoundError, ValueError):
            pass
    rue_path = input_dir / "rue_table.json"
    if rue_path.is_file():
        try:
            rue = load_rue_table(rue_path)
            sources["rue_table"] = {
                "filename": "rue_table.json",
                "sha256": rue["source_sha256"],
                "n_per_cell": len(rue["payload"].get("per_cell", [])),
                "n_directional": len(rue["payload"].get("directional", [])),
            }
        except (FileNotFoundError, ValueError):
            pass
    tw_path = input_dir / "three_way_separation.json"
    if tw_path.is_file():
        try:
            tw = load_three_way_separation(tw_path)
            sources["three_way_separation"] = {
                "filename": "three_way_separation.json",
                "sha256": tw["source_sha256"],
                "n_contrasts": len(tw["payload"].get("contrasts", [])),
            }
        except (FileNotFoundError, ValueError):
            pass
    jain_path = input_dir / "jain_fairness.json"
    if jain_path.is_file():
        try:
            jain = load_jain_fairness(jain_path)
            sources["jain_fairness"] = {
                "filename": "jain_fairness.json",
                "sha256": jain["source_sha256"],
                "n_cells": len(jain["payload"].get("cells", [])),
            }
        except (FileNotFoundError, ValueError):
            pass

    # Annotate skipped figures so the metadata records the user's
    # intent, not just the file presence.
    if skip_3a or skip_3d:
        sources["__build_options"] = {
            "filename": "__build_options",
            "skip_3a": bool(skip_3a),
            "skip_3d": bool(skip_3d),
        }
    return sources


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    input_dir = (args.input_dir or (_REPO_ROOT / "results" / "rq1")).resolve()
    output_dir = (args.output_dir or (_REPO_ROOT / "results" / "figures")).resolve()
    formats = _resolve_formats(args.formats)
    if not formats:
        print(
            "[10_make_paper_figures] --formats produced an empty set.",
            file=sys.stderr,
        )
        return 2
    skip_3a = bool(args.skip_3a)
    skip_3d = bool(args.skip_3d)

    if not input_dir.is_dir():
        print(
            f"[10_make_paper_figures] input dir missing: {input_dir}",
            file=sys.stderr,
        )
        return 2

    figures_record: dict[str, dict[str, Any]] = {}
    n_curves_total = 0

    if not args.no_emit:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not skip_3a:
            try:
                r3a = make_fig_3a(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    formats=formats,
                )
            except FileNotFoundError as exc:
                print(
                    f"[10_make_paper_figures] missing input for Fig 3a: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_3a"] = {
                fmt: {
                    "filename": r3a["paths"][fmt].name,
                    "sha256": r3a["sha256"][fmt],
                }
                for fmt in r3a["paths"]
            }
            n_curves_total += int(r3a["n_curves"])
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] Fig 3(a) emitted "
                    f"({r3a['n_curves']} curves) -> {output_dir}"
                )
        if not skip_3d:
            try:
                r3d = make_fig_3d(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    formats=formats,
                )
            except FileNotFoundError as exc:
                print(
                    f"[10_make_paper_figures] missing input for Fig 3d: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_3d"] = {
                fmt: {
                    "filename": r3d["paths"][fmt].name,
                    "sha256": r3d["sha256"][fmt],
                }
                for fmt in r3d["paths"]
            }
            n_curves_total += int(r3d["n_curves"])
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] Fig 3(d) emitted "
                    f"({r3d['n_curves']} curves) -> {output_dir}"
                )

        # Stamp metadata. The metadata file is always written when
        # the script emits at least one figure, even on a partial
        # run with --skip-3a or --skip-3d, so a downstream consumer
        # can pin against whichever subset was emitted.
        from attacks.impact.figures import emit_fig_metadata

        sources = _build_sources_record(input_dir=input_dir, skip_3a=skip_3a, skip_3d=skip_3d)
        notes: list[str] = []
        if skip_3a:
            notes.append("Fig 3(a) skipped via --skip-3a")
        if skip_3d:
            notes.append("Fig 3(d) skipped via --skip-3d")
        notes.append("Fig 3(b) reserved for Phase 8 (PPO-ZT-LA dependency)")
        notes.append("Fig 3(c) reserved for Phase 8 (PPO-ZT-LA dependency)")
        meta_path = emit_fig_metadata(
            output_dir,
            sources=sources,
            figures=figures_record,
            n_curves_total=n_curves_total,
            notes=notes,
        )
        if not args.quiet:
            print(f"[10_make_paper_figures] fig_metadata.json -> {meta_path}")

    if args.check_bit_equality:
        ok, mismatches = _check_bit_equality(
            canonical_dir=output_dir,
            input_dir=input_dir,
            formats=formats,
            skip_3a=skip_3a,
            skip_3d=skip_3d,
            quiet=args.quiet,
        )
        if not ok:
            for msg in mismatches:
                print(f"[10_make_paper_figures] {msg}", file=sys.stderr)
            return 1
        if not args.quiet:
            print("[10_make_paper_figures] bit-equality check passed")

    return 0


if __name__ == "__main__":
    sys.exit(main())
