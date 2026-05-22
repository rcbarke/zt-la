#!/usr/bin/env python3
"""Phase ASR Analysis Sprint B + C -- vignette emission and figure CLI.

A single driver for the two consumer stages of the Phase ASR Analysis
pipeline:

* **Sprint B (opt-in via** ``--emit-data-samples`` **):** walk the
  paper vignette registry, load the frozen v1 release, and emit the
  per-vignette JSON artifacts under ``data_samples/`` (plus the
  sibling ``index.json`` manifest). The v1 release archive, the
  ``vignettes.yaml`` registry, and the ``claim_anchor_map.yaml`` are
  auto-detected from the repo defaults; explicit overrides are
  available.

* **Sprint C (always run unless** ``--data-samples-only`` **):**
  consume the Sprint B JSON artifacts under ``data_samples/``, emit
  per-vignette three-panel mechanism figures and paper-figure
  overlays under ``data_samples/figures/``, and write a sibling
  ``fig_metadata.json``.

Usage
-----
::

    # Re-emit the figures from an existing data_samples/ directory.
    scripts/12_make_vignette_figures.py

    # Fresh build: emit Sprint B JSON first, then figures.
    scripts/12_make_vignette_figures.py --emit-data-samples

    # Stop after Sprint B (e.g. to inspect the JSON manually).
    scripts/12_make_vignette_figures.py --emit-data-samples --data-samples-only

    # Byte-equality re-check against the existing figure set.
    scripts/12_make_vignette_figures.py --check-bit-equality

CLI options
~~~~~~~~~~~

::

    --emit-data-samples   Emit Sprint B per-vignette JSON artifacts
                          into the data-samples-dir before running
                          Sprint C. Pulls from the frozen v1 release
                          via the live vignettes.yaml registry.
    --data-samples-only   With --emit-data-samples: stop after Sprint
                          B and skip the Sprint C figure pass.
    --release             Optional override for the v1 release JSON
                          archive. Defaults to the singleton
                          dataset/wheatley_csi/manifests/v1/release/
                          wheatley_csi_v1__*.json.
    --registry            Optional override for the vignette registry.
                          Defaults to configs/paper/vignettes.yaml.
    --claim-map           Optional override for the claim anchor map.
                          Defaults to configs/paper/claim_anchor_map.yaml.
    --data-samples-dir    Path to the Sprint B JSON artifact directory
                          (both write target for Sprint B and read
                          source for Sprint C). Defaults to
                          <repo>/data_samples/.
    --output-dir          Destination for figures and
                          fig_metadata.json. Defaults to
                          <repo>/data_samples/figures/.
    --jain-table          Optional path to results/rq1/jain_fairness.json
                          for paper Fig 6d. Defaults to
                          <repo>/results/rq1/jain_fairness.json; falls
                          back to an annotation-only Fig 6d when the
                          file is missing or an LFS pointer.
    --formats             Comma-separated subset of {svg,pdf,png}.
                          Defaults to all three.
    --check-bit-equality  Re-emit figures into a sibling tmp dir and
                          assert every reference file is byte-equal
                          to its tmp counterpart via filecmp.cmp(a,
                          b, shallow=False). Per PEER_REVIEW Sprint
                          C spec, no SHA-256 sidecars are computed.
    --quiet               Suppress info logging on stdout.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

# -- src/ on path so we can import attacks.impact without --------------
# -- ``pip install -e .``. Mirrors scripts/10_make_paper_figures.py. ---
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))


_DEFAULT_FORMATS: tuple[str, ...] = ("svg", "pdf", "png")

#: Glob used to auto-detect the v1 release JSON archive when
#: ``--release`` is not passed. The release dir is expected to carry
#: exactly one matching archive; any other count is an error.
_V1_RELEASE_GLOB: str = "wheatley_csi_v1__*.json"
_V1_RELEASE_SUBPATH: tuple[str, ...] = (
    "dataset",
    "wheatley_csi",
    "manifests",
    "v1",
    "release",
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase ASR Analysis Sprint B + C vignette driver. Emits "
            "per-vignette JSON artifacts (Sprint B, opt-in) and the "
            "mechanism / paper-overlay figures derived from them "
            "(Sprint C)."
        )
    )
    parser.add_argument(
        "--emit-data-samples",
        action="store_true",
        help=(
            "Emit Sprint B per-vignette JSON artifacts into the "
            "data-samples-dir before running Sprint C. Reads the "
            "frozen v1 release via the live vignettes.yaml registry."
        ),
    )
    parser.add_argument(
        "--data-samples-only",
        action="store_true",
        help=(
            "With --emit-data-samples: stop after the Sprint B emit "
            "and skip the Sprint C figure pass."
        ),
    )
    parser.add_argument(
        "--release",
        type=Path,
        default=None,
        help=(
            "Override for the v1 release JSON archive. Defaults to "
            "the singleton wheatley_csi_v1__*.json under "
            "dataset/wheatley_csi/manifests/v1/release/."
        ),
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help=("Override for the vignette registry. Defaults to configs/paper/vignettes.yaml."),
    )
    parser.add_argument(
        "--claim-map",
        type=Path,
        default=None,
        help=(
            "Override for the claim anchor map. Defaults to configs/paper/claim_anchor_map.yaml."
        ),
    )
    parser.add_argument(
        "--data-samples-dir",
        type=Path,
        default=None,
        help=(
            "Directory for Sprint B per-vignette JSON artifacts. "
            "Both the write target for Sprint B and the read source "
            "for Sprint C. Defaults to <repo>/data_samples/."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for Sprint C figures and fig_metadata.json. "
            "Defaults to <data-samples-dir>/figures/."
        ),
    )
    parser.add_argument(
        "--jain-table",
        type=Path,
        default=None,
        help=(
            "Optional path to results/rq1/jain_fairness.json (Sprint 5). "
            "Used by the paper Fig 6d overlay; falls back to "
            "annotation-only when the file is missing or an LFS pointer."
        ),
    )
    parser.add_argument(
        "--formats",
        type=str,
        default=",".join(_DEFAULT_FORMATS),
        help="Comma-separated subset of {svg, pdf, png}. Defaults to all three.",
    )
    parser.add_argument(
        "--check-bit-equality",
        action="store_true",
        help=(
            "Re-emit figures into a sibling tmp dir and assert every "
            "reference file is byte-equal via filecmp.cmp(a, b, "
            "shallow=False). No SHA-256 sidecars are computed."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress info logging on stdout.",
    )
    return parser.parse_args(argv)


def _resolve_formats(spec: str) -> tuple[str, ...]:
    """Parse ``--formats`` into a stable tuple of recognized formats."""
    allowed = {"svg", "pdf", "png"}
    out: list[str] = []
    for tok in spec.split(","):
        tok_clean = tok.strip().lower()
        if tok_clean in allowed and tok_clean not in out:
            out.append(tok_clean)
    order = ["svg", "pdf", "png"]
    return tuple(f for f in order if f in out)


def _resolve_release_path(explicit: Path | None) -> Path | None:
    """Resolve the v1 release archive path.

    If ``explicit`` is set, return it (verbatim, the caller's
    responsibility to ensure existence). Otherwise glob the canonical
    release directory and require exactly one matching archive; any
    other count returns ``None`` so the caller can emit a directed
    error.
    """
    if explicit is not None:
        return explicit.resolve()
    release_dir = _REPO_ROOT.joinpath(*_V1_RELEASE_SUBPATH)
    if not release_dir.is_dir():
        return None
    candidates = sorted(release_dir.glob(_V1_RELEASE_GLOB))
    if len(candidates) != 1:
        return None
    return candidates[0].resolve()


def _emit_data_samples(
    *,
    release_path: Path,
    registry_path: Path,
    claim_map_path: Path,
    output_dir: Path,
    quiet: bool,
) -> int:
    """Run the Sprint B emit. Returns 0 on success, nonzero on error.

    All imports are deferred so the more expensive Sprint B
    dependencies (h5py / numpy via ``vignette_emit``) only load when
    the user actually opts in. Mirrors the Sprint C deferred-import
    pattern.
    """
    try:
        from attacks.impact.replay import (
            FrozenReleaseLFSPointerError,
            load_frozen_release,
        )
        from attacks.impact.vignette_emit import (
            VignetteEmitError,
            emit_all_vignettes,
        )
        from attacks.impact.vignette_registry import load_vignette_registry
    except ImportError as exc:
        print(
            f"[12_make_vignette_figures] cannot import Sprint B modules: {exc}",
            file=sys.stderr,
        )
        return 2

    if not release_path.is_file():
        print(
            f"[12_make_vignette_figures] v1 release archive missing: {release_path}",
            file=sys.stderr,
        )
        return 2
    if not registry_path.is_file():
        print(
            f"[12_make_vignette_figures] vignette registry missing: {registry_path}",
            file=sys.stderr,
        )
        return 2
    if not claim_map_path.is_file():
        print(
            f"[12_make_vignette_figures] claim-anchor map missing: {claim_map_path}",
            file=sys.stderr,
        )
        return 2

    try:
        release = load_frozen_release(release_path)
    except FrozenReleaseLFSPointerError as exc:
        print(
            f"[12_make_vignette_figures] v1 release archive is an LFS "
            f"pointer; run 'git lfs pull' to materialize it: {exc}",
            file=sys.stderr,
        )
        return 2
    except (OSError, ValueError) as exc:
        print(
            f"[12_make_vignette_figures] could not load v1 release: {exc}",
            file=sys.stderr,
        )
        return 2

    try:
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map_path,
            release=release,
        )
    except (OSError, ValueError) as exc:
        print(
            f"[12_make_vignette_figures] could not load vignette registry: {exc}",
            file=sys.stderr,
        )
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        index_path = emit_all_vignettes(
            release=release,
            specs=specs,
            output_dir=output_dir,
        )
    except VignetteEmitError as exc:
        print(
            f"[12_make_vignette_figures] Sprint B emit failed: {exc}",
            file=sys.stderr,
        )
        return 2

    if not quiet:
        print(
            f"[12_make_vignette_figures] emitted {len(specs)} Sprint B "
            f"JSON artifacts -> {output_dir}"
        )
        print(f"[12_make_vignette_figures] index.json -> {index_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    data_samples_dir = (args.data_samples_dir or (_REPO_ROOT / "data_samples")).resolve()
    output_dir = (args.output_dir or (data_samples_dir / "figures")).resolve()
    jain_table_path = (
        args.jain_table or (_REPO_ROOT / "results" / "rq1" / "jain_fairness.json")
    ).resolve()
    registry_path = (
        args.registry or (_REPO_ROOT / "configs" / "paper" / "vignettes.yaml")
    ).resolve()
    claim_map_path = (
        args.claim_map or (_REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml")
    ).resolve()
    formats = _resolve_formats(args.formats)

    if args.data_samples_only and not args.emit_data_samples:
        print(
            "[12_make_vignette_figures] --data-samples-only requires "
            "--emit-data-samples; there is nothing to do otherwise.",
            file=sys.stderr,
        )
        return 2
    if args.data_samples_only and args.check_bit_equality:
        print(
            "[12_make_vignette_figures] --data-samples-only is "
            "incompatible with --check-bit-equality.",
            file=sys.stderr,
        )
        return 2
    if not formats:
        print(
            "[12_make_vignette_figures] --formats produced an empty set.",
            file=sys.stderr,
        )
        return 2

    # -- Sprint B pass (opt-in) -----------------------------------------
    if args.emit_data_samples:
        release_path = _resolve_release_path(args.release)
        if release_path is None:
            release_dir = _REPO_ROOT.joinpath(*_V1_RELEASE_SUBPATH)
            print(
                f"[12_make_vignette_figures] could not auto-detect a v1 "
                f"release archive under {release_dir} (expected exactly "
                f"one {_V1_RELEASE_GLOB!r}). Pass --release explicitly.",
                file=sys.stderr,
            )
            return 2
        rc = _emit_data_samples(
            release_path=release_path,
            registry_path=registry_path,
            claim_map_path=claim_map_path,
            output_dir=data_samples_dir,
            quiet=args.quiet,
        )
        if rc != 0:
            return rc
        if args.data_samples_only:
            return 0

    # -- Sprint C pass --------------------------------------------------
    if not data_samples_dir.is_dir():
        print(
            f"[12_make_vignette_figures] data-samples-dir missing: "
            f"{data_samples_dir}. Run with --emit-data-samples to "
            f"materialize the Sprint B artifacts first.",
            file=sys.stderr,
        )
        return 2

    from attacks.impact.vignette_figures import (
        VignetteFigureError,
        check_bit_equality,
        emit_all_vignette_figures,
    )

    if args.check_bit_equality:
        if not output_dir.is_dir():
            print(
                f"[12_make_vignette_figures] --check-bit-equality requires "
                f"the output dir to already exist; not found: {output_dir}",
                file=sys.stderr,
            )
            return 2
        with tempfile.TemporaryDirectory(prefix="asr_sprint_c_recheck_") as td:
            tmp_dir = Path(td)
            try:
                all_equal, mismatches = check_bit_equality(
                    data_samples_dir=data_samples_dir,
                    reference_output_dir=output_dir,
                    tmp_output_dir=tmp_dir,
                    jain_table_path=(jain_table_path if jain_table_path.is_file() else None),
                    formats=formats,
                )
            except VignetteFigureError as exc:
                print(
                    f"[12_make_vignette_figures] bit-equality check failed to re-emit: {exc}",
                    file=sys.stderr,
                )
                return 2
        if not all_equal:
            print(
                f"[12_make_vignette_figures] bit-equality check FAILED: "
                f"{len(mismatches)} file(s) differ.",
                file=sys.stderr,
            )
            for p in mismatches:
                print(f"  mismatch: {p.name}", file=sys.stderr)
            return 1
        if not args.quiet:
            print("[12_make_vignette_figures] bit-equality check OK.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        per_vignette, overlays, meta_path = emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=output_dir,
            jain_table_path=jain_table_path if jain_table_path.is_file() else None,
            formats=formats,
        )
    except VignetteFigureError as exc:
        print(f"[12_make_vignette_figures] emit failed: {exc}", file=sys.stderr)
        return 2

    if not args.quiet:
        print(
            f"[12_make_vignette_figures] emitted {len(per_vignette)} "
            f"per-vignette figures and {sum(1 for v in overlays.values() if v)} "
            f"paper-figure overlays -> {output_dir}"
        )
        print(f"[12_make_vignette_figures] fig_metadata.json -> {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
