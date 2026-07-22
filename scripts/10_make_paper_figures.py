"""Phase 4 paper-figure generation driver.

CLI entry point that loads the Sprint 1-5 result tables under
``results/rq1/`` and emits the Phase-4 paper-figure set:

* Fig. 1 (Sprint 10 Phase A): multi-metric attack-success signature
  catalog. 2x2 grid where each panel uses the metric most sensitive
  to its attack class.
* Fig. 2 (Sprint 10 Phase B): per-Tier-B-channel three-way
  controller separation under constant CSI bias, with a bounded
  labeled saturation-knee window per channel.
* Fig. 2 supplementary (Sprint 10 Phase B, deprecated by Fig. 3):
  RUE family (``rue_sched``, ``rue_good``, ``rue_waste``,
  ``delta_rue_good``) across attack and defense. Available for
  reviewers; kept for one-sprint deprecation overlap. The
  post-redesign artifact lives under :func:`make_fig_3`.
* Fig. 3 (Phase ASR Analysis RUE sprint): claim-anchored
  ``\\subsection{Radio-Resource Waste Across Threat Vectors}``
  panel grid -- over-reporting goodput cliff (a), three-way
  separation under constant bias (b), RI inflation as shared
  MIMO surface (c), vanilla-SALAD displaced HARQ surface (d).
* Fig. 4 (Phase ASR Analysis Multi-UE Fairness sprint):
  claim-anchored ``\\subsection{Multi-UE Fairness Under
  Adversarial Feedback}`` panel grid -- lockstep attack
  hierarchy on throughput Jain (a), report-blind PRB-Jain wall
  of round-robin (b), PF-vs-RR architecture interaction under
  RI inflation (c), per-target-UE selective-tampering
  containment (d).

Fig. 3(b) (throughput-BLER tradeoff under defenses) and Fig. 3(c)
(MCS / rank stability under oscillatory tampering) are Phase 8
deliverables (PPO-ZT-LA controller dependency). The ``make_fig_3b``
and ``make_fig_3c`` entry points are kept as ``NotImplementedError``
stubs so the CLI surface is stable across phases. These are
distinct from :func:`make_fig_3` -- Fig. 3 (the RUE sprint
deliverable) is the Section VI figure; the ``make_fig_3b`` /
``make_fig_3c`` stubs cover Section VIII/IX defenses figures.

Phase 8 Sprint 8.4 lands the actual Section V defense figure as the
OPT-IN ``--fig-defense`` path (:func:`make_fig_defense`): the hybrid
ZT-LA ladder panel grid built from the Sprint 8.2
``results/rq4/defended_rue_metrics.json`` surface. It is the single
defense figure in the paper's Phase-8 float budget (one figure + one
table + one algorithm) and supersedes the 3b/3c stubs; the default
(no-flag) invocation of this script is byte-identical to the frozen
Phase-4 pipeline.

Sprint R2.3 (DEFENSE_PEER_REVIEW.md Part II, K8) adds the OPT-IN
``--fig-urllc-cdf`` path (:func:`make_fig_urllc_cdf`, mirroring the
``--fig-defense`` shim): the URLLC deadline-slack CDF split by
observability regime, built from the per-packet
``urllc_packet_surface.json`` (producer: ``06_eval_resilient_la.py``)
with the regime-membership set pinned in
``configs/paper/claim_anchor_map.yaml`` (``urllc_cdf_regimes:``). Like
``--fig-defense``, the default invocation is untouched.

Provenance
----------
A non-crypto ``fig_metadata.json`` is emitted next to the figures
recording the matplotlib version, deterministic RNG seeds, figure
filenames, and (informational) source-table filenames. Sprint 11
removed SHA-256 stamping from the paper-artifact tree because the
dataset is the only crypto-signed surface in the repository (see
``dataset/wheatley_csi/manifests/v1/``); ``fig_metadata.json`` is
now a build-provenance log, not an integrity manifest.

Usage
-----
::

    scripts/10_make_paper_figures.py
    scripts/10_make_paper_figures.py --input-dir results/rq1 \\
        --output-dir results/figures
    scripts/10_make_paper_figures.py --skip-fig-1   # iterate on others

CLI options
~~~~~~~~~~~

::

    --input-dir / --output-dir  Paths. Defaults: results/rq1/ and
                                results/figures/ under the repo root.
    --formats                   Comma-separated subset of svg,pdf,png.
                                Defaults to all three.
    --no-emit                   Parse args, walk inputs, do not write.
    --quiet                     Suppress info logging.
    --skip-fig-1                Skip Fig. 1 emit.
    --skip-fig-2                Skip Fig. 2 emit.
    --skip-fig-2-sup            Skip the Fig. 2 supplementary emit
                                (deprecated; superseded by Fig. 3).
    --skip-fig-3                Skip Fig. 3 emit.
    --skip-fig-4                Skip Fig. 4 emit.
"""

from __future__ import annotations

import argparse
import sys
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
            "Phase 4 paper-figure driver. Renders Fig. 1, Fig. 2, "
            "Fig. 3, and Fig. 4 from the Sprint 1-5 result tables. "
            "Fig. 3(b) and Fig. 3(c) are Phase 8 deliverables."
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
            "all three. PDF and PNG are for paper inclusion."
        ),
    )
    parser.add_argument(
        "--no-emit",
        action="store_true",
        help=(
            "Parse args and walk inputs, but skip writes. Useful for "
            "validating the input tree without producing files."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress info logging on stdout.",
    )
    parser.add_argument(
        "--skip-fig-1",
        action="store_true",
        help="Do not emit Fig. 1.",
    )
    parser.add_argument(
        "--skip-fig-2",
        action="store_true",
        help="Do not emit Fig. 2.",
    )
    parser.add_argument(
        "--skip-fig-3",
        action="store_true",
        help=(
            "Do not emit Fig. 3. The Phase ASR Analysis RUE-sprint "
            "deliverable that anchors Section VI Radio-Resource "
            "Waste subsection."
        ),
    )
    parser.add_argument(
        "--skip-fig-4",
        action="store_true",
        help=(
            "Do not emit Fig. 4. The Phase ASR Analysis Multi-UE "
            "Fairness sprint deliverable that anchors Section VI "
            "Multi-UE Fairness subsection."
        ),
    )
    parser.add_argument(
        "--fig-defense",
        action="store_true",
        help=(
            "Emit the Phase 8 Sprint 8.4 Section V defense figure "
            "(the hybrid ZT-LA ladder panel grid) from the Sprint 8.2 "
            "defended_rue_metrics.json surface. OPT-IN so the frozen "
            "Phase-4 pipeline (figs 1-4 + fig_metadata byte-equality) "
            "is untouched by default. Supersedes the make_fig_3b / "
            "make_fig_3c stubs. Combine with --skip-fig-1..4 for a "
            "defense-only emit."
        ),
    )
    parser.add_argument(
        "--defense-source",
        type=Path,
        default=None,
        help=(
            "Sprint 8.2 defended_rue_metrics.json for --fig-defense. "
            "Defaults to <repo>/results/rq4/defended_rue_metrics.json."
        ),
    )
    parser.add_argument(
        "--defense-baseline",
        type=str,
        default="olla",
        help=(
            "Host baseline_controller stratum the defense figure "
            "contrasts (default: olla, the report-consuming incumbent)."
        ),
    )
    parser.add_argument(
        "--defense-strength",
        type=float,
        default=9.0,
        help=(
            "Canonical operating strength (dB) for the defense figure "
            "(default: 9.0, the Sprint 8.1 headline point)."
        ),
    )
    parser.add_argument(
        "--defense-traffic",
        type=str,
        default="urllc_low_rate_udp",
        help=(
            "Traffic-profile stratum for the defense figure (default: "
            "urllc_low_rate_udp, the paper's URLLC focus; the eMBB "
            "profile stays in prose). Pass a different profile to "
            "override; the builder fails loudly listing the profiles "
            "present when the filter matches nothing or more than one."
        ),
    )
    parser.add_argument(
        "--defense-controllers",
        type=str,
        default="",
        help=(
            "Sprint R2.4: comma-separated controller legs for the "
            "defense figure bar groups. Empty (default) keeps the "
            "frozen Sprint-8.4 trio (nominal_no_defense, hard_guard, "
            "full_ppo_zt_la). Pass the Part II six-controller set "
            "(nominal_no_defense,hard_guard,direct_mcs_rl,dqn,"
            "full_ppo_zt_la_9d,full_ppo_zt_la_fch) to render the "
            "learner contrast against an R3.4 six-leg surface; the "
            "builder fails loudly listing the legs the surface carries "
            "when a requested leg is absent everywhere. The RUE row "
            "additionally carries the per-stratum Pareto-frontier "
            "overlay in every mode."
        ),
    )
    parser.add_argument(
        "--fig-fch-delta",
        action="store_true",
        help=(
            "Emit the Sprint R3.5 f_ch attribution figure: per-cell "
            "paired deltas (full_ppo_zt_la_fch minus full_ppo_zt_la_9d) "
            "on the three objective axes, sorted per channel with a "
            "zero line, plus the byte-stable fig_fch_delta_metrics.json "
            "sidecar the Sec. VI-B prose cites. Reads "
            "results/rq3/resilient_la_metrics.json (producer: "
            "scripts/06_eval_resilient_la.py). OPT-IN, mirroring "
            "--fig-defense, so the frozen pipelines are untouched by "
            "default. Combine with --skip-fig-1..4 for a delta-only "
            "emit."
        ),
    )
    parser.add_argument(
        "--fig-urllc-cdf",
        action="store_true",
        help=(
            "Emit the Sprint R2.3 K8 URLLC deadline-slack CDF (two "
            "panels: flat vs frequency-selective regime) from the "
            "per-packet urllc_packet_surface.json. OPT-IN, mirroring "
            "--fig-defense, so the frozen pipelines are untouched by "
            "default. Combine with --skip-fig-1..4 for a CDF-only emit."
        ),
    )
    parser.add_argument(
        "--urllc-source",
        type=Path,
        default=None,
        help=(
            "Per-packet URLLC surface for --fig-urllc-cdf (producer: "
            "scripts/06_eval_resilient_la.py). Defaults to "
            "<repo>/results/rq3/urllc_packet_surface.json."
        ),
    )
    parser.add_argument(
        "--urllc-anchor-map",
        type=Path,
        default=None,
        help=(
            "Claim-anchor map carrying the pinned urllc_cdf_regimes "
            "block (K8 regime membership). Defaults to "
            "<repo>/configs/paper/claim_anchor_map.yaml."
        ),
    )
    parser.add_argument(
        "--fig-ladder-adjudication",
        action="store_true",
        help=(
            "Sprint R3.6: emit the publication-optimized manuscript Fig. 6 "
            "(fig_ladder_adjudication): panel (a) the per-stratum ladder "
            "adjudication map filled by the PINNED ladder_verdict and "
            "annotated with the best learned rung's RUEgood recovery above "
            "quarantine, panel (b) the PPO-vs-DQN learner-independence "
            "scatter. Authored at the printed 7.16 in textwidth so the "
            "manuscript includes it at width=\\textwidth with no rescale. "
            "Reads the same results/rq4/defended_rue_metrics.json as "
            "--fig-defense; the Sprint-8.4 grid is NOT modified. OPT-IN."
        ),
    )
    parser.add_argument(
        "--fig-action-class-boundary",
        action="store_true",
        help=(
            "Sprint R3.6: emit the publication-optimized manuscript Fig. 7 "
            "(fig_action_class_boundary): panel (a) the f_ch attribution "
            "null as per-channel paired-delta forest rows, panel (b) the "
            "per-regime URLLC deadline-miss crossing. Reads "
            "results/rq3/resilient_la_metrics.json and "
            "results/rq3/urllc_packet_surface.json. Supersedes "
            "--fig-fch-delta / --fig-urllc-cdf in the manuscript; both of "
            "those builders remain available and unmodified. OPT-IN."
        ),
    )
    parser.add_argument(
        "--compact-fch-base-leg",
        type=str,
        default="full_ppo_zt_la_9d",
        help=(
            "Base (no-f_ch) PPO leg for the Fig. 7(a) paired deltas. "
            "Default is the Run-4 base observation residual."
        ),
    )
    parser.add_argument(
        "--compact-ppo-leg",
        type=str,
        default="full_ppo_zt_la_fch",
        help=(
            "PPO leg used for the Fig. 6(b) scatter, the Fig. 7(a) f_ch "
            "arm, and the Fig. 7(b) miss-rate curve. Pass full_ppo_zt_la "
            "to render a Run-4-era surface."
        ),
    )
    parser.add_argument(
        "--compact-dqn-leg",
        type=str,
        default="dqn",
        help=(
            "Discrete-learner leg for the Fig. 6(b) learner-independence "
            "scatter. The builder fails loudly listing the legs present "
            "when this leg is absent from every selected cell."
        ),
    )
    parser.add_argument(
        "--urllc-controllers",
        type=str,
        default="nominal_no_defense,hard_guard,full_ppo_zt_la_fch",
        help=(
            "Comma-separated controller legs for the K8 curves. Default "
            "is the Part II set (nominal, hard guard, Run-5 f_ch "
            "residual); pass full_ppo_zt_la to render a Run-4-era "
            "surface. The builder fails loudly listing the controllers "
            "present when a requested leg is absent."
        ),
    )
    return parser.parse_args(argv)


def _resolve_formats(spec: str) -> tuple[str, ...]:
    """Parse ``--formats`` into a stable tuple of recognized formats.

    Unrecognized tokens are silently dropped (the caller checks for
    the empty-set case).
    """
    allowed = {"svg", "pdf", "png"}
    out: list[str] = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if tok in allowed and tok not in out:
            out.append(tok)
    # Stable order: svg, pdf, png.
    order = ["svg", "pdf", "png"]
    return tuple(f for f in order if f in out)


# ---------------------------------------------------------------------------
# Figure builders (thin shims around attacks.impact.figures so a
# downstream consumer can mock at the script boundary)
# ---------------------------------------------------------------------------


def make_fig_1(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = _DEFAULT_FORMATS,
) -> dict[str, Any]:
    """Emit Fig. 1 into ``output_dir``."""
    from attacks.impact.figures import make_fig_1 as _make_fig_1

    return _make_fig_1(
        input_dir=input_dir,
        output_dir=output_dir,
        formats=formats,
    )


def make_fig_2(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = _DEFAULT_FORMATS,
) -> dict[str, Any]:
    """Emit Fig. 2 into ``output_dir``."""
    from attacks.impact.figures import make_fig_2 as _make_fig_2

    return _make_fig_2(
        input_dir=input_dir,
        output_dir=output_dir,
        formats=formats,
    )


def make_fig_3(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = _DEFAULT_FORMATS,
) -> dict[str, Any]:
    """Emit Fig. 3 (Phase ASR Analysis RUE sprint) into ``output_dir``."""
    from attacks.impact.figures import make_fig_3 as _make_fig_3

    return _make_fig_3(
        input_dir=input_dir,
        output_dir=output_dir,
        formats=formats,
    )


def make_fig_4(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = _DEFAULT_FORMATS,
) -> dict[str, Any]:
    """Emit Fig. 4 (Phase ASR Analysis Multi-UE Fairness sprint)
    into ``output_dir``.
    """
    from attacks.impact.figures import make_fig_4 as _make_fig_4

    return _make_fig_4(
        input_dir=input_dir,
        output_dir=output_dir,
        formats=formats,
    )


def make_fig_defense(
    *,
    defense_source: Path,
    output_dir: Path,
    formats: tuple[str, ...] = _DEFAULT_FORMATS,
    baseline_controller: str = "olla",
    strength_value: float = 9.0,
    traffic_profile: str | None = None,
    controllers: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Emit the Sprint 8.4 Section V defense figure into ``output_dir``.

    Thin shim over :func:`attacks.impact.defense_artifacts.make_fig_defense`
    (mirrors the make_fig_1..4 shim pattern so a downstream consumer can
    mock at the script boundary). This is the ONE defense figure in the
    Phase-8 float budget; it supersedes the ``make_fig_3b`` /
    ``make_fig_3c`` stubs, which stay in place as tombstones. Sprint
    R2.4: ``controllers=None`` keeps the frozen trio; a tuple renders
    that leg set (the Part II six-controller learner contrast), and the
    RUE row carries the Pareto-frontier overlay in every mode.
    """
    from attacks.impact.defense_artifacts import make_fig_defense as _make_fig_defense

    return _make_fig_defense(
        defense_source=defense_source,
        output_dir=output_dir,
        formats=formats,
        baseline_controller=baseline_controller,
        strength_value=strength_value,
        traffic_profile=traffic_profile,
        controllers=controllers,
    )


def make_fig_urllc_cdf(
    *,
    urllc_source: Path,
    output_dir: Path,
    anchor_map: Path,
    formats: tuple[str, ...] = _DEFAULT_FORMATS,
    controllers: tuple[str, ...] = ("nominal_no_defense", "hard_guard", "full_ppo_zt_la_fch"),
) -> dict[str, Any]:
    """Emit the Sprint R2.3 K8 URLLC deadline-slack CDF into ``output_dir``.

    Thin shim over
    :func:`attacks.impact.defense_artifacts.make_fig_urllc_cdf` (mirrors
    the ``make_fig_defense`` shim so a downstream consumer can mock at
    the script boundary). Two panels, one per observability regime; the
    regime-membership set is read from the pinned ``urllc_cdf_regimes:``
    block of the claim-anchor map and pooling outside it fails loud.
    """
    from attacks.impact.defense_artifacts import make_fig_urllc_cdf as _make_fig_urllc_cdf

    return _make_fig_urllc_cdf(
        urllc_source=urllc_source,
        output_dir=output_dir,
        anchor_map=anchor_map,
        formats=formats,
        controllers=controllers,
    )


def make_fig_3b(*, input_dir: Path, output_dir: Path, **kwargs: Any) -> dict[str, Any]:
    """Stub for Fig. 3(b) (superseded by :func:`make_fig_defense`)."""
    raise NotImplementedError("superseded by make_fig_defense (Sprint 8.4)")


def make_fig_3c(*, input_dir: Path, output_dir: Path, **kwargs: Any) -> dict[str, Any]:
    """Stub for Fig. 3(c) (superseded by :func:`make_fig_defense`)."""
    raise NotImplementedError("superseded by make_fig_defense (Sprint 8.4)")


# ---------------------------------------------------------------------------
# Provenance sources record (filename listing only -- no SHAs)
# ---------------------------------------------------------------------------


def _build_sources_record(*, input_dir: Path) -> dict[str, dict[str, Any]]:
    """Record which Sprint 1-5 source tables were present on disk.

    Sprint 11 cleanup: the source records are no longer SHA-stamped.
    They list filenames only so the metadata file is a build-provenance
    log rather than an integrity manifest.
    """
    sources: dict[str, dict[str, Any]] = {}
    pa_dir = input_dir / "per_attack_metrics"
    if pa_dir.is_dir():
        # Best effort -- count files for human-readable provenance.
        try:
            n_files = sum(1 for p in pa_dir.iterdir() if p.is_file() and p.suffix == ".json")
        except OSError:
            n_files = 0
        sources["per_attack_metrics"] = {
            "filename": "per_attack_metrics/",
            "n_files": int(n_files),
        }
    for stem in ("rue_table", "three_way_separation", "jain_fairness"):
        candidate = input_dir / f"{stem}.json"
        if candidate.is_file():
            sources[stem] = {"filename": f"{stem}.json"}
    return sources


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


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
    skip_fig_1 = bool(args.skip_fig_1)
    skip_fig_2 = bool(args.skip_fig_2)
    skip_fig_3 = bool(args.skip_fig_3)
    skip_fig_4 = bool(args.skip_fig_4)
    fig_defense = bool(args.fig_defense)
    defense_source = (
        args.defense_source
        if args.defense_source is not None
        else _REPO_ROOT / "results" / "rq4" / "defended_rue_metrics.json"
    ).resolve()
    fig_urllc_cdf = bool(args.fig_urllc_cdf)
    urllc_source = (
        args.urllc_source
        if args.urllc_source is not None
        else _REPO_ROOT / "results" / "rq3" / "urllc_packet_surface.json"
    ).resolve()
    urllc_anchor_map = (
        args.urllc_anchor_map
        if args.urllc_anchor_map is not None
        else _REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml"
    ).resolve()
    urllc_controllers = tuple(
        tok.strip() for tok in str(args.urllc_controllers).split(",") if tok.strip()
    )
    fig_ladder_adj = bool(args.fig_ladder_adjudication)
    fig_action_boundary = bool(args.fig_action_class_boundary)
    compact_ppo_leg = str(args.compact_ppo_leg).strip()
    compact_dqn_leg = str(args.compact_dqn_leg).strip()
    compact_fch_base_leg = str(args.compact_fch_base_leg).strip()

    any_rq1_fig = not (skip_fig_1 and skip_fig_2 and skip_fig_3 and skip_fig_4)
    if any_rq1_fig and not input_dir.is_dir():
        # A defense-only invocation (--fig-defense with figs 1-4 skipped)
        # reads only the Sprint 8.2 surface and needs no rq1 tree.
        print(
            f"[10_make_paper_figures] input dir missing: {input_dir}",
            file=sys.stderr,
        )
        return 2

    figures_record: dict[str, dict[str, Any]] = {}
    n_curves_total = 0

    if not args.no_emit:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not skip_fig_1:
            try:
                r1 = make_fig_1(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    formats=formats,
                )
            except FileNotFoundError as exc:
                print(
                    f"[10_make_paper_figures] missing input for Fig 1: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_1"] = {
                fmt: {"filename": r1["paths"][fmt].name} for fmt in r1["paths"]
            }
            n_curves_total += int(r1["n_curves"])
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] Fig 1 emitted "
                    f"({r1['n_curves']} curves) -> {output_dir}"
                )
        if not skip_fig_2:
            try:
                r2 = make_fig_2(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    formats=formats,
                )
            except FileNotFoundError as exc:
                print(
                    f"[10_make_paper_figures] missing input for Fig 2: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_2"] = {
                fmt: {"filename": r2["paths"][fmt].name} for fmt in r2["paths"]
            }
            n_curves_total += int(r2["n_curves"])
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] Fig 2 emitted "
                    f"({r2['n_curves']} curves) -> {output_dir}"
                )
        if not skip_fig_3:
            try:
                r3 = make_fig_3(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    formats=formats,
                )
            except FileNotFoundError as exc:
                print(
                    f"[10_make_paper_figures] missing input for Fig 3: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_3"] = {
                fmt: {"filename": r3["paths"][fmt].name} for fmt in r3["paths"]
            }
            n_curves_total += int(r3["n_curves"])
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] Fig 3 emitted "
                    f"({r3['n_curves']} curves) -> {output_dir}"
                )
        if not skip_fig_4:
            try:
                r4 = make_fig_4(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    formats=formats,
                )
            except FileNotFoundError as exc:
                print(
                    f"[10_make_paper_figures] missing input for Fig 4: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_4"] = {
                fmt: {"filename": r4["paths"][fmt].name} for fmt in r4["paths"]
            }
            n_curves_total += int(r4["n_curves"])
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] Fig 4 emitted "
                    f"({r4['n_curves']} curves) -> {output_dir}"
                )

        if fig_defense:
            from attacks.impact.defense_artifacts import DefenseArtifactError

            defense_controllers: tuple[str, ...] | None = None
            controllers_spec = str(args.defense_controllers).strip()
            if controllers_spec:
                defense_controllers = tuple(
                    tok.strip() for tok in controllers_spec.split(",") if tok.strip()
                )

            try:
                rd = make_fig_defense(
                    defense_source=defense_source,
                    output_dir=output_dir,
                    formats=formats,
                    baseline_controller=str(args.defense_baseline),
                    strength_value=float(args.defense_strength),
                    traffic_profile=args.defense_traffic,
                    controllers=defense_controllers,
                )
            except DefenseArtifactError as exc:
                print(
                    f"[10_make_paper_figures] defense figure failed: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_defense"] = {
                fmt: {"filename": rd["paths"][fmt].name} for fmt in rd["paths"]
            }
            n_curves_total += int(rd["n_curves"])
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] defense figure emitted "
                    f"({rd['n_panels']} panels, {rd['n_curves']} bars; "
                    f"families={rd['families']}; "
                    f"controllers={rd['controllers']}) -> {output_dir}"
                )
                if rd["below_floor_strata"]:
                    print(
                        "[10_make_paper_figures] NOTE below-floor strata "
                        f"(flagged, never dropped): {rd['below_floor_strata']}"
                    )

        if bool(args.fig_fch_delta):
            from attacks.impact.defense_artifacts import (
                DefenseArtifactError,
                make_fig_fch_delta,
            )

            try:
                rf = make_fig_fch_delta(
                    metrics_path=_REPO_ROOT / "results" / "rq3" / "resilient_la_metrics.json",
                    output_dir=output_dir,
                    formats=formats,
                )
            except DefenseArtifactError as exc:
                print(
                    f"[10_make_paper_figures] f_ch delta figure failed: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_fch_delta"] = {
                fmt: {"filename": rf["paths"][fmt].name} for fmt in rf["paths"]
            }
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] f_ch delta figure emitted "
                    f"({rf['n_channels']} channels; sidecar {Path(rf['metrics']).name}) -> {output_dir}"
                )

        if fig_urllc_cdf:
            from attacks.impact.defense_artifacts import DefenseArtifactError

            try:
                ru = make_fig_urllc_cdf(
                    urllc_source=urllc_source,
                    output_dir=output_dir,
                    anchor_map=urllc_anchor_map,
                    formats=formats,
                    controllers=urllc_controllers,
                )
            except DefenseArtifactError as exc:
                print(
                    f"[10_make_paper_figures] URLLC CDF figure failed: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_urllc_cdf"] = {
                fmt: {"filename": ru["paths"][fmt].name} for fmt in ru["paths"]
            }
            n_curves_total += int(ru["n_curves"])
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] URLLC deadline-slack CDF emitted "
                    f"({ru['n_panels']} panels, {ru['n_curves']} curves; "
                    f"regimes={ru['regimes']}) -> {output_dir}"
                )

        if fig_ladder_adj:
            from attacks.impact.defense_artifacts import DefenseArtifactError
            from attacks.impact.defense_figures_compact import (
                make_fig_ladder_adjudication,
            )

            try:
                rl = make_fig_ladder_adjudication(
                    defense_source=defense_source,
                    anchor_map=urllc_anchor_map,
                    output_dir=output_dir,
                    formats=formats,
                    baseline_controller=str(args.defense_baseline),
                    strength_value=float(args.defense_strength),
                    traffic_profile=args.defense_traffic,
                    ppo_leg=compact_ppo_leg,
                    dqn_leg=compact_dqn_leg,
                )
            except DefenseArtifactError as exc:
                print(
                    f"[10_make_paper_figures] ladder adjudication figure failed: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_ladder_adjudication"] = {
                fmt: {"filename": rl["paths"][fmt].name} for fmt in rl["paths"]
            }
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] ladder adjudication figure emitted "
                    f"({rl['n_panels']} panels, {rl['n_marks']} marks; "
                    f"verdicts={rl['verdict_counts']}) -> {output_dir}"
                )

        if fig_action_boundary:
            from attacks.impact.defense_artifacts import DefenseArtifactError
            from attacks.impact.defense_figures_compact import (
                make_fig_action_class_boundary,
            )

            try:
                rb = make_fig_action_class_boundary(
                    metrics_path=(_REPO_ROOT / "results" / "rq3" / "resilient_la_metrics.json"),
                    urllc_source=urllc_source,
                    anchor_map=urllc_anchor_map,
                    output_dir=output_dir,
                    formats=formats,
                    base_leg=compact_fch_base_leg,
                    fch_leg=compact_ppo_leg,
                    miss_controllers=urllc_controllers,
                )
            except DefenseArtifactError as exc:
                print(
                    f"[10_make_paper_figures] action-class boundary figure failed: {exc}",
                    file=sys.stderr,
                )
                return 2
            figures_record["fig_action_class_boundary"] = {
                fmt: {"filename": rb["paths"][fmt].name} for fmt in rb["paths"]
            }
            if not args.quiet:
                print(
                    f"[10_make_paper_figures] action-class boundary figure emitted "
                    f"({rb['n_panels']} panels; "
                    f"miss_rate={rb['deadline_miss_rate']}) -> {output_dir}"
                )

        # Emit a non-crypto provenance manifest next to the figures.
        from attacks.impact.figures import emit_fig_metadata

        sources = _build_sources_record(input_dir=input_dir)
        if fig_defense:
            sources["defended_rue_metrics"] = {"filename": defense_source.name}
        if fig_urllc_cdf:
            sources["urllc_packet_surface"] = {"filename": urllc_source.name}
            sources["urllc_anchor_map"] = {"filename": urllc_anchor_map.name}
        notes: list[str] = []
        if skip_fig_1:
            notes.append("Fig 1 skipped via --skip-fig-1")
        if skip_fig_2:
            notes.append("Fig 2 skipped via --skip-fig-2")
        if skip_fig_3:
            notes.append("Fig 3 skipped via --skip-fig-3")
        if skip_fig_4:
            notes.append("Fig 4 skipped via --skip-fig-4")
        notes.append("Fig 3(b) reserved for Phase 8 (PPO-ZT-LA dependency)")
        notes.append("Fig 3(c) reserved for Phase 8 (PPO-ZT-LA dependency)")
        if fig_defense:
            notes.append(
                "Sprint 8.4: fig_defense (hybrid ZT-LA ladder) emitted from "
                "defended_rue_metrics.json; supersedes the 3b/3c stubs. "
                "Verifier evidence oracle-mediated on the v1 release."
            )
        if fig_urllc_cdf:
            notes.append(
                "Sprint R2.3: fig_urllc_cdf (K8 URLLC deadline-slack CDF) "
                "emitted from urllc_packet_surface.json; per-packet slack "
                "pooled strictly within the regime-membership set pinned in "
                "claim_anchor_map.yaml (urllc_cdf_regimes)."
            )
        if fig_ladder_adj:
            notes.append(
                "Sprint R3.6: fig_ladder_adjudication (manuscript Fig. 6) "
                "emitted from defended_rue_metrics.json. Reads the pinned "
                "ladder_verdict per stratum; never re-adjudicates. Channel "
                "axis grouped by the urllc_cdf_regimes membership pinned in "
                "claim_anchor_map.yaml. Authored at printed size; include at "
                "width=\\textwidth."
            )
        if fig_action_boundary:
            notes.append(
                "Sprint R3.6: fig_action_class_boundary (manuscript Fig. 7) "
                "emitted from resilient_la_metrics.json + "
                "urllc_packet_surface.json. Deadline-miss rates pooled "
                "strictly within the pinned regime membership; no metric "
                "crosses the ladder boundary. Authored at printed size."
            )
        notes.append(
            "Sprint 11: SHA-256 crypto stamping removed from results/ "
            "artifacts. The v1 dataset manifest under dataset/wheatley_csi/ "
            "manifests/v1/ is the only crypto-signed surface in the repo."
        )
        meta_path = emit_fig_metadata(
            output_dir,
            sources=sources,
            figures=figures_record,
            n_curves_total=n_curves_total,
            notes=notes,
        )
        if not args.quiet:
            print(f"[10_make_paper_figures] fig_metadata.json -> {meta_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
