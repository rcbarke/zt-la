"""Phase 4 -- Attack-impact analysis driver.

Replay-only entry point. Loads the frozen Wheatley-CSI v1 release
archive, verifies its integrity end-to-end, and dispatches to the
Phase-4 attack-impact modules for the requested smoke / emit /
gate subset.

Sprint coverage
---------------
This script is the cumulative driver for Phase 4 (Sprints 1-9.8).
The CLI surface is additive across sprints; each sprint adds a
dispatch arm inside the function body without changing existing
behaviour.

* **Sprint 1** -- ``--smoke``. Re-runs Phase-3
  ``check_dataset.gate_a_boccuzzi_rue`` and
  ``gate_b_directional_signatures`` against the frozen release and
  emits ``smoke_summary.json``. Returns 0 iff both gates pass or
  self-skip cleanly.
* **Sprints 2-5** -- ``--emit <subset>``. Walks the frozen release
  through the four core Phase-4 emitters and writes the result
  tables the Sprint 6 paper-figure pipeline and Sprint 7 acceptance
  gates consume:

  - ``per_attack_metrics``: ``results/rq1/per_attack_metrics/`` (one
    JSON per (channel, attack family, baseline) triple plus an
    ``index.json`` carrying SHA-256s).
  - ``rue_table``: ``results/rq1/rue_table.json`` (per-cell RUE
    family + directional double-difference contrasts).
  - ``three_way_separation``: ``results/rq1/three_way_separation.json``
    (paired-bootstrap CI on OLLA-vs-vanilla-SALAD and OLLA-vs-
    SALAD-with-CQI per (channel, attack), plus the SALAD-with-CQI
    5-10 slot transient metric and the vanilla-SALAD MCS-layer
    immunity claim).
  - ``jain_fairness``: ``results/rq1/jain_fairness.json`` (per-UE
    Jain index over delivered bits and over allocated PRBs, default
    Tier-A; lockstep-tampering multi-UE shards).

* **Sprint 9.1** -- ``--emit flat_cell_diagnostic``. Walks the
  release and classifies every empirically-flat
  ``(channel, attack, baseline, strength_value)`` cell into one of
  the eight verdict classes
  (``single_element_grid``, ``siso_rank_invariant``,
  ``controller_rank_invariant``, ``harq_path_invariant``,
  ``multi_ue_below_threshold``, ``no_op_strength_anchor``,
  ``coarse_grid_quantization``, ``unexplained``). Writes
  ``results/rq1/flat_cell_attestation.json``. Raises if any cell
  falls through to ``unexplained`` so the diagnostic doubles as an
  acceptance gate for post-regen archives. Standalone CLI lives at
  :mod:`scripts.infra.attest_flat_cells`; this dispatch arm is the
  one-button equivalent inside the unified driver.
* **Sprint 9.5** -- ``--emit jain_fairness_selective``. Per-UE Jain
  index restricted to the selective-attacker convention introduced
  on ``urban_canyon_multiue_mimo``. One :class:`SelectiveJainCell`
  per ``(allocator, attack, target_ue_id)`` triple over the 4 vehicle
  UEs (0, 1, 2, 3). Null cells materialise with ``n_shards == 0``
  by construction (the null leg is lockstep). Writes
  ``results/rq1/jain_fairness_selective.json`` plus an
  ``..._index.json`` sibling carrying SHA-256s. Default tier ``A``.

* **Sprint 7** -- ``--gates g1,g2,g3``. Reserved CLI surface for the
  Phase-4 closing gates. The dispatch is intentionally left as a
  stub here: G1/G2/G3 are paper-stage-anchored to the v1.1 release
  archive ``wheatley_csi_v1__1b3778971f57.json``, and G4/G5/G6/G7
  (added in Sprint 9) anchor against the post-Sprint-9 archive at
  ``wheatley_csi_v1__5be11ad4dd29.json``. A dedicated orchestrator
  is the right home for that two-anchor flow; the emit dispatch arm
  here produces every input the gate runners read.

``--emit all`` is the convenience shortcut for the full canonical
set (``per_attack_metrics``, ``rue_table``, ``three_way_separation``,
``jain_fairness``, ``jain_fairness_selective``,
``flat_cell_diagnostic``).

Canonical release archives
--------------------------
The Phase-4 driver consumes the frozen Wheatley-CSI v1 release at
``dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short-sha>.json``.
Three release archives are retained side-by-side for the dataset
evolution:

* ``wheatley_csi_v1__eca76accaeff.json`` -- Sprint 8.4 close, pre-RCA.
* ``wheatley_csi_v1__1b3778971f57.json`` -- Sprint 7-RCA close (v1.1
  anchor). Retained for the Sprint 9.1 flat-cell attestation contract
  and for G1/G2/G3 byte-equality.
* ``wheatley_csi_v1__5be11ad4dd29.json`` -- **current**, Sprint 9.8
  close. 13,443 scenarios across the post-Sprint-9 channel set
  (AWGN, TDL-C, TDL-D, CDL-A, CDL-A-RT, urban_canyon_multiue,
  urban_canyon_multiue_mimo), schema version 1.4 (post-Sprint-9.2
  four-stage scheduler with reported-RI/PMI propagation, per-layer
  SINR, and the selective-attacker convention).

Sprint 1 acceptance behaviour
-----------------------------
``scripts/02_run_attack_impact.py --manifest <release_or_manifest> --smoke``

* Loads the frozen release archive (or a manifest.json directly)
  via :func:`attacks.impact.replay.load_frozen_release`.
* Runs Phase-3 gate (a) and gate (b) by delegating to
  ``check_dataset`` so the numerical anchors are reproduced
  bit-for-bit against whatever release archive is supplied.
* Writes a ``smoke_summary.json`` to the output directory carrying:
  the loaded release's identity (manifest_sha256, sweep_name,
  git_commit, frozen_at); the gate (a) result with mean / lower /
  upper / per-seed table; the gate (b) result with per-channel CI
  table; and the bootstrap parameters used (``n_resamples=4096`` for
  the smoke path, matching ``check_dataset._BOOTSTRAP_N``).
* Exits 0 iff both gates pass (or self-skip cleanly), 1 if either
  failed, 2 on a release-loader error.

Sprint 2-5 / 9.1 / 9.5 emit behaviour
-------------------------------------
``scripts/02_run_attack_impact.py --manifest <release> --emit all
[--tier B] [--bootstrap-resamples 5000] [--ci-level 0.95]``

* Each emitter is run independently and writes an ``emit_summary.json``
  alongside its result tables recording the dispatch parameters and
  the wall-clock cost.
* When ``--smoke`` and ``--emit`` are combined, the smoke gates run
  first; the script exits non-zero if any of the dispatch arms
  failed but always attempts every requested arm (for fault-isolation
  on partial releases).

Wall-clock budget: the smoke path runs in under 60 s on the
i9-14900K + RTX 4090 reference workstation. The canonical emit set
is CPU-bound on the 5000-resample paired bootstrap and runs in
approximately 30 minutes on the v1.1 anchor; the Sprint 9.1 and
Sprint 9.5 emitters add a few minutes each, bringing the
``--emit all`` envelope to roughly 45 minutes on the post-Sprint-9.8
archive.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# -- src/ + scripts/infra on path so we can import attacks.impact and ------
# -- check_dataset without ``pip install -e .``. Mirrors the convention -----
# -- in scripts/infra/check_dataset.py and freeze_v1_release.py. -----------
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


# Sprint-1 smoke path uses the Sprint-7 bootstrap sample count
# (``check_dataset._BOOTSTRAP_N == 4096``) so the gate-(a) and gate-(b)
# numerical anchors are reproduced bit-for-bit. Phase-4 metric tables
# in Sprints 2-5 use the CLI-exposed default of 5000.
_SMOKE_BOOTSTRAP_N: int = 4096
_DEFAULT_BOOTSTRAP_N: int = 5000
_DEFAULT_CI_LEVEL: float = 0.95
_DEFAULT_SEED: int = 0

# Canonical emitter names accepted by ``--emit``. Each name maps to a
# dispatch arm in :func:`_run_emit`. Order is the canonical Phase-4
# sprint order (Sprints 2-5 first, Sprint 9.1 / 9.5 last) so a
# downstream consumer that reads the emitted summary can rely on a
# stable ordering.
_EMIT_TARGETS: tuple[str, ...] = (
    "per_attack_metrics",
    "rue_table",
    "three_way_separation",
    "jain_fairness",
    "jain_fairness_selective",
    "flat_cell_diagnostic",
)
# ``--emit all`` shortcut. Kept separate from the canonical list so a
# downstream consumer that wants the literal set can iterate
# ``_EMIT_TARGETS`` without filtering.
_EMIT_ALL_TOKEN: str = "all"

# Per-emitter default tier. Phase 3 freezes Tier-B for RUE / three-way
# (the directional CI anchors live there) and Tier-A for jain (the
# multi-UE 4-UE shared-cell shards). ``jain_fairness_selective`` is
# Tier-A only by construction (the selective-attacker convention is
# Sprint 9.5 Phase C, which lives on the ``urban_canyon_multiue_mimo``
# Tier-A channel). ``flat_cell_diagnostic`` walks every flat cell
# regardless of tier and ignores the kwarg. ``per_attack_metrics``
# walks every tier (it has no tier kwarg either). When the CLI
# passes ``--tier`` we override these per-emitter defaults uniformly;
# without the flag we use the conventional default for each emitter.
_EMITTER_DEFAULT_TIERS: dict[str, str | None] = {
    "per_attack_metrics": None,  # not consumed; retained for symmetry
    "rue_table": None,
    "three_way_separation": None,
    "jain_fairness": "A",
    "jain_fairness_selective": "A",
    "flat_cell_diagnostic": None,  # not consumed; retained for symmetry
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 4 attack-impact analysis driver. Replays the frozen "
            "Wheatley-CSI v1 release archive and emits per-cell metric "
            "tables, paired-bootstrap CI contrasts, and the paper Fig. 3a "
            "/ 3d inputs. Sprint 1 lands the smoke path that reproduces "
            "Phase-3 gate (a) and gate (b) values from the frozen release."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help=(
            "Path to the frozen release archive "
            "(wheatley_csi_v1__<short-sha>.json) or directly to the "
            "frozen manifest.json. The loader auto-detects which by "
            "inspecting the JSON shape."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output directory for emitted JSON tables. Defaults to results/rq1/ in the repo root."
        ),
    )
    parser.add_argument(
        "--gates",
        type=str,
        default="",
        help=(
            "Comma-separated subset of Phase-4 gates to run "
            "(g1,g2,g3). Sprint 1 only consumes --smoke; --gates is "
            "carried as a stable CLI surface for Sprint 7."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Smoke mode (Sprint 1): reproduce Phase-3 gate (a) "
            "rue_sched and gate (b) directional CI from the frozen "
            "release and emit a smoke_summary.json. Uses "
            f"n_resamples={_SMOKE_BOOTSTRAP_N} to bit-match Phase-3 "
            "gate values."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=_DEFAULT_SEED,
        help=(
            "Bootstrap seed override. Smoke mode ignores this for the "
            "gate-(a)/gate-(b) reproduction (those use the Sprint-7 "
            "rng_seed=0/1/2 anchors); Sprints 2-5 metric tables honor it."
        ),
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=_DEFAULT_BOOTSTRAP_N,
        help=(
            f"Bootstrap resample count for Phase-4 metric tables. "
            f"Default {_DEFAULT_BOOTSTRAP_N}. Smoke mode forces "
            f"{_SMOKE_BOOTSTRAP_N} for bit-equality with Phase-3 gates."
        ),
    )
    parser.add_argument(
        "--ci-level",
        type=float,
        default=_DEFAULT_CI_LEVEL,
        help=f"Percentile CI level. Default {_DEFAULT_CI_LEVEL}.",
    )
    parser.add_argument(
        "--emit",
        type=str,
        default="",
        help=(
            "Comma-separated subset of Phase-4 result-table emitters "
            "to run. Valid values: "
            f"{', '.join(_EMIT_TARGETS)}, {_EMIT_ALL_TOKEN}. "
            f"'{_EMIT_ALL_TOKEN}' is the shortcut for the full set. "
            "Each emitter writes to results/rq1/<table>.json (or "
            "<--output>/<table>.json if --output is set). Sprints "
            "2-5 land the four core emitters; Sprint 9.1 adds "
            "flat_cell_diagnostic; Sprint 9.5 adds "
            "jain_fairness_selective. Combine with "
            "--bootstrap-resamples to override the paired-bootstrap "
            "sample count and --tier to filter the shard tier."
        ),
    )
    parser.add_argument(
        "--tier",
        type=str,
        default=None,
        help=(
            "Optional shard-tier filter for the rue, three-way, jain, "
            "and selective-jain emitters. The Phase 3 freeze convention "
            "is Tier B for RUE / three-way and Tier A for jain (lockstep "
            "multi-UE shards) and jain_fairness_selective (Sprint 9.5 "
            "Phase C selective-attacker multi-UE shards on "
            "urban_canyon_multiue_mimo). When set, the override applies "
            "uniformly to every emitter that takes a tier kwarg; when "
            "absent, each emitter uses its conventional default. The "
            "per_attack_metrics and flat_cell_diagnostic emitters walk "
            "every tier and ignore this flag."
        ),
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=None,
        help=(
            "Path to the configs/ directory used by the "
            "flat_cell_diagnostic emitter (Sprint 9.1). Defaults to "
            "<repo>/configs. Ignored by every other emitter."
        ),
    )
    parser.add_argument(
        "--allow-unexplained",
        action="store_true",
        help=(
            "Sprint 9.1 acceptance-gate override for the "
            "flat_cell_diagnostic emitter. By default the emitter "
            "raises if any flat cell falls through to the "
            "'unexplained' verdict class (the Sprint 9.1 acceptance "
            "gate requires that class to be empty). Pass this flag to "
            "demote the failure to a warning recorded in the per-"
            "emitter summary so the rest of the dispatch can complete "
            "(useful for diagnostic runs against a new manifest before "
            "the gate has been discharged). Ignored by every other "
            "emitter."
        ),
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Smoke dispatch (Sprint 1)
# ---------------------------------------------------------------------------


def _gate_result_to_dict(result: Any) -> dict[str, Any]:
    """Serialize a ``check_dataset.GateResult`` into a JSON-safe dict.

    ``GateResult`` is a frozen dataclass, but its ``details`` dict may
    contain numpy scalars (``float64``) which are not JSON-serializable
    out of the box. We coerce numerics to ``float`` / ``int`` here so
    the smoke summary is portable.
    """
    coerced_details: dict[str, Any] = {}
    for k, v in (result.details or {}).items():
        coerced_details[k] = _jsonify(v)
    return {
        "name": result.name,
        "passed": bool(result.passed),
        "skipped": bool(result.skipped),
        "message": result.message,
        "details": coerced_details,
    }


def _jsonify(v: Any) -> Any:
    """Coerce a value to a JSON-serializable type. Recursively handles
    dicts, lists, and tuples; numpy scalars become Python floats/ints.
    """
    # numpy is not always imported; fall back to duck-typing.
    if hasattr(v, "item") and not isinstance(v, (bytes | str)):
        try:
            return v.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(v, dict):
        return {str(k): _jsonify(x) for k, x in v.items()}
    if isinstance(v, (list | tuple)):
        return [_jsonify(x) for x in v]
    if isinstance(v, (int | float | str | bool)) or v is None:
        return v
    # Last-resort string coercion for unusual types.
    return str(v)


def _run_smoke(release: Any, *, output_dir: Path) -> tuple[bool, dict[str, Any]]:
    """Dispatch to ``check_dataset`` gates against a loaded release.

    Returns ``(all_passed, summary_dict)``. ``all_passed`` is True iff
    both gate (a) and gate (b) reported passed (or skipped cleanly).
    """
    import check_dataset

    manifest = release.manifest
    manifest_dir = release.manifest_dir

    t_start = time.perf_counter()
    gate_a = check_dataset.gate_a_boccuzzi_rue(manifest, manifest_dir=manifest_dir)
    t_gate_a = time.perf_counter() - t_start
    gate_b = check_dataset.gate_b_directional_signatures(manifest, manifest_dir=manifest_dir)
    t_gate_b = time.perf_counter() - t_start - t_gate_a

    summary: dict[str, Any] = {
        "phase": 4,
        "sprint": 1,
        "mode": "smoke",
        "release": {
            "release_path": str(release.release_path),
            "manifest_path": str(release.manifest_path),
            "manifest_sha256": release.manifest_sha256,
            "manifest_short_sha": release.short_sha,
            "sweep_name": release.sweep_name,
            "schema_version": release.schema_version,
            "git_commit": release.git_commit,
            "n_scenarios": release.n_scenarios,
            "frozen_at": release.frozen_at,
        },
        "bootstrap": {
            "n_resamples": _SMOKE_BOOTSTRAP_N,
            "ci_level": _DEFAULT_CI_LEVEL,
        },
        "gates": {
            "a_boccuzzi_rue": _gate_result_to_dict(gate_a),
            "b_directional_signatures": _gate_result_to_dict(gate_b),
        },
        "wall_clock_seconds": {
            "gate_a": float(t_gate_a),
            "gate_b": float(t_gate_b),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "smoke_summary.json"
    out_path.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    # Pass condition: both gates either passed or self-skipped (the
    # smoke path against a partial / synthetic manifest can self-skip
    # gate (a) when fewer than ``_GATE_A_MIN_SHARDS`` AWGN+OLLA+null
    # shards are present; that is not a failure).
    a_ok = bool(gate_a.passed) or bool(gate_a.skipped)
    b_ok = bool(gate_b.passed) or bool(gate_b.skipped)
    all_passed = a_ok and b_ok

    print(f"[02_run_attack_impact] release={release.short_sha} sweep={release.sweep_name}")
    print(f"  [{'PASS' if a_ok else 'FAIL'}] gate (a) a_boccuzzi_rue: {gate_a.message}")
    print(f"  [{'PASS' if b_ok else 'FAIL'}] gate (b) b_directional_signatures: {gate_b.message}")
    print(f"[02_run_attack_impact] smoke_summary -> {out_path}")
    return all_passed, summary


# ---------------------------------------------------------------------------
# Emit dispatch (Sprints 2-5)
# ---------------------------------------------------------------------------


def _parse_emit_targets(raw: str) -> list[str]:
    """Validate and normalize the ``--emit`` argument.

    Returns the canonical list of emitter targets to run. Raises
    ``ValueError`` on an unrecognized token so the script can exit
    with a clear error message rather than silently dropping the
    request. ``"all"`` expands to the full :data:`_EMIT_TARGETS`
    sequence; otherwise the requested subset is returned in the
    canonical order (independent of the order the user supplied) so
    the resulting summary is byte-stable across invocations.
    """
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        return []
    if _EMIT_ALL_TOKEN in tokens:
        if len(tokens) > 1:
            raise ValueError(
                f"--emit '{_EMIT_ALL_TOKEN}' cannot be combined with other "
                f"targets; received {tokens!r}."
            )
        return list(_EMIT_TARGETS)
    unknown = [t for t in tokens if t not in _EMIT_TARGETS]
    if unknown:
        raise ValueError(
            f"--emit contains unknown target(s): {unknown!r}. "
            f"Valid values: {', '.join(_EMIT_TARGETS)}, {_EMIT_ALL_TOKEN}."
        )
    return [t for t in _EMIT_TARGETS if t in tokens]


def _resolve_tier(emitter: str, *, override: str | None) -> str | None:
    """Return the effective tier for ``emitter``.

    The CLI-level ``--tier`` override (when set) takes precedence
    over the per-emitter default in :data:`_EMITTER_DEFAULT_TIERS`.
    A literal string ``"None"`` (case-insensitive) on the override
    explicitly clears the default, so a caller that wants the jain
    emitter to walk every tier can pass ``--tier None``.
    """
    if override is None:
        return _EMITTER_DEFAULT_TIERS.get(emitter)
    if override.strip().lower() == "none":
        return None
    return override


def _emit_per_attack_metrics(
    release: Any,
    *,
    output_dir: Path,
    n_resamples: int,
    ci_level: float,
) -> dict[str, Any]:
    """Sprint 2 dispatch arm.

    Calls :func:`attacks.impact.emit_per_attack_metrics_table` with
    ``output_dir`` pointing at the rq1 directory directly. The
    emitter creates ``<output_dir>/per_attack_metrics/`` and writes
    the per-triple JSONs plus an ``index.json`` carrying SHA-256s.
    """
    from attacks.impact import emit_per_attack_metrics_table

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = emit_per_attack_metrics_table(
        release,
        output_dir=output_dir,
        n_resamples=n_resamples,
        ci_level=ci_level,
    )
    return {"paths": {k: str(v) for k, v in paths.items()}}


def _emit_rue_table(
    release: Any,
    *,
    output_dir: Path,
    n_resamples: int,
    ci_level: float,
    tier: str | None,
) -> dict[str, Any]:
    """Sprint 3 dispatch arm.

    Calls :func:`attacks.impact.emit_rue_table` with ``output_dir``
    pointing at the parent of ``rq1/`` (the emitter creates the
    ``rq1/`` directory itself). When ``output_dir`` is the
    conventional ``results/rq1/`` we pass the parent so the emitted
    file lands at ``results/rq1/rue_table.json``.
    """
    from attacks.impact import emit_rue_table

    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    paths = emit_rue_table(
        release,
        output_dir=parent,
        n_resamples=n_resamples,
        ci_level=ci_level,
        tier=tier,
    )
    return {"paths": {k: str(v) for k, v in paths.items()}}


def _emit_three_way_separation(
    release: Any,
    *,
    output_dir: Path,
    n_resamples: int,
    ci_level: float,
    tier: str | None,
) -> dict[str, Any]:
    """Sprint 4 dispatch arm.

    Calls :func:`attacks.impact.emit_three_way_separation_table`
    with ``output_dir`` pointing at the parent of ``rq1/`` (same
    convention as the rue emitter).
    """
    from attacks.impact import emit_three_way_separation_table

    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    paths = emit_three_way_separation_table(
        release,
        output_dir=parent,
        n_resamples=n_resamples,
        ci_level=ci_level,
        tier=tier,
    )
    return {"paths": {k: str(v) for k, v in paths.items()}}


def _emit_jain_fairness(
    release: Any,
    *,
    output_dir: Path,
    n_resamples: int,
    ci_level: float,
    tier: str | None,
) -> dict[str, Any]:
    """Sprint 5 dispatch arm.

    Calls :func:`attacks.impact.emit_jain_fairness_table` with
    ``output_dir`` pointing at the parent of ``rq1/``.
    """
    from attacks.impact import emit_jain_fairness_table

    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    paths = emit_jain_fairness_table(
        release,
        output_dir=parent,
        n_resamples=n_resamples,
        ci_level=ci_level,
        tier=tier,
    )
    return {"paths": {k: str(v) for k, v in paths.items()}}


def _emit_jain_fairness_selective(
    release: Any,
    *,
    output_dir: Path,
    n_resamples: int,
    ci_level: float,
    tier: str | None,
) -> dict[str, Any]:
    """Sprint 9.5 dispatch arm.

    Calls :func:`attacks.impact.emit_jain_fairness_selective_table`
    with ``output_dir`` pointing at the parent of ``rq1/`` (same
    convention as the four other table emitters; the emitter creates
    the ``rq1/`` directory itself). The selective Jain table is the
    per-UE differentiated companion to the lockstep
    ``jain_fairness`` table and is the headline RQ1 evidence that the
    paper Sec. III "displaced rank/precoder surface" claim is
    empirically supported on the post-Sprint-9.5 multi-UE rebuild.

    The emitter walks the Cartesian product
    ``allocators x attacks x target_ue_ids`` (default 4 vehicle UEs)
    and writes one :class:`SelectiveJainCell` per
    ``(allocator, attack, target_ue_id)`` triple. Null cells emit
    with ``n_shards == 0`` by construction because the null leg is
    lockstep (no ``selective_target_ue_id``).
    """
    from attacks.impact import emit_jain_fairness_selective_table

    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    paths = emit_jain_fairness_selective_table(
        release,
        output_dir=parent,
        n_resamples=n_resamples,
        ci_level=ci_level,
        tier=tier,
    )
    return {"paths": {k: str(v) for k, v in paths.items()}}


def _emit_flat_cell_diagnostic(
    release: Any,
    *,
    output_dir: Path,
    configs_root: Path | None,
    rng_seed: int,
    allow_unexplained: bool,
) -> dict[str, Any]:
    """Sprint 9.1 dispatch arm.

    Walks the release archive and classifies every empirically-flat
    ``(channel, attack, baseline, strength_value)`` cell into one of
    the eight Sprint 9.1 verdict classes. Writes
    ``<output_dir>/flat_cell_attestation.json`` with byte-stable
    formatting (sort_keys, indent=2, trailing newline) so the file's
    SHA-256 is reproducible across runs.

    The function deliberately reuses the standalone
    :mod:`scripts.infra.attest_flat_cells` helpers
    (``build_attestation_payload`` and ``write_attestation``) so the
    output is byte-identical to what
    ``python scripts/infra/attest_flat_cells.py --release-archive
    <release> --output <path>`` would write. The two CLIs are
    intentionally interchangeable.

    Parameters
    ----------
    output_dir
        Directory where ``flat_cell_attestation.json`` is written.
        The conventional location is ``results/rq1/`` (the default
        ``--output`` of the driver).
    configs_root
        Path to the ``configs/`` directory containing ``attacks/``
        and ``channels/`` subdirectories used by the YAML-driven
        precondition checks (``single_element_grid``,
        ``siso_rank_invariant``, ``no_op_strength_anchor``). When
        ``None``, defaults to ``<repo>/configs``.
    rng_seed
        Bootstrap RNG seed; surfaced for byte-stability of the
        attestation. Defaults to
        :data:`attacks.impact.flat_cell_diagnostic.\
DEFAULT_FLAT_CELL_RNG_SEED` (Sprint 9.1's claim).
    allow_unexplained
        When ``False`` (default), raises ``RuntimeError`` if any
        cell falls through to the ``unexplained`` verdict class so
        the dispatch records ``status="error"`` and the Sprint 9.1
        acceptance gate fires. When ``True``, the unexplained cells
        are recorded in the on-disk JSON but the function returns
        normally; this is the diagnostic mode for a new manifest
        before the gate has been discharged.

    Raises
    ------
    RuntimeError
        If unexplained cells are present and ``allow_unexplained``
        is ``False``. The error message names the first few
        offending cells so the operator can chase them.
    """
    # Import locally so the script's --help works without h5py /
    # numpy installed (same convention as the other dispatch arms).
    # The attest CLI lives at ``scripts/infra/attest_flat_cells.py``;
    # the helpers ``build_attestation_payload`` and
    # ``write_attestation`` are pure functions on the verdict list,
    # so we import them by name rather than reimplementing the
    # byte-stable serialisation here. The ``scripts/infra/`` directory
    # is already on ``sys.path`` (the module preamble inserts it
    # alongside ``src/``).
    import attest_flat_cells

    from attacks.impact.flat_cell_diagnostic import (
        VERDICT_UNEXPLAINED,
        FlatCellVerdict,
        iter_flat_cell_verdicts,
    )

    effective_configs_root = (
        Path(configs_root).resolve()
        if configs_root is not None
        else (_REPO_ROOT / "configs").resolve()
    )

    verdicts: list[FlatCellVerdict] = list(
        iter_flat_cell_verdicts(release, configs_root=effective_configs_root)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    attestation_path = output_dir / "flat_cell_attestation.json"
    payload = attest_flat_cells.build_attestation_payload(
        release=release, verdicts=verdicts, rng_seed=rng_seed
    )
    attest_flat_cells.write_attestation(attestation_path, payload)

    unexplained = [v for v in verdicts if v.verdict_class == VERDICT_UNEXPLAINED]
    n_unexplained = len(unexplained)
    if n_unexplained and not allow_unexplained:
        msg_lines = [
            (
                f"flat_cell_diagnostic: {n_unexplained} cell(s) fell through to "
                "the 'unexplained' verdict class; Sprint 9.1 acceptance gate "
                "fails. Pass --allow-unexplained to demote this to a warning."
            ),
            "First few offenders:",
        ]
        for verdict in unexplained[:5]:
            coord = verdict.coordinate
            msg_lines.append(
                f"  - channel={coord.channel} attack={coord.attack} "
                f"baseline={coord.baseline} strength_value={coord.strength_value}"
            )
        raise RuntimeError("\n".join(msg_lines))

    return {
        "paths": {"flat_cell_attestation": str(attestation_path)},
        "n_flat_cells": len(verdicts),
        "n_unexplained": n_unexplained,
        "rng_seed": int(rng_seed),
        "configs_root": str(effective_configs_root),
        "allow_unexplained": bool(allow_unexplained),
    }


# Map emitter name -> dispatch metadata. Each entry carries the
# dispatch callable and a ``kind`` discriminator that tells
# :func:`_run_emit` how to build the kwargs for the call:
#
# * ``"bootstrap_notier"`` -- emitter takes ``output_dir``,
#   ``n_resamples``, ``ci_level``. ``per_attack_metrics`` is the
#   only example (it walks every tier and has no tier kwarg).
# * ``"bootstrap_tier"``   -- emitter takes ``output_dir``,
#   ``n_resamples``, ``ci_level``, ``tier``. ``rue_table``,
#   ``three_way_separation``, ``jain_fairness``, and
#   ``jain_fairness_selective`` use this shape.
# * ``"flat_cell"``        -- emitter takes ``output_dir``,
#   ``configs_root``, ``rng_seed``, ``allow_unexplained``. Only
#   ``flat_cell_diagnostic`` uses this shape (Sprint 9.1).
#
# Keeping the wiring narrow this way lets us add new emitter shapes
# in later sprints without rewriting the dispatch loop.
_EMITTER_DISPATCH: dict[str, dict[str, Any]] = {
    "per_attack_metrics": {
        "callable": _emit_per_attack_metrics,
        "kind": "bootstrap_notier",
    },
    "rue_table": {
        "callable": _emit_rue_table,
        "kind": "bootstrap_tier",
    },
    "three_way_separation": {
        "callable": _emit_three_way_separation,
        "kind": "bootstrap_tier",
    },
    "jain_fairness": {
        "callable": _emit_jain_fairness,
        "kind": "bootstrap_tier",
    },
    "jain_fairness_selective": {
        "callable": _emit_jain_fairness_selective,
        "kind": "bootstrap_tier",
    },
    "flat_cell_diagnostic": {
        "callable": _emit_flat_cell_diagnostic,
        "kind": "flat_cell",
    },
}


def _run_emit(
    release: Any,
    *,
    targets: list[str],
    output_dir: Path,
    bootstrap_n: int,
    ci_level: float,
    tier_override: str | None,
    configs_root_override: Path | None,
    allow_unexplained: bool,
) -> tuple[bool, dict[str, Any]]:
    """Run the requested Phase-4 emitters in canonical order.

    Covers Sprints 2-5 (per_attack_metrics, rue_table,
    three_way_separation, jain_fairness), Sprint 9.5
    (jain_fairness_selective), and Sprint 9.1 (flat_cell_diagnostic).

    Each emitter is wrapped in a try / except so one emitter's
    failure does not block the rest; the per-emitter result records
    ``status`` (``ok`` / ``error``), ``wall_clock_seconds``, the
    emitted file paths (when ``ok``), or the exception type and
    message (when ``error``). The Sprint 9.1
    ``flat_cell_diagnostic`` arm additionally records
    ``n_flat_cells``, ``n_unexplained``, ``rng_seed``, and
    ``configs_root`` so the on-disk emit summary doubles as a
    quick-look at the flat-cell taxonomy without re-reading the
    attestation JSON.

    Writes ``<output_dir>/emit_summary.json`` summarizing the run.
    Returns ``(all_ok, summary_dict)``. ``all_ok`` is True iff every
    requested emitter reported ``status == "ok"``.

    Parameters
    ----------
    configs_root_override
        Forwarded to the ``flat_cell_diagnostic`` dispatch arm. When
        ``None``, the emitter defaults to ``<repo>/configs``. Ignored
        by every other emitter.
    allow_unexplained
        Forwarded to the ``flat_cell_diagnostic`` dispatch arm.
        Ignored by every other emitter.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    per_emitter: dict[str, dict[str, Any]] = {}
    all_ok = True

    print(
        f"[02_run_attack_impact] emit dispatch: targets={targets} "
        f"bootstrap_n={bootstrap_n} ci_level={ci_level} "
        f"tier_override={tier_override!r} "
        f"configs_root_override={configs_root_override!r} "
        f"allow_unexplained={allow_unexplained}"
    )

    for name in targets:
        entry = _EMITTER_DISPATCH[name]
        dispatch = entry["callable"]
        kind = entry["kind"]

        # Build the per-emitter kwargs and the per-emitter summary
        # extras based on ``kind``. The tier resolution and
        # configs-root defaulting both live here so the dispatch
        # functions themselves stay narrow.
        effective_tier: str | None = None
        kwargs: dict[str, Any] = {"output_dir": output_dir}
        if kind == "bootstrap_notier":
            kwargs.update(n_resamples=bootstrap_n, ci_level=ci_level)
        elif kind == "bootstrap_tier":
            effective_tier = _resolve_tier(name, override=tier_override)
            kwargs.update(
                n_resamples=bootstrap_n,
                ci_level=ci_level,
                tier=effective_tier,
            )
        elif kind == "flat_cell":
            # Defer the Sprint-9.1 default-seed import so the
            # script's ``--help`` works without numpy / h5py.
            from attacks.impact.flat_cell_diagnostic import (
                DEFAULT_FLAT_CELL_RNG_SEED,
            )

            kwargs.update(
                configs_root=configs_root_override,
                rng_seed=DEFAULT_FLAT_CELL_RNG_SEED,
                allow_unexplained=allow_unexplained,
            )
        else:  # pragma: no cover - guarded by _EMITTER_DISPATCH
            raise ValueError(f"_run_emit: unknown dispatch kind {kind!r} for emitter {name!r}")

        t_start = time.perf_counter()
        try:
            payload = dispatch(release, **kwargs)
            wall = time.perf_counter() - t_start
            record: dict[str, Any] = {
                "status": "ok",
                "wall_clock_seconds": float(wall),
                "kind": kind,
                "paths": payload.get("paths", {}),
            }
            if kind in ("bootstrap_notier", "bootstrap_tier"):
                record["n_resamples"] = int(bootstrap_n)
                record["ci_level"] = float(ci_level)
            if kind == "bootstrap_tier":
                record["tier"] = effective_tier
            if kind == "flat_cell":
                # Surface the diagnostic counters directly so the
                # emit summary records the Sprint 9.1 acceptance
                # signal alongside the attestation JSON path.
                for k in ("n_flat_cells", "n_unexplained", "rng_seed", "configs_root"):
                    if k in payload:
                        record[k] = payload[k]
                record["allow_unexplained"] = bool(allow_unexplained)
            per_emitter[name] = record
            print(f"  [PASS] {name} -> {payload.get('paths', {})}  ({wall:.1f}s)")
        except Exception as exc:  # broad: fault-isolation across emitters
            wall = time.perf_counter() - t_start
            err_record: dict[str, Any] = {
                "status": "error",
                "wall_clock_seconds": float(wall),
                "kind": kind,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
            if kind in ("bootstrap_notier", "bootstrap_tier"):
                err_record["n_resamples"] = int(bootstrap_n)
                err_record["ci_level"] = float(ci_level)
            if kind == "bootstrap_tier":
                err_record["tier"] = effective_tier
            if kind == "flat_cell":
                err_record["allow_unexplained"] = bool(allow_unexplained)
            per_emitter[name] = err_record
            all_ok = False
            print(
                f"  [FAIL] {name}: {type(exc).__name__}: {exc}  ({wall:.1f}s)",
                file=sys.stderr,
            )

    summary: dict[str, Any] = {
        "phase": 4,
        "sprints": "2-5, 9.1, 9.5",
        "mode": "emit",
        "release": {
            "release_path": str(release.release_path),
            "manifest_sha256": release.manifest_sha256,
            "manifest_short_sha": release.short_sha,
            "sweep_name": release.sweep_name,
            "schema_version": release.schema_version,
            "git_commit": release.git_commit,
            "n_scenarios": release.n_scenarios,
            "frozen_at": release.frozen_at,
        },
        "dispatch": {
            "targets": list(targets),
            "tier_override": tier_override,
            "configs_root_override": (
                str(configs_root_override) if configs_root_override is not None else None
            ),
            "allow_unexplained": bool(allow_unexplained),
            "n_resamples": int(bootstrap_n),
            "ci_level": float(ci_level),
        },
        "per_emitter": per_emitter,
        "all_ok": bool(all_ok),
    }
    out_path = output_dir / "emit_summary.json"
    out_path.write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[02_run_attack_impact] emit_summary -> {out_path}")
    return all_ok, summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # Resolve the output directory. The Sprint-1 default is
    # ``<repo>/results/rq1/`` so artifacts live next to the gate
    # reports the validate_phase4.sh entry point will eventually
    # consume.
    output_dir = (args.output or (_REPO_ROOT / "results" / "rq1")).resolve()

    # Defer the import so that ``--help`` works without h5py / numpy.
    from attacks.impact.replay import (
        FrozenReleaseError,
        FrozenReleaseIntegrityError,
        FrozenReleaseLFSPointerError,
        load_frozen_release,
    )

    try:
        release = load_frozen_release(args.manifest)
    except FrozenReleaseLFSPointerError as exc:
        print(f"[02_run_attack_impact] LFS pointer detected: {exc}", file=sys.stderr)
        return 2
    except FrozenReleaseIntegrityError as exc:
        print(f"[02_run_attack_impact] integrity check failed: {exc}", file=sys.stderr)
        return 2
    except FrozenReleaseError as exc:
        print(f"[02_run_attack_impact] release loader error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"[02_run_attack_impact] {exc}", file=sys.stderr)
        return 2

    # Validate --emit early so a typo fails fast before we open the
    # release archive.
    try:
        emit_targets = _parse_emit_targets(args.emit or "")
    except ValueError as exc:
        print(f"[02_run_attack_impact] {exc}", file=sys.stderr)
        return 2

    if args.smoke:
        smoke_passed, _ = _run_smoke(release, output_dir=output_dir)
        # If --emit is also requested we run the emitters even when
        # smoke self-skipped or failed: a partial release can still
        # produce useful per-cell tables. The script exits non-zero
        # if either dispatch arm did not pass cleanly.
        if emit_targets:
            emit_ok, _ = _run_emit(
                release,
                targets=emit_targets,
                output_dir=output_dir,
                bootstrap_n=args.bootstrap_resamples,
                ci_level=args.ci_level,
                tier_override=args.tier,
                configs_root_override=args.configs_root,
                allow_unexplained=args.allow_unexplained,
            )
            return 0 if (smoke_passed and emit_ok) else 1
        return 0 if smoke_passed else 1

    if emit_targets:
        emit_ok, _ = _run_emit(
            release,
            targets=emit_targets,
            output_dir=output_dir,
            bootstrap_n=args.bootstrap_resamples,
            ci_level=args.ci_level,
            tier_override=args.tier,
            configs_root_override=args.configs_root,
            allow_unexplained=args.allow_unexplained,
        )
        return 0 if emit_ok else 1

    # The --gates dispatch arm is left as a stub: G1/G2/G3 anchor
    # against the v1.1 release archive (wheatley_csi_v1__1b3778971f57.json)
    # for byte-equality with Phase-3 gate (b), while G4/G5/G6/G7
    # (added in Sprint 9) anchor against the post-Sprint-9.8 archive
    # (wheatley_csi_v1__5be11ad4dd29.json). The two-anchor orchestration
    # is the right job for a dedicated validator (provisional name
    # ``scripts/infra/validate_phase4.sh``); this driver produces every
    # input the gate runners read.
    if args.gates:
        print(
            "[02_run_attack_impact] --gates dispatch is intentionally not "
            "wired in this driver. G1/G2/G3 anchor against the v1.1 release "
            "archive (wheatley_csi_v1__1b3778971f57.json); G4/G5/G6/G7 anchor "
            "against the post-Sprint-9.8 archive "
            "(wheatley_csi_v1__5be11ad4dd29.json). The two-anchor orchestration "
            "is the responsibility of the closing-gate runner. Use --smoke to "
            "reproduce Phase-3 gate (a) and gate (b) values, or --emit "
            "<subset> to write the Phase-4 result tables (per_attack_metrics, "
            "rue_table, three_way_separation, jain_fairness, "
            "jain_fairness_selective, flat_cell_diagnostic).",
            file=sys.stderr,
        )
        return 2
    print(
        "[02_run_attack_impact] no execution mode selected. Pass --smoke to "
        "run the gate-reproduction path, --emit <subset> (or --emit all) to "
        "write the Phase-4 result tables (per_attack_metrics, rue_table, "
        "three_way_separation, jain_fairness, jain_fairness_selective, "
        "flat_cell_diagnostic), or both. --gates dispatch is reserved for "
        "the closing-gate orchestrator.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
