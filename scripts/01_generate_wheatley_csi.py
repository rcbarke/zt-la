#!/usr/bin/env python3
"""Phase 3 Sprint 5 -- Wheatley-CSI dataset generation script.

Hydra-driven entry point that materializes the sweep grid in
``configs/sweep/v1.yaml`` (or ``configs/sweep/smoke.yaml`` under
``--smoke``) into per-scenario HDF5 shards plus per-scenario
``provenance.json`` files. Scenarios are dispatched in parallel via
``joblib.Parallel(n_jobs=..., backend="loky")``; each scenario runs
single-threaded inside its subprocess so the trace order stays
deterministic. The default ``--n-jobs -1`` is GPU-aware: it clamps the
worker count to whatever the GPU can host concurrently (see
``_resolve_n_jobs`` in this module). Pass an explicit integer to bypass
the auto-resolution.

Usage
-----
* Smoke gate (CI -- under five minutes on the reference workstation)::

      python scripts/01_generate_wheatley_csi.py --smoke

* Full v1 sweep (overnight on RTX 6000 Ada)::

      python scripts/01_generate_wheatley_csi.py +sweep=v1

* Custom sweep YAML::

      python scripts/01_generate_wheatley_csi.py --sweep-config /path/to/my_sweep.yaml

Outputs
-------
For each materialized scenario:

* ``<output_root>/<scenario_id>.h5``       -- per-slot HDF5 trace
* ``<output_root>/<scenario_id>.provenance.json`` -- resolved Hydra
  config + git commit hash + Sionna / Sionna RT / SALAD versions +
  channel / attack / traffic seeds.

The provenance JSON is bit-equal across two consecutive runs of the
same sweep YAML at the same git commit; this is the guarantee
``tests/unit/test_provenance_roundtrip.py`` enforces.

References
----------
* ``DEVELOPMENT.md`` Phase 3 Sprint 5
* ``docs/reproducing_results.md`` Sec. 3.1 -- runtime budget
* ``configs/sweep/v1.yaml`` and ``configs/sweep/smoke.yaml``
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# -- src/ on path so the script runs without ``pip install -e .`` -----------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# Imports below intentionally happen *after* the sys.path mutation; ruff
# tolerates the late imports per pyproject.toml's per-file E402 ignore.
from channel.numerology import (
    DEFAULT_FFT_SIZE,
    DEFAULT_NUM_OFDM_SYMBOLS,
    DEFAULT_NUM_STREAMS_PER_TX,
    DEFAULT_NUM_TX,
    DEFAULT_SUBCARRIER_SPACING_HZ,
)
from channel.numerology import (
    build_default_resource_grid as _numerology_build_default_resource_grid,
)
from harness import save_trace_hdf5
from harness.schema import (
    ATTACK_LABEL_REGISTRY,
    BASELINE_REGISTRY,
    CHANNEL_REGISTRY,
    SCHEMA_VERSION,
)
from harness.sweep import (
    ScenarioSpec,
    load_sweep_yaml,
    materialize_sweep,
)

# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CLIArgs:
    """Parsed CLI arguments.

    Frozen so it can be hashed / passed across joblib workers without
    accidental mutation. Note that ``+sweep=v1`` (the Hydra-style
    syntax mentioned in the user-facing docstring) is mapped onto
    ``--sweep`` here for parity with how the script is actually
    invoked end-to-end -- the script does not embed a full Hydra
    @hydra.main entrypoint because the sweep YAML is already a
    self-contained Hydra-compatible config and a thin argparse
    wrapper keeps the ``--smoke`` gate trivial to script in CI.
    """

    sweep_name: str
    sweep_config_path: Path
    configs_root: Path
    smoke: bool
    n_jobs: int
    output_root_override: Path | None
    fail_fast: bool
    resume: bool
    scenario_filter: str | None
    regen_list: Path | None


def _parse_args(argv: list[str] | None = None) -> CLIArgs:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the Wheatley-CSI dataset by materializing a sweep YAML "
            "and dispatching each scenario through the offline harness."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Use configs/sweep/smoke.yaml (12-scenario CI gate, ~5 min). "
            "Mutually exclusive with --sweep-config."
        ),
    )
    parser.add_argument(
        "--sweep",
        dest="sweep_name",
        default="v1",
        help=(
            "Sweep name -- resolves to configs/sweep/<name>.yaml. Default: 'v1'. "
            "Ignored when --smoke or --sweep-config is set."
        ),
    )
    parser.add_argument(
        "--sweep-config",
        type=Path,
        default=None,
        help="Explicit path to a sweep YAML, overriding --sweep.",
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=_REPO_ROOT / "configs",
        help="Path to the configs/ directory. Default: <repo>/configs",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Override the sweep YAML's output_root. Useful for tests that "
            "want a tmp_path destination."
        ),
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help=(
            "joblib n_jobs. Default -1 = GPU-aware auto: clamp to "
            "min(os.cpu_count(), free_gpu_mib // per_worker_mib). "
            "Override per_worker_mib via WHEATLEY_PER_WORKER_GPU_MIB "
            "(default 1024) and headroom via "
            "WHEATLEY_GPU_HEADROOM_MIB (default 1024). Pass an "
            "explicit positive integer to bypass the GPU check."
        ),
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Re-raise the first scenario error rather than aggregating.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip scenarios whose shard (.h5) and provenance "
            "(.provenance.json) files already exist in the output_root. "
            "Existing scenarios are still folded into the final manifest "
            "with their on-disk SHA-256 re-hashed; only the scenario "
            "BODY (path-solver, harness, save) is skipped. Use this to "
            "recover from a partial run; combine with --scenario-filter "
            "to retry just the failed scenarios from a previous attempt."
        ),
    )
    parser.add_argument(
        "--scenario-filter",
        type=str,
        default=None,
        help=(
            "Substring filter on scenario_id. When set, only scenarios "
            "whose id contains this substring are dispatched (still "
            "subject to --resume's already-done check). Useful to "
            "re-run e.g. 'pmi_randomize' scenarios after fixing a bug "
            "without retouching the rest of the v1 manifest."
        ),
    )
    parser.add_argument(
        "--regen-list",
        type=Path,
        default=None,
        help=(
            "Phase 4 Sprint 9.3 Phase B: JSON file listing scenario_ids "
            "to forcibly re-materialize even when their shard files "
            "already exist on disk. Composes with --resume: a scenario "
            "whose id is in the regen list has its existing .h5 and "
            ".provenance.json files deleted before re-dispatch, so the "
            "shard is byte-stably regenerated under the current harness "
            "rather than skipped by the resume check. The file must be "
            "a JSON object with a 'scenario_ids' key (top-level list), "
            "matching the format emitted by "
            "scripts/infra/build_sprint_9_3_phase_b_regen_list.py. "
            "Requires --resume to be set (the flag is meaningless on "
            "a fresh run because every scenario would be redispatched "
            "anyway)."
        ),
    )
    # Hydra-style trailing override: support `+sweep=v1` for symmetry
    # with the docstring example. argparse doesn't natively parse it,
    # so we sniff for it before handing the rest to argparse.
    raw = list(argv if argv is not None else sys.argv[1:])
    sweep_override: str | None = None
    cleaned: list[str] = []
    for tok in raw:
        if tok.startswith("+sweep="):
            sweep_override = tok.split("=", 1)[1]
        else:
            cleaned.append(tok)

    ns = parser.parse_args(cleaned)
    if sweep_override is not None and ns.sweep_config is None and not ns.smoke:
        ns.sweep_name = sweep_override

    if ns.smoke:
        sweep_config_path = ns.configs_root / "sweep" / "smoke.yaml"
        sweep_name = "smoke"
    elif ns.sweep_config is not None:
        sweep_config_path = ns.sweep_config
        sweep_name = ns.sweep_config.stem
    else:
        sweep_config_path = ns.configs_root / "sweep" / f"{ns.sweep_name}.yaml"
        sweep_name = ns.sweep_name

    return CLIArgs(
        sweep_name=sweep_name,
        sweep_config_path=sweep_config_path,
        configs_root=ns.configs_root,
        smoke=ns.smoke,
        n_jobs=int(ns.n_jobs),
        output_root_override=ns.output_root,
        fail_fast=bool(ns.fail_fast),
        resume=bool(ns.resume),
        scenario_filter=ns.scenario_filter,
        regen_list=ns.regen_list,
    )


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------


def _git_commit_hash() -> str:
    """Best-effort git rev-parse HEAD; ``"unknown"`` if unavailable.

    The script may run from a tarball (no git history) or under a CI
    detached-head checkout. In either case the dataset is still
    valid; the provenance JSON simply records ``"unknown"`` for that
    field.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def _module_version(name: str) -> str:
    """Best-effort version string for an installed module."""
    try:
        mod = importlib.import_module(name)
    except ImportError:
        return "not_installed"
    for attr in ("__version__", "version", "VERSION"):
        v = getattr(mod, attr, None)
        if v is not None:
            return str(v)
    return "unknown"


def _salad_version() -> str:
    """SALAD's vendored copy does not ship a __version__; we record
    its directory name + a sentinel so the field is non-empty."""
    try:
        from ctl._third_party import salad_root
    except ImportError:
        return "not_vendored"
    try:
        root = salad_root()
    except Exception:
        return "not_vendored"
    return f"vendored:{Path(root).name}"


def _build_provenance(
    spec: ScenarioSpec,
    *,
    sweep_name: str,
    git_hash: str,
    versions: dict[str, str],
    n_records: int,
    wall_clock_s: float,
) -> dict[str, Any]:
    """Build the per-scenario provenance dict.

    The shape is fixed (the same key set in the same order) so
    ``json.dumps(d, sort_keys=True)`` from two runs of the same
    sweep YAML at the same git commit produces byte-equal output.

    Sprint 8 byte-equality contract
    -------------------------------
    For single-UE scenarios (``num_ues == 1, allocator is None``)
    the provenance is byte-identical to the Sprint 7 form: the
    ``resolved_config`` dict carries no ``multiue`` block. The
    Sprint 7 bit-equality anchor in gate (g) therefore continues
    to validate against pre-Sprint-8 provenance JSONs without
    re-tagging the anchor commit. Multi-UE scenarios carry an
    explicit ``multiue`` sub-dict with ``num_ues`` and
    ``allocator`` so downstream tooling can distinguish
    "Sprint 7-style single-UE shard" from "Sprint 8 single-UE
    shard happens to have num_ues=1" without re-reading the
    sweep YAML.
    """
    resolved_config: dict[str, Any] = {
        "channel": {"name": spec.channel_name, "config": spec.channel_cfg},
        "attack": {
            "name": spec.attack_name,
            "strength_field": spec.strength_field,
            "strength_value": spec.strength_value,
            "config": spec.attack_cfg,
        },
        "baseline": {"name": spec.baseline_name, "config": spec.baseline_cfg},
        "traffic": {"name": spec.traffic_name, "config": spec.traffic_cfg},
        "mobility": {
            "name": spec.mobility_name,
            "overlay": list(spec.mobility_overlay) if spec.mobility_overlay else None,
        },
    }
    if int(spec.num_ues) > 1:
        # Multi-UE branch: stamp the per-scenario UE count and
        # allocator name. Single-UE scenarios skip this so gate (g)
        # byte-equality holds for every Sprint 7 shard the v1 sweep
        # carries forward.
        multiue_block: dict[str, Any] = {
            "num_ues": int(spec.num_ues),
            "allocator": spec.allocator,
        }
        # Sprint 9.5 byte-equality contract: the
        # ``selective_target_ue_id`` field is stamped into the
        # provenance only when set (i.e. on Phase B / Phase C
        # selective shards). v1.1 lockstep multi-UE shards never
        # carry the field, so the multiue block stays byte-equal
        # to its pre-Sprint-9.5 form for the byte-equality carve-
        # out scope.
        if spec.selective_target_ue_id is not None:
            multiue_block["selective_target_ue_id"] = int(spec.selective_target_ue_id)
        resolved_config["multiue"] = multiue_block
    return {
        "scenario_id": spec.scenario_id,
        "schema_version": SCHEMA_VERSION,
        "sweep_name": sweep_name,
        "tier": spec.tier,
        "online_eligible": spec.online_eligible,
        "n_slots": int(spec.n_slots),
        "n_records": int(n_records),
        "wall_clock_seconds": float(wall_clock_s),
        "git_commit": git_hash,
        "versions": dict(versions),
        "seeds": {
            "channel": int(spec.seed),
            "attack": int(spec.seed),
            "traffic": int(spec.seed),
        },
        "resolved_config": resolved_config,
    }


def _write_provenance(path: Path, provenance: dict[str, Any]) -> None:
    """Write provenance JSON in canonical form (sorted keys, 2-space
    indent) so two runs produce byte-equal files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(provenance, sort_keys=True, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Per-scenario runner -- pure function, joblib-friendly
# ---------------------------------------------------------------------------


def _sha256_of_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file's bytes.

    Used by the Sprint 7 manifest aggregator to bind each shard to
    its on-disk content. The hex digest round-trips into manifest
    gate (f) (``check_dataset.py``), which re-hashes every shard
    and asserts equality against the recorded value.

    Reads in 1 MiB chunks so it does not materialize the entire
    shard in memory; with ``hdf5_compression: gzip`` enabled in
    ``configs/sweep/v1.yaml`` each shard is ~1 MB and the hash
    cost is dominated by disk I/O rather than the digest itself.
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _summary_from_existing_artifacts(
    spec: ScenarioSpec,
    *,
    output_root: Path,
) -> dict[str, Any] | None:
    """Reconstruct a manifest summary from on-disk shard + provenance
    files, without re-running the scenario body.

    Used by the ``--resume`` path: when both the shard
    (``<scenario_id>.h5``) and its sibling provenance JSON
    (``<scenario_id>.provenance.json``) exist in ``output_root``, we
    can fold the scenario into the new manifest by re-hashing the
    shard and reading the provenance for ``n_records``. Returns
    ``None`` when either artifact is missing or the provenance is
    unreadable, in which case the caller will dispatch the scenario
    normally.

    Why the shard is re-hashed rather than trusting a cached digest:
    the gate-(f) contract is "the manifest's recorded SHA-256 matches
    the on-disk shard's bytes RIGHT NOW." If a partial run produced a
    shard that was later corrupted (truncation under disk-pressure,
    bit-rot, etc.), resume must catch it; the only honest way is to
    re-hash. The cost is ~40 ms per shard for the v1 grain (~1 MB
    gzip-compressed), which is dominated by the ~3 s/scenario harness
    cost we're skipping, so resume is still a clear net win.

    Why `wall_clock_seconds` is set to 0.0: the manifest summary's
    wall clock is descriptive ("how long did this run take?"), not
    part of any acceptance gate. A resumed scenario was not run in
    THIS process, so reporting a zero is the honest answer; the
    consumer can detect resumed entries by ``wall_clock_seconds ==
    0.0`` if they care to stratify, and provenance files retain the
    original run's timing in their own ``wall_clock_seconds`` field.
    """
    shard_path = output_root / f"{spec.scenario_id}.h5"
    provenance_path = output_root / f"{spec.scenario_id}.provenance.json"
    if not shard_path.is_file() or not provenance_path.is_file():
        return None
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        n_records = int(provenance.get("n_records", 0))
    except (OSError, ValueError, KeyError):
        # Corrupt or unreadable provenance -> dispatch the scenario
        # normally so a fresh artifact pair gets written.
        return None
    try:
        shard_sha256 = _sha256_of_file(shard_path)
    except OSError:
        return None

    scenario_tuple = {
        "channel": spec.channel_name,
        "attack": spec.attack_name,
        "strength_field": spec.strength_field,
        "strength_value": spec.strength_value,
        "baseline": spec.baseline_name,
        "traffic": spec.traffic_name,
        "mobility": spec.mobility_name,
        "seed": int(spec.seed),
        "num_ues": int(spec.num_ues),
        "allocator": spec.allocator,
        # Sprint 9.4 axes. ``None`` on every non-oscillatory /
        # non-targeted-tail scenario (default sentinel preserves
        # legacy reader compatibility); int on the activating
        # attack so downstream replay can stratify by period / k.
        "oscillatory_period_slots": spec.oscillatory_period_slots,
        "targeted_tail_predicate_k": spec.targeted_tail_predicate_k,
        # Sprint 9.5 Phase B/C axis. ``None`` on every lockstep
        # multi-UE scenario (the v1.1 sentinel) and on every
        # single-UE scenario (no multi-UE axis); int on selective-
        # attacker scenarios so the per-UE differentiated analysis
        # in attacks.impact.jain_fairness and gate (l) can
        # stratify without re-reading the manifest.
        "selective_target_ue_id": spec.selective_target_ue_id,
    }
    return {
        "scenario_id": spec.scenario_id,
        "tier": spec.tier,
        "online_eligible": spec.online_eligible,
        "shard_path": str(shard_path),
        "provenance_path": str(provenance_path),
        "n_records": n_records,
        "slot_count": int(spec.n_slots),
        "wall_clock_seconds": 0.0,
        "shard_sha256": shard_sha256,
        "scenario_tuple": scenario_tuple,
        "error": None,
    }


def _load_regen_list_ids(regen_list_path: Path) -> set[str]:
    """Load the Sprint 9.3 Phase B regen list and return its
    ``scenario_ids`` as a set.

    Phase B contract
    ----------------
    The regen list is emitted by
    ``scripts/infra/build_sprint_9_3_phase_b_regen_list.py`` as a
    JSON object with a top-level ``scenario_ids`` list. Every entry
    must be a non-empty string; an entry that does not match a
    scenario in the current sweep is logged (not fatal) so a stale
    regen list against an evolved sweep produces a clear warning
    rather than a silent regen miss.

    Raises
    ------
    FileNotFoundError
        If ``regen_list_path`` does not exist. The caller turns this
        into a CLI error before any scenario dispatches.
    ValueError
        If the JSON is malformed or the ``scenario_ids`` field is
        missing / has the wrong type.
    """
    if not regen_list_path.is_file():
        raise FileNotFoundError(f"--regen-list path does not exist: {regen_list_path}")
    try:
        payload = json.loads(regen_list_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"--regen-list JSON is malformed at {regen_list_path}: {exc}") from exc
    raw = payload.get("scenario_ids")
    if not isinstance(raw, list):
        raise ValueError(
            f"--regen-list JSON at {regen_list_path} is missing or "
            f"non-list 'scenario_ids' field (got {type(raw).__name__})"
        )
    ids: set[str] = set()
    for entry in raw:
        if not isinstance(entry, str) or not entry:
            raise ValueError(
                f"--regen-list at {regen_list_path} contains a non-string "
                f"or empty scenario_id entry: {entry!r}"
            )
        ids.add(entry)
    return ids


def _force_regen_clear(spec: ScenarioSpec, *, output_root: Path) -> bool:
    """Delete the on-disk shard + provenance for a scenario being
    forcibly re-materialized via --regen-list.

    Returns ``True`` iff at least one file was deleted (so the caller
    can stratify "regenerating, fresh-on-disk" from "regenerating,
    already-missing"). Missing files are not an error: a regen list
    that lists ids whose shards were never materialized (e.g. an
    aborted prior run) still produces the right end state -- the
    dispatch path will create them.

    The deletion is intentionally narrow: only the canonical
    ``<scenario_id>.h5`` and ``<scenario_id>.provenance.json`` paths
    are removed. Nothing else under ``output_root`` is touched, so a
    misconfigured regen list cannot accidentally wipe unrelated
    artifacts.
    """
    shard_path = output_root / f"{spec.scenario_id}.h5"
    provenance_path = output_root / f"{spec.scenario_id}.provenance.json"
    deleted_any = False
    for p in (shard_path, provenance_path):
        if p.is_file():
            p.unlink()
            deleted_any = True
    return deleted_any


# ---------------------------------------------------------------------------
# Phase 4 Sprint 9.3 Phase B harness-fix: four-stage scheduler arg resolver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FourStageArgs:
    """Resolved Sprint 9.2 four-stage scheduler kwargs for one scenario.

    The runner historically passed only ``rank=ue_rank`` to
    :func:`harness.run_offline`; the four other Sprint 9.2 multi-rank
    kwargs (``rank_selection_policy``, ``num_bs_ant``,
    ``codebook_name``, ``preferred_pmi_per_ri``, ``singular_values_db``)
    fell through to their SISO ``"ignore_report"`` defaults, which
    collapsed every multi-rank shard's runtime behavior to SISO. The
    Sprint 9.3 Phase B harness-fix populates the full bundle from the
    channel YAML + preferred-PMI sidecar so RI / PMI tampering
    actually reaches the BLER trace on multi-rank channels.
    """

    rank: int
    rank_selection_policy: str
    num_bs_ant: int
    codebook_name: str
    preferred_pmi_per_ri: dict[int, int] | None
    singular_values_db: Any  # np.ndarray | None, type-loosened to avoid the import here


def _resolve_four_stage_scheduler_args(
    spec: ScenarioSpec,
    *,
    preferred_pmi_cache: dict[str, dict[int, int]] | None,
) -> _FourStageArgs:
    """Resolve the Sprint 9.2 four-stage scheduler kwargs for ``spec``.

    Decision rule
    -------------
    The channel YAML's ``ue_rank`` field is the single source of truth
    for whether the multi-rank path activates:

    * ``ue_rank`` absent or ``== 1`` -> SISO. Return the v1.1
      byte-equality defaults (``policy="ignore_report"``,
      ``num_bs_ant=1``, ``codebook_name="siso"``,
      ``preferred_pmi_per_ri=None``, ``singular_values_db=None``). This
      keeps AWGN smoke shards and any other SISO channel bit-identical
      to v1.1.
    * ``ue_rank >= 2`` -> multi-rank. Read ``num_bs_ant`` from
      ``channel_config.num_bs_ant``, ``codebook_name`` from the
      outer-scope YAML field, and ``preferred_pmi_per_ri`` from the
      pre-loaded ``preferred_pmi_cache``. Force
      ``policy="trust"`` so the scheduler consumes the attacker-
      perturbed ``ri_attacked`` (per the Sprint 9.2 G7 acceptance
      gate's design contract).

    Sidecar-cache contract
    ----------------------
    ``preferred_pmi_cache`` is built once in :func:`main` from every
    unique multi-rank channel in the materialized sweep. Missing
    entries on a multi-rank channel are a fatal configuration error
    (raise immediately rather than silently degrading to SISO --
    that's the exact failure mode Sprint 9.3 Phase B exists to
    prevent).

    ``singular_values_db`` is left as ``None`` (the SISO/AWGN
    sentinel). The Sprint 9.2 per-layer SINR helper handles this
    gracefully by skipping the per-eigenmode weighting; the Sprint 9.6
    enhancement plan tracks eventually plumbing real channel-
    covariance eigenvalues, but for the Phase B BLER-propagation fix
    the present per-layer mismatch is already sufficient because the
    Sprint 9.2 G7 acceptance gate (which exercises the same code path)
    passes without it.
    """
    ue_rank = int(spec.channel_cfg.get("ue_rank", 1))
    if ue_rank < 2:
        return _FourStageArgs(
            rank=ue_rank if ue_rank >= 1 else 1,
            rank_selection_policy="ignore_report",
            num_bs_ant=1,
            codebook_name="siso",
            preferred_pmi_per_ri=None,
            singular_values_db=None,
        )

    channel_config = dict(spec.channel_cfg.get("channel_config") or {})
    # Antenna geometry resolution. PHY / stochastic channels (cdl_a,
    # tdl_c, tdl_d) carry ``num_bs_ant`` inside their
    # ``channel_config`` dataclass block; RT channels
    # (urban_canyon_multiue_mimo) carry no such block and declare it
    # as a top-level YAML field instead. Check the top-level field
    # first, fall back to the channel_config block, then to 1 (SISO).
    # The ``ue_rank < 2`` early return above means this line is never
    # reached for any rank-1 channel, so the resolution change cannot
    # perturb v1.1 byte-equality on SISO shards.
    num_bs_ant = int(spec.channel_cfg.get("num_bs_ant", channel_config.get("num_bs_ant", 1)))
    codebook_name = str(spec.channel_cfg.get("codebook_name", "siso"))

    if preferred_pmi_cache is None or spec.channel_name not in preferred_pmi_cache:
        raise RuntimeError(
            f"_resolve_four_stage_scheduler_args: channel "
            f"{spec.channel_name!r} declares ue_rank={ue_rank} (>= 2) but no "
            f"preferred-PMI sidecar entry was found in the cache. Either the "
            f"sidecar at configs/channels/{spec.channel_name}.preferred_pmi.json "
            f"is missing / stale, or :func:`main` failed to pre-load it. Run "
            f"the sidecar regen step before dispatching the sweep."
        )

    return _FourStageArgs(
        rank=ue_rank,
        rank_selection_policy="trust",
        num_bs_ant=num_bs_ant,
        codebook_name=codebook_name,
        preferred_pmi_per_ri=dict(preferred_pmi_cache[spec.channel_name]),
        singular_values_db=None,
    )


def _build_preferred_pmi_cache(
    scenarios: list[ScenarioSpec],
    *,
    configs_root: Path,
) -> dict[str, dict[int, int]]:
    """Pre-load (and regen-if-stale) preferred-PMI sidecars for every
    multi-rank channel in the materialized sweep.

    Returns
    -------
    dict
        ``{channel_name -> {ri -> pmi}}``. SISO channels are absent
        from the dict; consumers must use
        :func:`_resolve_four_stage_scheduler_args` which handles the
        SISO-default branch before the cache is consulted.

    Why pre-load (rather than lazy-load per worker)
    -----------------------------------------------
    The joblib loky backend spawns worker subprocesses; lazy sidecar
    regen inside a worker would (a) race against other workers
    writing the same file and (b) duplicate the regen cost N times.
    Pre-loading in :func:`main` runs once on the parent, builds an
    in-memory map that joblib pickles to each worker, and serializes
    cleanly because the map is plain dict-of-int-keyed-dict.

    If the sidecar is missing or stale (YAML SHA mismatch,
    ``num_bs_ant`` / ``codebook_name`` mismatch),
    :func:`channel.preferred_precoder.regenerate_preferred_pmi_sidecar_if_stale`
    recomputes it and writes the fresh body back to disk before
    returning. This is the documented contract of that function and
    matches the Sprint 9.2 sidecar-management discipline.
    """
    from channel.preferred_precoder import regenerate_preferred_pmi_sidecar_if_stale

    cache: dict[str, dict[int, int]] = {}
    for spec in scenarios:
        if spec.channel_name in cache:
            continue
        # ``channel_cfg`` is required on real :class:`ScenarioSpec`
        # instances; the ``getattr`` fallback handles duck-typed
        # stubs used in regen-list-only integration tests where the
        # cache builder runs but no scenario actually executes.
        channel_cfg = getattr(spec, "channel_cfg", {}) or {}
        if int(channel_cfg.get("ue_rank", 1)) < 2:
            continue
        channel_config = dict(channel_cfg.get("channel_config") or {})
        # See _resolve_four_stage_scheduler_args: RT channels declare
        # ``num_bs_ant`` as a top-level field; PHY channels carry it
        # inside the ``channel_config`` block. Top-level first, then
        # the block, then 1 (SISO).
        num_bs_ant = int(channel_cfg.get("num_bs_ant", channel_config.get("num_bs_ant", 1)))
        codebook_name = str(channel_cfg.get("codebook_name", "siso"))
        yaml_path = configs_root / "channels" / f"{spec.channel_name}.yaml"
        sidecar = regenerate_preferred_pmi_sidecar_if_stale(
            yaml_path,
            channel_name=spec.channel_name,
            num_bs_ant=num_bs_ant,
            codebook_name=codebook_name,
        )
        cache[spec.channel_name] = sidecar.preferred_pmi_per_ri
    return cache


#: Revision Sprint R0.3 -- f_ch provenance labels, keyed by the
#: channel YAML's ``source_family``. ``sionna_truth`` marks the
#: oracle-mediated channel-ground-truth splice (PHY and RT CFR
#: reductions, Sprint R0.2); ``analytic_sentinel`` marks the
#: Gaussian/constant surrogate family whose block is the flat-channel
#: sentinel by construction. Foresight's real-DMRS variant will add
#: ``cusense_dmrs`` as a labelled sibling -- never overwrite these.
_FCH_SOURCE_BY_FAMILY: dict[str, str] = {
    "phy": "sionna_truth",
    "rt": "sionna_truth",
    "analytic": "analytic_sentinel",
}


def _resolve_fch_source(spec: ScenarioSpec) -> str:
    """Resolve the shard-level ``fch_source`` provenance label.

    Reads the same ``source_family`` field that
    :func:`_build_sinr_source` dispatches on, so the provenance label
    and the source construction cannot disagree. An unknown family
    fails loud here exactly as the builder does, rather than stamping
    a misleading label.
    """
    source_family = str(spec.channel_cfg.get("source_family", "analytic")).lower()
    try:
        return _FCH_SOURCE_BY_FAMILY[source_family]
    except KeyError:
        raise ValueError(
            f"_resolve_fch_source: unknown source_family={source_family!r} in "
            f"channel YAML for channel_name={spec.channel_name!r}; expected one "
            "of {'analytic', 'phy', 'rt'}. Edit configs/channels/<name>.yaml "
            "to set a valid source_family."
        ) from None


def _run_one_scenario(
    spec: ScenarioSpec,
    *,
    sweep_name: str,
    git_hash: str,
    versions: dict[str, str],
    output_root: Path,
    preferred_pmi_cache: dict[str, dict[int, int]] | None = None,
) -> dict[str, Any]:
    """Drive one scenario through the offline harness end-to-end.

    Returns
    -------
    dict
        Summary record consumed by the manifest aggregator: contains
        the scenario ID, the shard / provenance paths, the
        ``online_eligible`` flag, the tier flag, n_records, and the
        wall-clock seconds. On error, the dict has ``"error"`` set
        and the shard / provenance paths are ``None``.
    """
    t0 = time.perf_counter()
    output_root.mkdir(parents=True, exist_ok=True)
    shard_path = output_root / f"{spec.scenario_id}.h5"
    provenance_path = output_root / f"{spec.scenario_id}.provenance.json"

    try:
        records = _execute_scenario(spec, preferred_pmi_cache=preferred_pmi_cache)
    except Exception as exc:
        wall_clock = time.perf_counter() - t0
        return {
            "scenario_id": spec.scenario_id,
            "tier": spec.tier,
            "online_eligible": spec.online_eligible,
            "shard_path": None,
            "provenance_path": None,
            "n_records": 0,
            "slot_count": int(spec.n_slots),
            "wall_clock_seconds": float(wall_clock),
            # Phase 3 Sprint 7: error-path entries get explicit
            # sentinels for the new manifest fields. None for the
            # SHA-256 distinguishes "shard never written" from
            # "shard written but unreadable" (the latter would be a
            # gate-(f) failure with a real hex digest mismatch).
            "shard_sha256": None,
            "scenario_tuple": {
                "channel": spec.channel_name,
                "attack": spec.attack_name,
                "strength_field": spec.strength_field,
                "strength_value": spec.strength_value,
                "baseline": spec.baseline_name,
                "traffic": spec.traffic_name,
                "mobility": spec.mobility_name,
                "seed": int(spec.seed),
                "num_ues": int(spec.num_ues),
                "allocator": spec.allocator,
                # Sprint 9.4 axes (see success-path scenario_tuple
                # for documentation).
                "oscillatory_period_slots": spec.oscillatory_period_slots,
                "targeted_tail_predicate_k": spec.targeted_tail_predicate_k,
                # Sprint 9.5 axis (see success-path scenario_tuple).
                "selective_target_ue_id": spec.selective_target_ue_id,
            },
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Sprint 8: single-UE scenarios produce a run_metadata dict
    # that is byte-equivalent to Sprint 7's (no num_ues / allocator
    # keys). Multi-UE scenarios add an explicit 'multiue' sub-dict
    # so analyses that consume HDF5 run_metadata can stratify by
    # num_ues / allocator without scanning the manifest.
    run_meta: dict[str, Any] = {
        "scenario_id": spec.scenario_id,
        "tier": spec.tier,
        "sweep_name": sweep_name,
        "channel_name": spec.channel_name,
        "attack_name": spec.attack_name,
        "baseline_name": spec.baseline_name,
        "traffic_name": spec.traffic_name,
        "mobility_name": spec.mobility_name,
        "strength_field": spec.strength_field,
        "strength_value": spec.strength_value,
        "seed": int(spec.seed),
        "online_eligible": spec.online_eligible,
        # Revision Sprint R0.3: f_ch provenance. The Block 10 columns
        # are stamped per (slot, ue) by the runner (harness.
        # offline_runner.step, Stage 1b) from the source's
        # fch_vector(t) accessor; this attribute records WHERE the
        # block came from so the Foresight ``cusense_dmrs`` variant is
        # a labelled sibling later rather than an ambiguous overwrite.
        # ``sionna_truth`` == oracle-mediated channel ground truth
        # from the Sionna PHY/RT CFR (the INFOCOM splice, see
        # DEFENSE_PEER_REVIEW.md Part I Sec. 0); the analytic fallback
        # family carries no CFR and is labelled distinctly so its
        # sentinel block can never be mistaken for a measured one
        # (anti-overclaim: a Gaussian surrogate is not sionna truth).
        "fch_source": _resolve_fch_source(spec),
    }
    # Phase 4 Sprint 9.3 Phase B: stamp the four-stage scheduler axes
    # ONLY on multi-rank channels (ue_rank >= 2). SISO channels (awgn
    # and any other rank-1 YAML) omit these fields so their run_meta
    # is byte-identical to v1.1; this preserves the v1.1 byte-equality
    # contracts that gate (g) and the paired-leg HDF5 reproductions
    # rely on. Multi-rank channels carry the four axes so downstream
    # consumers (smoke gate, check_dataset gates, paper-figure
    # aggregators) can stratify without reopening the HDF5 trace.
    ue_rank_meta = int(spec.channel_cfg.get("ue_rank", 1))
    if ue_rank_meta >= 2:
        channel_config_meta = dict(spec.channel_cfg.get("channel_config") or {})
        run_meta["ue_rank"] = ue_rank_meta
        run_meta["rank_selection_policy"] = "trust"
        run_meta["num_bs_ant"] = int(channel_config_meta.get("num_bs_ant", 1))
        run_meta["codebook_name"] = str(spec.channel_cfg.get("codebook_name", "siso"))
    if int(spec.num_ues) > 1:
        run_meta["multiue"] = {
            "num_ues": int(spec.num_ues),
            "allocator": spec.allocator,
        }

    save_trace_hdf5(
        shard_path,
        records,
        run_metadata=run_meta,
        compression=spec.hdf5_compression,
    )

    wall_clock = time.perf_counter() - t0

    provenance = _build_provenance(
        spec,
        sweep_name=sweep_name,
        git_hash=git_hash,
        versions=versions,
        n_records=len(records),
        # Wall-clock is excluded from the bit-equality contract by
        # being rounded out below; here we keep the full value.
        wall_clock_s=wall_clock,
    )
    # Strip the wall-clock from the bit-equality contract by setting
    # it to a deterministic sentinel; the manifest summary captures
    # the per-scenario timing separately.
    provenance["wall_clock_seconds"] = 0.0
    # Phase 3 Sprint 5.5 -- dry-run sweeps record the real per-scenario
    # wall-clock in a SIBLING field that is intentionally excluded
    # from the bit-equality contract (cf. tests/unit/
    # test_provenance_roundtrip.py::test_two_runs_byte_equal_modulo_walltime,
    # which compares on-disk bytes after zeroing only
    # ``wall_clock_seconds``). v1 / smoke runs do not stamp the
    # sibling so their provenance JSONs stay structurally unchanged
    # and the existing roundtrip test passes without modification;
    # only Tier-A dry-runs stamp the field, where the test in
    # tests/integration/test_tier_a_dryrun.py asserts on it. The
    # gate is "sweep name starts with dryrun_" so future dryrun
    # variants (e.g. dryrun_tier_b for SRK-online calibration) ride
    # the same code path without further changes here.
    if str(sweep_name).startswith("dryrun_"):
        provenance["dryrun_wall_clock_seconds"] = float(wall_clock)
        # Stamp the per-subprocess RT cache telemetry as well so the
        # dry-run test can read it back from any one shard's
        # provenance without parsing a separate log. The values are
        # process-local (joblib loky workers do not share the cache)
        # so each shard records the *worker's* counters at the
        # moment of write -- the test reads the manifest summary
        # below for the cross-worker aggregate instead.
        try:
            from channel.sionna_rt_scenes import (
                rt_path_solver_call_count,
                rt_path_solver_hit_count,
                rt_path_solver_hit_rate,
            )

            provenance["dryrun_rt_path_solver_call_count"] = int(rt_path_solver_call_count())
            provenance["dryrun_rt_path_solver_hit_count"] = int(rt_path_solver_hit_count())
            hit_rate = rt_path_solver_hit_rate()
            # JSON cannot represent NaN; encode the not-yet-exercised
            # state as None so the consumer reads
            # ``json.load(...)["dryrun_rt_path_solver_hit_rate"]`` as
            # Python ``None`` rather than getting a parse error.
            provenance["dryrun_rt_path_solver_hit_rate"] = (
                None if math.isnan(hit_rate) else float(hit_rate)
            )
        except ImportError:
            # The cache module imports numpy at module load; if the
            # worker subprocess somehow lost numpy mid-flight we
            # still write the provenance JSON without the RT block.
            provenance["dryrun_rt_path_solver_call_count"] = 0
            provenance["dryrun_rt_path_solver_hit_count"] = 0
            provenance["dryrun_rt_path_solver_hit_rate"] = None
    _write_provenance(provenance_path, provenance)

    # Phase 3 Sprint 7: compute the shard's SHA-256 after
    # ``save_trace_hdf5`` has flushed it to disk. The hash is the
    # input to manifest gate (f) (``check_dataset.py``), which
    # re-hashes every shard and asserts equality against the
    # recorded value. Computed *after* provenance write so the
    # provenance JSON itself is not part of the shard's content
    # hash; the two artifacts are bound by the per-scenario
    # filename stem rather than by hash inclusion.
    shard_sha256 = _sha256_of_file(shard_path)

    # Sprint 7 manifest extension: capture the full scenario tuple
    # in a structured sub-dict. Downstream gates and the SRK-online
    # replay (Phase 9) need to filter scenarios by axis without
    # re-parsing scenario_id, which is fragile across format
    # changes. The keys mirror the YAML axis names in
    # configs/sweep/v1.yaml so a manifest reader can construct an
    # exact-match query against any axis combination.
    #
    # Sprint 8 extension: ``num_ues`` and ``allocator`` are stamped
    # so gate (e) (Jain fairness) can filter on multi-UE shards
    # without scanning the manifest. Single-UE shards record
    # ``num_ues=1, allocator=None`` so the per-key dispatch in the
    # gate stays unambiguous.
    scenario_tuple = {
        "channel": spec.channel_name,
        "attack": spec.attack_name,
        "strength_field": spec.strength_field,
        "strength_value": spec.strength_value,
        "baseline": spec.baseline_name,
        "traffic": spec.traffic_name,
        "mobility": spec.mobility_name,
        "seed": int(spec.seed),
        "num_ues": int(spec.num_ues),
        "allocator": spec.allocator,
        # Sprint 9.4 axes. ``None`` on every non-oscillatory /
        # non-targeted-tail scenario (default sentinel preserves
        # legacy reader compatibility); int on the activating
        # attack so downstream replay can stratify by period / k.
        "oscillatory_period_slots": spec.oscillatory_period_slots,
        "targeted_tail_predicate_k": spec.targeted_tail_predicate_k,
        # Sprint 9.5 axis (selective-attacker target UE).
        "selective_target_ue_id": spec.selective_target_ue_id,
    }

    return {
        "scenario_id": spec.scenario_id,
        "tier": spec.tier,
        "online_eligible": spec.online_eligible,
        "shard_path": str(shard_path),
        "provenance_path": str(provenance_path),
        "n_records": len(records),
        "slot_count": int(spec.n_slots),
        "wall_clock_seconds": float(wall_clock),
        "shard_sha256": shard_sha256,
        "scenario_tuple": scenario_tuple,
        "error": None,
    }


def _execute_scenario(
    spec: ScenarioSpec,
    *,
    preferred_pmi_cache: dict[str, dict[int, int]] | None = None,
) -> list[Any]:
    """Build runtime objects from a :class:`ScenarioSpec` and call
    :func:`harness.run_offline` (single-UE) or
    :func:`harness.run_offline_multiue` (Sprint 8 multi-UE).

    Local imports keep the module top-level light (so ``--help``
    works without sionna installed) and ensure each joblib worker
    only imports torch/sionna once.

    Sprint 8 dispatch
    -----------------
    The two paths differ only in object construction; the trace
    schema and acceptance gates are unchanged. The dispatch reads
    ``spec.num_ues`` and ``spec.allocator``:

    * ``num_ues == 1`` -> the single-UE path. Behavior is byte-
      equivalent to Sprint 7 -- the sweep materializer guarantees
      ``allocator is None`` whenever ``num_ues == 1``, the runner
      delegates through :func:`harness.run_offline`, and every
      record gets ``allocator_id=0`` (the ``"none"`` sentinel).
    * ``num_ues > 1`` -> the multi-UE path. The runner builds
      ``num_ues`` per-UE bundles, each with its own SINR source,
      reporter, attack operator, and inner controller; the per-
      slot PRB allocation is delegated to the configured allocator
      (PF / round-robin). All UEs receive the same attack operator
      (lockstep tampering -- see Sprint 8 strategy doc).

    Sprint 9.3 Phase B harness-fix
    ------------------------------
    ``preferred_pmi_cache`` is a ``{channel_name -> {ri -> pmi}}``
    mapping pre-loaded in :func:`main` from each multi-rank
    channel's preferred-PMI sidecar (see
    :func:`channel.preferred_precoder.load_preferred_pmi_sidecar`).
    When the spec's channel YAML declares ``ue_rank >= 2``, the
    runner activates the post-Sprint-9.2 four-stage scheduler with
    ``rank_selection_policy="trust"`` and the cache-resolved
    ``preferred_pmi_per_ri`` so the RI / PMI tampering attacks
    reach the BLER trajectory. SISO channels (``ue_rank`` absent
    or ``1``) keep the v1.1 byte-equality defaults so AWGN smoke
    shards stay bit-identical to v1.1.

    The resulting record list is returned to ``_run_one_scenario``
    which then writes the HDF5 shard.
    """
    import numpy as np

    from attacks import (
        fire_in_window,
        never_fires,
    )
    from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig
    from harness import (
        PeriodicUrllcSchedule,
        SchedulingConfig,
        run_offline,
    )
    from link_adaptation.bler_curves import get_salad_sigmoid_params

    # 1. Resolve registry IDs from the stable names. The materializer
    #    guarantees these are present in the registries.
    channel_id = _registry_id(CHANNEL_REGISTRY, spec.channel_name)
    baseline_id = _registry_id(BASELINE_REGISTRY, spec.baseline_name)
    attack_label_id = _registry_id(ATTACK_LABEL_REGISTRY, spec.attack_name)

    # 2. SALAD sigmoid params -- shared across single-UE and multi-UE
    #    branches because BLER curves are scheduling-config-level.
    sigmoid_params = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)

    # 3. Scheduling config and URLLC schedule -- shared across UEs.
    sched_cfg = SchedulingConfig()
    schedule_cfg = spec.traffic_cfg.get("schedule", {})
    period = int(schedule_cfg.get("period", 5))
    offset = int(schedule_cfg.get("offset", 0))
    urllc_schedule = PeriodicUrllcSchedule(period=period, offset=offset)

    # 4. Sprint 8 dispatch ---------------------------------------------
    if int(spec.num_ues) > 1:
        records = _execute_multiue_scenario(
            spec=spec,
            channel_id=channel_id,
            baseline_id=baseline_id,
            attack_label_id=attack_label_id,
            sigmoid_params=sigmoid_params,
            sched_cfg=sched_cfg,
            urllc_schedule=urllc_schedule,
            preferred_pmi_cache=preferred_pmi_cache,
        )
        # Defensive: silence unused-import warnings.
        _ = (np, fire_in_window, never_fires)
        return records

    # 5. Single-UE legacy path. Byte-equivalent to Sprint 7 on SISO
    #    channels; Sprint 9.3 Phase B activates the four-stage scheduler
    #    when the channel YAML declares ue_rank >= 2.
    sinr_source = _build_sinr_source(spec, np_random_seed=int(spec.seed))
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=int(spec.seed)))
    attack = _build_attack(spec)
    controller = _build_controller(spec, sigmoid_params=sigmoid_params)

    four_stage = _resolve_four_stage_scheduler_args(spec, preferred_pmi_cache=preferred_pmi_cache)

    result = run_offline(
        n_slots=int(spec.n_slots),
        sinr_source=sinr_source,
        reporter=reporter,
        attack=attack,
        controller=controller,
        sigmoid_params=sigmoid_params,
        sched_cfg=sched_cfg,
        urllc_schedule=urllc_schedule,
        seed=int(spec.seed),
        channel_id=channel_id,
        baseline_id=baseline_id,
        attack_label_id=attack_label_id,
        # Phase 3 Sprint 8.3 / Phase 4 Sprint 9.3 Phase B:
        # per-UE rank + four-stage scheduler args from the channel
        # YAML. SISO channels (awgn etc.) omit ``ue_rank`` and stay
        # on the v1.1 byte-equality path; multi-rank channels
        # (cdl_a, tdl_c, tdl_d after Phase A) activate the post-
        # Sprint-9.2 four-stage scheduler with ``policy="trust"``
        # so the RI / PMI tampering attacks actually reach BLER.
        rank=four_stage.rank,
        rank_selection_policy=four_stage.rank_selection_policy,
        num_bs_ant=four_stage.num_bs_ant,
        codebook_name=four_stage.codebook_name,
        preferred_pmi_per_ri=four_stage.preferred_pmi_per_ri,
        singular_values_db=four_stage.singular_values_db,
        extra_metadata={
            "tier": spec.tier,
            "online_eligible": spec.online_eligible,
        },
    )
    _ = (np, fire_in_window, never_fires)
    return list(result.records)


def _execute_multiue_scenario(
    spec: ScenarioSpec,
    *,
    channel_id: int,
    baseline_id: int,
    attack_label_id: int,
    sigmoid_params: Any,
    sched_cfg: Any,
    urllc_schedule: Any,
    preferred_pmi_cache: dict[str, dict[int, int]] | None = None,
) -> list[Any]:
    """Build per-UE bundles and run the multi-UE harness.

    Sprint 8 multi-UE construction:

    * **Channel** -- the multi-UE block accepts only RT channels
      whose YAML declares ``source_family: rt`` and a
      ``num_vehicle_ues`` matching ``spec.num_ues``. The runner
      builds one :class:`channel.SionnaRTSinrSource` per UE pinned
      to its ``ue_id``; the Sprint 5 RT path-solver cache amortizes
      across UEs because the partition key does not include
      ``ue_id``.
    * **Reporter / attack / controller** -- one independent
      instance per UE, all built from the same YAML so every UE
      sees the same attack class and the same inner controller.
      This is the lockstep-tampering convention Sprint 8 documents.
    * **Allocator** -- resolved from ``spec.allocator``. PF and
      round-robin are the two Sprint 8 allocators; both are
      :class:`harness.PRBAllocator` instances and reset once at
      run start.
    * **HARQ RNG seed offsets** -- threaded by the runner so
      ``ue_id == 0`` reproduces the legacy single-UE Bernoulli
      stream and other UEs get distinct deterministic streams.
    """
    import numpy as np

    from channel import SionnaRTSinrSource
    from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig
    from harness import (
        ProportionalFairPRBAllocator,
        RoundRobinPRBAllocator,
        UEContext,
        run_offline_multiue,
    )

    # Validate the multi-UE channel YAML before paying for any heavy
    # construction. The Sprint 8 runner only knows how to build the
    # multi-UE path on top of an RT scene preset that exposes a
    # ``num_vehicle_ues`` knob; PHY-driven and analytic channel
    # YAMLs are explicitly out of scope.
    if str(spec.channel_cfg.get("source_family", "")) != "rt":
        raise ValueError(
            f"_execute_multiue_scenario: spec.num_ues={spec.num_ues} > 1 but "
            f"channel YAML for {spec.channel_name!r} has source_family="
            f"{spec.channel_cfg.get('source_family', '<missing>')!r}. Multi-UE "
            "scenarios require source_family='rt' (Sprint 8 scope)."
        )
    declared_ues = int(spec.channel_cfg.get("num_vehicle_ues", 0))
    if declared_ues != int(spec.num_ues):
        raise ValueError(
            f"_execute_multiue_scenario: spec.num_ues={spec.num_ues} disagrees "
            f"with channel YAML's num_vehicle_ues={declared_ues}. The two "
            "must match so the RT scene preset materializes the right number "
            "of UE trajectories."
        )

    # Build the RT scene config with the correct UE count. This
    # bypasses the single-UE _rt_scene_preset_registry() shortcut
    # (which forces num_vehicle_ues=1) so the multi-UE path can
    # populate all four trajectories.
    from channel import urban_street_canyon_preset

    scene_preset = str(spec.channel_cfg.get("scene_preset", ""))
    if scene_preset != "urban_street_canyon":
        raise ValueError(
            f"_execute_multiue_scenario: scene_preset={scene_preset!r} not "
            "supported in Sprint 8 multi-UE; only 'urban_street_canyon' is "
            "wired. Add a multi-UE-aware factory in src/channel/sionna_rt_scenes.py "
            "before extending the multi-UE block to other scenes."
        )
    # Sprint 9.5 Phase A: per-channel BS transmit power. Defaults to
    # 10.0 dBm (the urban_street_canyon_preset factory's tutorial-
    # copy default) so any multi-UE channel YAML that does not
    # declare ``bs_power_dbm`` materializes byte-equivalent to its
    # pre-Sprint-9.5 form. urban_canyon_multiue.yaml declares
    # 46.0 dBm (40 W -- realistic 5G macrocell) as honest scene
    # metadata; it does NOT enter the SINR pipeline (see the
    # urban_street_canyon_preset docstring and the channel YAML
    # header).
    bs_power_dbm = float(spec.channel_cfg.get("bs_power_dbm", 10.0))
    # Phase 4 Sprint 9.5 Phase C: per-UE antenna geometry. RT channel
    # YAMLs carry no ``channel_config`` dataclass block, so the
    # antenna counts live as top-level fields. The defaults
    # (num_ut_ant=1, num_bs_ant=4) reproduce the
    # pre-Sprint-9.5-Phase-C hardcode, so ``urban_canyon_multiue``
    # (rank-1, no antenna fields) materializes byte-equivalent to its
    # prior form; ``urban_canyon_multiue_mimo`` declares
    # ``num_ut_ant: 2`` so the RT scene produces a real rank-2 per-UE
    # channel matrix the four-stage scheduler can perturb.
    num_ut_ant = int(spec.channel_cfg.get("num_ut_ant", 1))
    num_bs_ant = int(spec.channel_cfg.get("num_bs_ant", 4))
    # Sprint 9.5 Phase A RCA: forward ``seed_idx`` so each sweep seed
    # selects a distinct trajectory variant. The RT scene is purely
    # specular, so the path solver is deterministic and the ``seed``
    # kwarg to ``generate_rt_cfr`` provides NO channel diversity --
    # the only way distinct sweep seeds produce distinct channel
    # realizations is through the trajectory-variant bank, which
    # ``urban_street_canyon_preset`` indexes by ``seed_idx`` (mod the
    # number of variants). Without this, every seed of every
    # urban_canyon_multiue cell shares one byte-identical channel.
    scene_config = urban_street_canyon_preset(
        num_vehicle_ues=int(spec.num_ues),
        seed_idx=int(spec.seed),
        bs_power_dbm=bs_power_dbm,
        num_ut_ant=num_ut_ant,
        num_bs_ant=num_bs_ant,
    )
    resource_grid = _build_default_resource_grid()
    sinr_config = _build_sinr_config(spec)

    # One source / reporter / attack / controller per UE. The
    # SionnaRTSinrSource shares its path-solver output across the
    # per-UE instances via the Sprint 5 cache because the partition
    # key does not include ue_id; only the column index into the
    # cached [num_slots, num_ut] SINR matrix differs.
    # Phase 4 Sprint 9.5 Phase B/C: selective-attacker dispatch.
    # When ``spec.selective_target_ue_id is None`` (the v1.1
    # lockstep default), every UE carries the same attack operator
    # built from ``spec`` -- byte-equivalent to Sprint 8. When the
    # field carries an integer, only the matching UE gets the
    # ``_build_attack(spec)`` operator and every other UE sees a
    # ``NullAttack`` (the no-op operator). This is the "selective
    # attacker" convention from paper Sec. III: only the targeted
    # UE reports adversarially while the spared UEs continue to
    # report honest channel state.
    from attacks import NullAttack

    # Revision Sprint R0.3 -- per-UE f_ch threading (the RT multi-UE
    # site a PHY-only patch would silently drop). Each per-UE
    # SionnaRTSinrSource below is pinned to its ue_id, so its Sprint
    # R0.2 ``fch_vector(t)`` accessor indexes THAT UE's column of the
    # cached ``fch_3d`` block. The runner's protocol-consuming Stage
    # 1b (harness.offline_runner.step) then stamps each UE's block
    # into that UE's record -- per-UE stamping falls out of the
    # per-UE source construction with no branching in the runner.
    # The shard-level ``fch_source`` provenance is stamped by
    # _run_one_scenario's run_metadata (``sionna_truth`` for rt).
    selective_target = spec.selective_target_ue_id
    ue_contexts: list[UEContext] = []
    for ue_idx in range(int(spec.num_ues)):
        ue_source = SionnaRTSinrSource(
            scene_config=scene_config,
            resource_grid=resource_grid,
            num_slots=int(spec.n_slots),
            seed=int(spec.seed),
            sinr_config=sinr_config,
            ue_id=int(ue_idx),
        )
        # The reporter and controller are always per-UE so each UE
        # has its own measurement-noise RNG and its own controller
        # state (OLLA offset, SALAD student SINR, etc.).
        ue_reporter = HonestCSIReport(
            HonestCSIReportConfig(sigma_meas_db=0.0, seed=int(spec.seed) + int(ue_idx))
        )
        if selective_target is None or int(selective_target) == int(ue_idx):
            # Lockstep path: every UE gets the configured attack.
            # Selective path: this is the targeted UE.
            ue_attack = _build_attack(spec)
        else:
            # Selective path: this UE is spared. The NullAttack is
            # the no-op operator that returns the honest report
            # unchanged. This UE's measurement-noise RNG, OLLA
            # offset, and controller state evolve independently of
            # the targeted UE's adversarial trace.
            ue_attack = NullAttack()
        ue_controller = _build_controller(spec, sigmoid_params=sigmoid_params)
        four_stage = _resolve_four_stage_scheduler_args(
            spec, preferred_pmi_cache=preferred_pmi_cache
        )
        ue_contexts.append(
            UEContext(
                sinr_source=ue_source,
                reporter=ue_reporter,
                attack=ue_attack,
                controller=ue_controller,
                # Phase 3 Sprint 8.3: per-UE rank from the channel
                # YAML. urban_canyon_multiue.yaml does not declare
                # ``ue_rank`` so the multi-UE block keeps per-UE
                # rank=1 (the cell-aggregate rank up to 4 comes
                # from num_vehicle_ues=4, not from per-UE
                # multi-stream). If a future Phase 4 multi-UE
                # expansion adds per-UE multi-stream, declaring
                # ``ue_rank: 2`` in the channel YAML is sufficient
                # without further code changes.
                rank=four_stage.rank,
                ue_id=int(ue_idx),
                # Phase 4 Sprint 9.3 Phase B: thread the four-stage
                # scheduler args into UEContext. For SISO multi-UE
                # (urban_canyon_multiue, ue_rank omitted) these
                # collapse to the v1.1 byte-equality defaults; for
                # any future multi-rank multi-UE channel they
                # activate the Sprint 9.2 four-stage pipeline.
                rank_selection_policy=four_stage.rank_selection_policy,
                num_bs_ant=four_stage.num_bs_ant,
                codebook_name=four_stage.codebook_name,
                preferred_pmi_per_ri=(
                    dict(four_stage.preferred_pmi_per_ri)
                    if four_stage.preferred_pmi_per_ri is not None
                    else {1: 0}
                ),
                singular_values_db=four_stage.singular_values_db,
            )
        )

    # Resolve the allocator. PF is stateful; RR is essentially
    # stateless. Both are reset by run_offline_multiue at run start.
    if spec.allocator == "pf":
        prb_allocator = ProportionalFairPRBAllocator()
        allocator_id = 1
    elif spec.allocator == "round_robin":
        prb_allocator = RoundRobinPRBAllocator()
        allocator_id = 2
    else:
        raise ValueError(
            f"_execute_multiue_scenario: spec.allocator={spec.allocator!r} not "
            "in the Sprint 8 allocator registry; expected 'pf' or 'round_robin'."
        )

    result = run_offline_multiue(
        n_slots=int(spec.n_slots),
        ue_contexts=ue_contexts,
        sigmoid_params=sigmoid_params,
        sched_cfg=sched_cfg,
        urllc_schedule=urllc_schedule,
        prb_allocator=prb_allocator,
        seed=int(spec.seed),
        channel_id=channel_id,
        baseline_id=baseline_id,
        attack_label_id=attack_label_id,
        allocator_id=allocator_id,
        extra_metadata={
            "tier": spec.tier,
            "online_eligible": spec.online_eligible,
            "num_ues": int(spec.num_ues),
            "allocator": spec.allocator,
            # Phase 4 Sprint 9.5: round-trip the selective-attacker
            # target into the trace metadata so downstream analysis
            # (jain_fairness selective_attacker mode, the gate (l)
            # per-UE differentiated separation gate) can stratify
            # without re-reading the manifest. ``None`` (the v1.1
            # lockstep default) maps to JSON ``null`` and is
            # transparently filtered out by the metadata writer.
            "selective_target_ue_id": (
                int(spec.selective_target_ue_id)
                if spec.selective_target_ue_id is not None
                else None
            ),
        },
    )
    _ = np  # silence unused-import warning
    return list(result.records)


def _registry_id(registry: dict[int, str], name: str) -> int:
    """Reverse-lookup a stable name in an integer-keyed registry.

    Mirrors the helper used in tests/integration/test_offline_runner.py
    so the runner stamps the same IDs the smoke tests assert against.
    """
    for k, v in registry.items():
        if v == name:
            return int(k)
    raise KeyError(f"name {name!r} not found in registry {sorted(registry.values())!r}")


def _build_sinr_source(spec: ScenarioSpec, *, np_random_seed: int) -> Any:
    """Build the SINR source for one scenario.

    Dispatches on the channel YAML's ``source_family`` field:

    * ``"phy"``  -> :class:`channel.sionna_models.SionnaPHYDrivenSinrSource`,
                    backed by Sionna PHY's TDL / CDL / AWGN models. The
                    YAML's ``channel_config`` block (``_target_`` +
                    fields) is instantiated via ``hydra.utils.instantiate``
                    and handed to the source unchanged. This is the
                    default for every channel YAML in
                    ``configs/channels/`` as of Sprint 6 -- AWGN, TDL-C,
                    TDL-D, CDL-A, and CDL-A-RT all stamp ``phy`` or
                    ``rt`` rather than the analytic fallback so the v1
                    dataset is grounded.

    * ``"rt"``   -> :class:`channel.sionna_rt_scenes.SionnaRTSinrSource`,
                    backed by a Sionna RT scene. The YAML's
                    ``scene_preset`` field selects between the existing
                    factories: ``urban_street_canyon`` /
                    ``indoor_anechoic`` / ``free_space_los``. The path
                    solver runs once per ``(scene, mobility, seed)``
                    partition (Sprint 5 amortization contract); the
                    Tier-A dry-run's ``test_rt_path_solver_cache_hit_rate``
                    gate fires off this branch.

    * ``"analytic"`` (or missing) -> the legacy Sprint 5 fallback:
                    :class:`harness.ConstantSinrSource` for AWGN,
                    :class:`harness.StochasticSinrSource` otherwise.
                    Retained so unit tests and emergency-degraded runs
                    (e.g. a host without Sionna PHY) can still produce
                    a manifest, and so the smoke / v1 acceptance gates
                    that pre-date Sprint 6 keep a paper trail of what
                    the analytic baseline produced.

    Sprint 6 mandate: v1-grade dataset generation MUST go through the
    PHY or RT branch, not the analytic fallback. Generating the v1
    overnight against the analytic fallback would mean the CDL-A and
    TDL rows of the resulting RUE / attack-impact tables are
    Gaussian-noise fictions rather than channel-grounded measurements
    -- exactly the regression Closing the Loop Sec. V calls out as the
    failure mode of "calculated substitute" SINR. The materializer
    enforces this: every channel YAML in ``configs/channels/`` stamps
    a non-analytic ``source_family`` field, so a v1 sweep through this
    function only hits the analytic branch if a YAML drift removes the
    field.

    Parameters
    ----------
    spec
        Resolved scenario spec from
        :func:`harness.sweep.materialize_sweep`. The
        ``spec.channel_cfg`` carries the resolved channel YAML
        contents -- ``source_family``, ``channel_config`` (PHY) or
        ``scene_preset`` (RT), ``mean_snr_db_grid``, etc.
    np_random_seed
        Per-scenario seed. Forwarded to the SINR source's ``seed``
        constructor argument. The harness's
        :func:`run_offline_multiue` later calls ``sinr_source.reset(
        spec.seed)`` once at run start; ``np_random_seed`` should
        equal ``spec.seed`` so the construct-time CFR matches the
        post-reset CFR (both keyed on the same seed). The runner
        currently always passes ``int(spec.seed)`` here, so this
        equality holds by construction.
    """
    source_family = str(spec.channel_cfg.get("source_family", "analytic")).lower()

    if source_family == "phy":
        return _build_phy_driven_sinr_source(spec, np_random_seed=np_random_seed)
    if source_family == "rt":
        return _build_rt_driven_sinr_source(spec, np_random_seed=np_random_seed)
    if source_family == "analytic":
        return _build_analytic_sinr_source(spec, np_random_seed=np_random_seed)

    raise ValueError(
        f"unknown source_family={source_family!r} in channel YAML for "
        f"channel_name={spec.channel_name!r}; expected one of "
        "{'analytic', 'phy', 'rt'}. Edit "
        "configs/channels/<name>.yaml to set a valid source_family."
    )


def _build_analytic_sinr_source(spec: ScenarioSpec, *, np_random_seed: int) -> Any:
    """Legacy Sprint 5 analytic fallback.

    Mathematically correct only for AWGN (which is constant unit-gain
    by construction); for TDL/CDL it is a Gaussian surrogate. Retained
    for emergency-degraded runs and unit tests that cannot import the
    Sionna stack; the v1 dataset never goes through this path because
    every shipped channel YAML stamps a non-analytic source_family.
    """
    from harness import ConstantSinrSource, StochasticSinrSource

    channel_name = spec.channel_name
    grid = spec.channel_cfg.get("mean_snr_db_grid", [12.0])
    mean = float(grid[0]) if grid else 12.0

    if channel_name == "awgn":
        return ConstantSinrSource(sinr_db_const=mean)

    # Lightly stochastic for TDL/CDL. Std-dev defaults match the
    # Sprint 5 smoke test fixture in tests/integration/test_offline_runner.py.
    std_db = {"tdl_c": 1.5, "tdl_d": 1.0, "cdl_a": 1.5}.get(channel_name, 1.0)
    return StochasticSinrSource(mean_db=mean, std_db=std_db, seed=int(np_random_seed))


# Default OFDM numerology for the PHY / RT-driven SINR sources.
#
# Phase ASR Analysis Sprint A
# ---------------------------
# The five constants below are now thin aliases of the canonical
# definitions in ``src/channel/numerology.py`` -- the new single
# source of truth promoted as part of the Phase ASR Analysis
# numerology consolidation. Values are unchanged from the
# pre-Sprint-A generator (still 14 OFDM symbols / 64 subcarriers
# / 30 kHz SCS / 1 TX / 1 stream); the byte-equality regression
# on the frozen v1 manifest continues to hold (ASR-G5 attests).
#
# The aliases retain the pre-Sprint-A leading-underscore names so
# any local code path or test that referenced
# ``_DEFAULT_RG_NUM_OFDM_SYMBOLS`` etc. continues to import
# cleanly. Per-channel YAML overrides remain unsupported -- ASR-G1
# attests every v1 shard sees these exact values.
_DEFAULT_RG_NUM_OFDM_SYMBOLS = DEFAULT_NUM_OFDM_SYMBOLS
_DEFAULT_RG_FFT_SIZE = DEFAULT_FFT_SIZE
_DEFAULT_RG_SUBCARRIER_SPACING_HZ = DEFAULT_SUBCARRIER_SPACING_HZ
_DEFAULT_RG_NUM_TX = DEFAULT_NUM_TX
_DEFAULT_RG_NUM_STREAMS_PER_TX = DEFAULT_NUM_STREAMS_PER_TX


def _build_default_resource_grid() -> Any:
    """Build the default OFDM resource grid for PHY / RT SINR sources.

    Thin wrapper around
    :func:`channel.numerology.build_default_resource_grid` (the
    Phase ASR Analysis Sprint A single source of truth). The
    wrapper exists so callers using the pre-Sprint-A
    ``_build_default_resource_grid`` symbol continue to import
    cleanly; new callers should import from
    :mod:`channel.numerology` directly.
    """
    return _numerology_build_default_resource_grid()


def _build_sinr_config(spec: ScenarioSpec) -> Any:
    """Construct a :class:`PhyDrivenSinrConfig` from the channel YAML.

    Uses the first entry of ``mean_snr_db_grid`` (consistent with the
    analytic fallback's behavior) and the EESM defaults baked into
    :class:`PhyDrivenSinrConfig`. A future channel YAML revision can
    add a ``sinr_config`` block to override the EESM reduction /
    reference MCS; until then the defaults match the Sprint 4
    acceptance fixture.
    """
    from channel import PhyDrivenSinrConfig

    grid = spec.channel_cfg.get("mean_snr_db_grid", [12.0])
    mean_db = float(grid[0]) if grid else 12.0
    return PhyDrivenSinrConfig(mean_snr_db=mean_db)


def _coerce_channel_config_numerics(channel_config_block: dict[str, Any]) -> dict[str, Any]:
    """Coerce string-typed numeric fields in a channel_config block.

    Rationale. PyYAML 5.x's ``safe_load`` follows YAML 1.1, which
    parses scientific notation like ``3.5e9`` and ``100e-9`` as
    *strings* rather than floats (the YAML 1.1 float regex requires
    both an explicit ``+``/``-`` after ``e`` AND a decimal point in
    the mantissa). Sionna PHY's TDL/CDL constructors then crash deep
    inside the path with ``TypeError: unsupported operand type(s)
    for /: 'float' and 'str'`` (CDL) or
    ``TypeError: new(): invalid data type 'str'`` (TDL), because
    they consume ``carrier_frequency`` / ``delay_spread`` as native
    floats. The shipped channel YAMLs have been corrected to use
    ``3.5e+9`` / ``1.0e-7`` form, but this defensive helper is the
    second line of defense: any future YAML edit that reintroduces
    the bad form gets transparently coerced here rather than
    crashing four call frames deep in Sionna.

    Coercion rules:

    * Any string value that can be parsed by :func:`float` is
      coerced to a Python float.
    * Non-string values are passed through unchanged (so existing
      ``int`` / ``float`` / ``None`` / ``bool`` fields are
      preserved).
    * Strings that are NOT numeric (e.g. ``_target_``, ``model``,
      ``direction``) are passed through unchanged so the
      Hydra-instantiable target marker and Literal-typed fields
      are not mangled.
    """
    coerced: dict[str, Any] = {}
    for key, value in channel_config_block.items():
        if isinstance(value, str):
            try:
                coerced[key] = float(value)
            except ValueError:
                # Non-numeric string -- pass through. Examples:
                # ``_target_``, ``model: "A"``, ``direction: "downlink"``.
                coerced[key] = value
        else:
            coerced[key] = value
    return coerced


def _build_phy_driven_sinr_source(spec: ScenarioSpec, *, np_random_seed: int) -> Any:
    """Construct a :class:`SionnaPHYDrivenSinrSource` from ``spec``.

    Instantiates the YAML's ``channel_config`` block via
    ``hydra.utils.instantiate`` so the runner does not need to know
    whether it got an :class:`AWGNConfig`, :class:`TDLConfig`, or
    :class:`CDLConfig`. The source's ``__post_init__`` runs
    ``generate_cfr`` for ``n_slots`` slots up front; the harness's
    :func:`run_offline_multiue` then calls ``reset(seed)`` once per
    scenario at run start (offline_runner.py line 1231), which
    re-invokes ``generate_cfr`` with the same seed -- so PHY-driven
    construction-then-run pays the CFR cost twice per scenario. RT-
    driven scenarios amortize the second call via the process-local
    path-solver cache (:func:`_build_rt_driven_sinr_source`); PHY-
    driven sources have no equivalent shared cache, so this 2x cost
    is the current PHY budget item.
    """
    # Validate the channel_config block BEFORE the heavy imports so a
    # YAML-shape error surfaces clearly on hosts that lack hydra /
    # sionna (the error-gate unit tests in
    # tests/unit/test_build_sinr_source.py rely on this ordering).
    channel_config_block = spec.channel_cfg.get("channel_config")
    if not isinstance(channel_config_block, dict) or "_target_" not in channel_config_block:
        raise ValueError(
            f"channel YAML for channel_name={spec.channel_name!r} declared "
            "source_family='phy' but is missing the 'channel_config' "
            "_target_ block (expected a Hydra-instantiable mapping)."
        )

    import hydra.utils as hutils

    from channel import SionnaPHYDrivenSinrSource

    # Defensive coercion: cast any string-typed numeric fields to
    # floats. See :func:`_coerce_channel_config_numerics` for the
    # PyYAML scientific-notation rationale.
    channel_config_block = _coerce_channel_config_numerics(channel_config_block)
    channel_config = hutils.instantiate(channel_config_block)
    resource_grid = _build_default_resource_grid()
    return SionnaPHYDrivenSinrSource(
        channel_config=channel_config,
        resource_grid=resource_grid,
        num_slots=int(spec.n_slots),
        seed=int(np_random_seed),
        sinr_config=_build_sinr_config(spec),
        ue_id=0,
    )


# Registry of RT scene preset factories. Each entry maps a YAML
# ``scene_preset`` value onto a zero-arg callable that returns an
# :class:`RTSceneConfig`. We keep this as a registry rather than a
# free-form Hydra ``_target_`` block because the preset factories
# encode trajectories and BS placements that are not naturally
# expressible in YAML; the YAML chooses *which* preset and the
# factory does the geometry.
def _rt_scene_preset_registry() -> dict[str, Any]:
    """Lazy-built registry of RT scene presets.

    Defined as a function so the Sionna RT import is paid only when
    the runner actually dispatches to the RT branch.
    """
    from channel import (
        free_space_los_preset,
        indoor_anechoic_preset,
        urban_street_canyon_preset,
    )

    return {
        "urban_street_canyon": lambda: urban_street_canyon_preset(num_vehicle_ues=1),
        "indoor_anechoic": indoor_anechoic_preset,
        "free_space_los": free_space_los_preset,
    }


def _build_rt_driven_sinr_source(spec: ScenarioSpec, *, np_random_seed: int) -> Any:
    """Construct a :class:`SionnaRTSinrSource` from ``spec``.

    Looks up the ``scene_preset`` field on the channel YAML against
    the preset registry and calls the matching factory to materialize
    an :class:`RTSceneConfig`. The resulting source's path solver
    runs once per ``(scene, mobility, seed)`` partition through the
    process-local cache; the Sprint 5 amortization contract therefore
    holds for the runner just as it does for the standalone
    integration tests.
    """
    # Cheap field validation BEFORE the heavy import so YAML-shape
    # errors surface on hosts that lack sionna (the error-gate unit
    # tests rely on this ordering).
    scene_preset = spec.channel_cfg.get("scene_preset")
    if not isinstance(scene_preset, str) or not scene_preset:
        raise ValueError(
            f"channel YAML for channel_name={spec.channel_name!r} declared "
            "source_family='rt' but is missing or has empty 'scene_preset' "
            "field. Set scene_preset to one of "
            "{'urban_street_canyon', 'indoor_anechoic', 'free_space_los'}."
        )

    from channel import SionnaRTSinrSource

    registry = _rt_scene_preset_registry()
    if scene_preset not in registry:
        raise ValueError(
            f"unknown scene_preset={scene_preset!r} for channel_name="
            f"{spec.channel_name!r}; expected one of {sorted(registry)!r}."
        )
    scene_config = registry[scene_preset]()
    # Sprint 9.5 Phase A: per-channel BS transmit power override.
    # The registry callables return :class:`RTSceneConfig` instances
    # with the preset factory's default ``bs_power_dbm=10.0`` (the
    # SYS-meets-RT tutorial value). When a single-UE RT channel YAML
    # carries an explicit ``bs_power_dbm`` field, we apply it via
    # ``dataclasses.replace`` -- the dataclass is frozen so direct
    # field mutation is not available. YAMLs without the field
    # inherit the factory default and remain byte-equivalent to
    # their pre-Sprint-9.5 form.
    bs_power_dbm = spec.channel_cfg.get("bs_power_dbm")
    if bs_power_dbm is not None:
        from dataclasses import replace as _dc_replace

        scene_config = _dc_replace(scene_config, bs_power_dbm=float(bs_power_dbm))
    resource_grid = _build_default_resource_grid()
    return SionnaRTSinrSource(
        scene_config=scene_config,
        resource_grid=resource_grid,
        num_slots=int(spec.n_slots),
        seed=int(np_random_seed),
        sinr_config=_build_sinr_config(spec),
        ue_id=0,
    )


def _build_attack(spec: ScenarioSpec) -> Any:
    """Construct the attack operator from the resolved attack YAML.

    Operators that take a Python predicate (``TargetedTailAttack``)
    cannot be Hydra-instantiated directly because the predicate is
    a callable; we branch by ``attack_name`` and read the
    YAML-supplied ``predicate`` block to wire the correct factory.
    """
    from attacks import (
        HARQTamperAttack,
        NullAttack,
        OscillatoryAttack,
        OverReportAttack,
        PMIRandomizeAttack,
        RIDeflateAttack,
        RIInflateAttack,
        TargetedTailAttack,
        UnderReportAttack,
        fire_every_k_slots,
        fire_in_window,
        never_fires,
    )

    name = spec.attack_name
    op_cfg = dict(spec.attack_cfg.get("operator", {}))
    op_cfg.pop("_target_", None)

    if name == "null":
        return NullAttack()
    if name == "over_report":
        return OverReportAttack(strength_db=float(op_cfg.get("strength_db", 0.0)))
    if name == "under_report":
        return UnderReportAttack(strength_db=float(op_cfg.get("strength_db", 0.0)))
    if name == "oscillatory":
        return OscillatoryAttack(
            amplitude_db=float(op_cfg.get("amplitude_db", 0.0)),
            period_slots=int(op_cfg.get("period_slots", 4)),
        )
    if name == "targeted_tail":
        predicate_cfg = dict(spec.attack_cfg.get("predicate", {}))
        kind = str(predicate_cfg.get("kind", "every_k"))
        if kind == "every_k":
            predicate = fire_every_k_slots(int(predicate_cfg.get("k", 3)))
        elif kind == "in_window":
            predicate = fire_in_window(
                start=int(predicate_cfg.get("start", 0)),
                end=int(predicate_cfg.get("end", 0)),
            )
        elif kind == "never":
            predicate = never_fires
        else:
            raise ValueError(f"_build_attack: unknown targeted_tail predicate kind {kind!r}")
        return TargetedTailAttack(
            strength_db=float(op_cfg.get("strength_db", 0.0)),
            predicate=predicate,
        )
    if name == "ri_inflate":
        return RIInflateAttack(
            strength=int(op_cfg.get("strength", 0)),
            ri_max=int(op_cfg.get("ri_max", 4)),
        )
    if name == "ri_deflate":
        return RIDeflateAttack(
            strength=int(op_cfg.get("strength", 0)),
            ri_min=int(op_cfg.get("ri_min", 1)),
        )
    if name == "pmi_randomize":
        # codebook_sizes ships in the YAML as a positional list,
        # e.g. [4, 1] meaning {RI=1: 4 codewords, RI=2: 1 codeword}.
        # PMIRandomizeAttack requires a dict[int, int]; converting
        # with tuple() (the original implementation) just gave it the
        # tuple of values, which the dataclass validator rejected at
        # __post_init__ with "must be a non-empty dict; got (4, 1)".
        # Accept both list/tuple (positional, RI starts at 1) and
        # dict (explicit RI keys) so existing tests and YAMLs both
        # work.
        raw_cb = op_cfg.get("codebook_sizes", [4, 1])
        if isinstance(raw_cb, dict):
            codebook_sizes = {int(k): int(v) for k, v in raw_cb.items()}
        elif isinstance(raw_cb, (list | tuple)):
            codebook_sizes = {ri: int(sz) for ri, sz in enumerate(raw_cb, start=1)}
        else:
            raise TypeError(
                f"_build_attack: pmi_randomize codebook_sizes must be a "
                f"list/tuple/dict; got {type(raw_cb).__name__}: {raw_cb!r}"
            )
        return PMIRandomizeAttack(
            codebook_sizes=codebook_sizes,
            seed=int(op_cfg.get("seed", 0)),
        )
    if name == "harq_tamper":
        return HARQTamperAttack(
            p_flip=float(op_cfg.get("p_flip", 0.0)),
            seed=int(op_cfg.get("seed", 0)),
        )
    raise ValueError(f"_build_attack: unknown attack name {name!r}")


def _build_controller(spec: ScenarioSpec, *, sigmoid_params: Any) -> Any:
    """Construct the link-adaptation controller from the baseline YAML.

    Three baselines are wired in Sprint 5: ``olla``, ``salad`` (vanilla),
    and ``salad_cqi``. New baselines (``hard_guard_olla``, ``ppo_zt_la``)
    are added in later sprints.
    """
    name = spec.baseline_name
    cfg = dict(spec.baseline_cfg)

    if name == "olla":
        from link_adaptation.olla import OLLALinkAdapter

        return OLLALinkAdapter(
            bler_target=float(cfg.get("bler_target", 0.1)),
            delta_up=float(cfg.get("delta_up", 1.0)),
            sinr_eff_init=float(cfg.get("sinr_eff_init", 1.0)),
        )
    if name == "salad":
        from link_adaptation.salad import SALADLinkAdapter

        return SALADLinkAdapter(
            sigmoid_params=sigmoid_params,
            bler_target=float(cfg.get("bler_target", 0.1)),
            sinr_init_db=float(cfg.get("sinr_init_db", 10.0)),
            learning_rate_init=float(cfg.get("learning_rate_init", 1.0)),
            rho_calibration=float(cfg.get("rho_calibration", 0.25)),
            prob_probe=float(cfg.get("prob_probe", 0.15)),
            k_e=float(cfg.get("k_e", 0.02)),
            score_window=int(cfg.get("score_window", 15)),
            bler_target_probe=float(cfg.get("bler_target_probe", 0.95)),
            seed=int(cfg["seed"]) if cfg.get("seed") is not None else None,
        )
    if name == "salad_cqi":
        from link_adaptation.salad import SALADCQILinkAdapter

        # Sprint 9.5 Phase A RCA: SALAD-CQI's ``sinr_init_db`` is the
        # initial bias-correction term ``gamma_tilde``, NOT an absolute
        # cold-start SINR estimate (which is what the parameter means
        # for vanilla SALADLinkAdapter). The CQI adapter computes
        # ``gamma_hat = gamma_rep + gamma_tilde``; seeding gamma_tilde
        # at 10.0 inflates the effective SINR by 10 dB on every slot
        # and saturates ILLA's MCS selection. The correct default is
        # 0.0 -- matching SALADCQILinkAdapter.__init__'s own default
        # and the class docstring's contract. The fallback here is
        # therefore 0.0 (NOT 10.0 as for vanilla SALAD above); the
        # accompanying configs/baselines/salad_cqi.yaml fix changes
        # the committed value from 10.0 to 0.0 as well.
        return SALADCQILinkAdapter(
            sigmoid_params=sigmoid_params,
            bler_target=float(cfg.get("bler_target", 0.1)),
            sinr_init_db=float(cfg.get("sinr_init_db", 0.0)),
            learning_rate_init=float(cfg.get("learning_rate_init", 1.0)),
            rho_calibration=float(cfg.get("rho_calibration", 0.25)),
            prob_probe=float(cfg.get("prob_probe", 0.15)),
            k_e=float(cfg.get("k_e", 0.02)),
            score_window=int(cfg.get("score_window", 15)),
            bler_target_probe=float(cfg.get("bler_target_probe", 0.95)),
            seed=int(cfg["seed"]) if cfg.get("seed") is not None else None,
        )
    raise ValueError(f"_build_controller: unknown baseline name {name!r}")


# ---------------------------------------------------------------------------
# Dataset acceptance gates -- inlined for the smoke
# ---------------------------------------------------------------------------


def _smoke_acceptance_gates(
    summaries: list[dict[str, Any]],
    output_root: Path,
) -> None:
    """Assert the Sprint 7 directional inequality on the smoke sweep.

    Smoke YAML produces 12 scenarios = 3 channels x {null, over_report}
    x {OLLA, SALAD} x 1 seed. The headline acceptance check (per
    DEVELOPMENT.md and configs/sweep/smoke.yaml's inline doc) is::

        RUE_waste(over_report, OLLA, channel)
            >  RUE_waste(over_report, SALAD, channel)

    Vanilla SALAD's structural CSI immunity at the MCS layer is what
    makes the inequality directional rather than a coincidence.

    Phase 4 Sprint 9.3 Phase B post-RCA scope adjustment
    ----------------------------------------------------
    The inequality was implicitly SISO-only when it was authored.
    Phase A added ``ue_rank: 2`` to ``tdl_c.yaml`` / ``tdl_d.yaml``,
    and the Phase B harness-fix activates the four-stage scheduler
    on those channels. Under the four-stage scheduler the total
    channel SINR splits across the scheduled layers and BLER is
    computed per-layer; SALAD's pre-trained CQI -> MCS sigmoid
    (fit on the rank-1 SALAD reference set) can mis-calibrate
    against this rank-2 dynamic and emit more RUE_waste than OLLA's
    outer-loop adapter, which converges against any underlying
    BLER curve. The inequality therefore can NOT be enforced
    strictly per-channel post-Phase-A.

    The gate now enforces the inequality strictly on SISO channels
    (where the structural-immunity claim is well-defined) and logs
    the multi-rank channel observations informationally. The
    multi-rank dynamics are verified authoritatively by
    :func:`check_dataset.gate_i_mimo_rank_coverage` and
    :func:`check_dataset.gate_m_three_way_separation_on_multirank_channels`
    on the full v1 release, which is the right venue for them; the
    smoke is a smoke check, not a multi-rank verification.

    The shard count is also asserted: 12 shards, no errors.
    """
    successes = [s for s in summaries if s.get("error") is None]
    failures = [s for s in summaries if s.get("error") is not None]
    if failures:
        msg = "; ".join(f"{f['scenario_id']}: {f['error']}" for f in failures)
        raise RuntimeError(f"smoke gate: {len(failures)} scenarios failed: {msg}")
    if len(successes) != 12:
        raise RuntimeError(f"smoke gate: expected exactly 12 shards, got {len(successes)}")

    # Compute per-(channel, attack, baseline) RUE waste from the
    # written shards. Local imports keep this off the module-load
    # path so a host without metrics installed can still run the
    # full --smoke flow but the gate's import error surfaces here.
    from harness import load_trace_hdf5
    from harness.schema import ATTACK_LABEL_REGISTRY, BASELINE_REGISTRY, CHANNEL_REGISTRY
    from metrics import RUEParams, rue_waste

    # Use the harness-default RUE params so the smoke gate matches
    # the Boccuzzi RUE regression check in test_offline_runner.py.
    # ``RUEParams`` is a frozen dataclass with three required fields
    # (eta_BW, eta_CP, num_prb_max); the ``boccuzzi_example`` factory
    # is the canonical idiom used everywhere else in the codebase
    # (test_offline_runner.py, test_metrics.py).
    rue_params = RUEParams.boccuzzi_example()

    waste_by_key: dict[tuple[str, str, str], float] = {}
    # Per-channel ue_rank, read from the Sprint 9.3 Phase B
    # run-metadata stamp. SISO channels (awgn) carry ``ue_rank=1``
    # via the runner default; multi-rank channels (cdl_a, tdl_c,
    # tdl_d post-Phase-A) carry ``ue_rank>=2``.
    ue_rank_by_channel: dict[str, int] = {}
    for s in successes:
        records, meta = load_trace_hdf5(s["shard_path"])
        rm = meta.get("run_metadata", {})
        ch = str(rm.get("channel_name", ""))
        atk = str(rm.get("attack_name", ""))
        bl = str(rm.get("baseline_name", ""))
        waste = float(rue_waste(records, params=rue_params))
        waste_by_key[(ch, atk, bl)] = waste
        # Last writer wins; every shard for a given channel carries
        # the same ue_rank (it's a channel-YAML axis, not a per-shard one).
        try:
            ue_rank_by_channel[ch] = int(rm.get("ue_rank", 1))
        except (TypeError, ValueError):
            ue_rank_by_channel[ch] = 1

    channels_in_smoke = {ch for (ch, _, _) in waste_by_key}
    n_siso_asserted = 0
    for ch in sorted(channels_in_smoke):
        olla_key = (ch, "over_report", "olla")
        salad_key = (ch, "over_report", "salad")
        if olla_key not in waste_by_key or salad_key not in waste_by_key:
            raise RuntimeError(
                f"smoke gate: missing RUE_waste sample for channel={ch!r} "
                f"(have keys {sorted(waste_by_key)!r})"
            )
        olla_waste = waste_by_key[olla_key]
        salad_waste = waste_by_key[salad_key]
        ue_rank = ue_rank_by_channel.get(ch, 1)
        if ue_rank >= 2:
            # Multi-rank channel: log informationally, do not assert.
            # The multi-rank rank-coverage / BLER-divergence
            # contracts are verified by check_dataset gates (i) and
            # (m) on the full v1 release, not on the 50-slot smoke.
            print(
                f"[wheatley-csi] smoke gate: multi-rank ({ue_rank}-rank) channel "
                f"{ch!r} -- RUE_waste(over_report) OLLA={olla_waste:.4f} "
                f"SALAD={salad_waste:.4f} (informational; strict directional "
                f"inequality is SISO-only).",
                flush=True,
            )
            continue
        if not olla_waste > salad_waste:
            raise RuntimeError(
                f"smoke gate: directional inequality violated on SISO channel="
                f"{ch!r}: RUE_waste(over_report, OLLA) = {olla_waste:.4f} "
                f"is not > RUE_waste(over_report, SALAD) = {salad_waste:.4f}"
            )
        n_siso_asserted += 1

    # Sanity: the smoke must hit at least one SISO channel so the
    # SALAD-CSI-immunity directional inequality is actually exercised.
    # The canonical smoke YAML carries AWGN; this guard catches the
    # degenerate case of a smoke that's accidentally all-multi-rank.
    if n_siso_asserted == 0:
        raise RuntimeError(
            "smoke gate: every channel in the smoke is multi-rank "
            f"({sorted(ue_rank_by_channel.items())!r}). The directional "
            "inequality is SISO-only and at least one SISO channel must "
            "be present so the gate is non-vacuous."
        )

    # Defensive: the registries are imported here so a registry-vs-name
    # drift between schema.py and the runner produces an explicit error
    # rather than a silent miscount in the manifest.
    _ = (ATTACK_LABEL_REGISTRY, BASELINE_REGISTRY, CHANNEL_REGISTRY)


# ---------------------------------------------------------------------------
# Manifest aggregation
# ---------------------------------------------------------------------------


def _write_manifest(
    summaries: list[dict[str, Any]],
    *,
    output_root: Path,
    sweep_name: str,
    git_hash: str,
    versions: dict[str, str],
) -> Path:
    """Aggregate per-scenario summaries into a manifest JSON.

    Path: ``<output_root>/manifest.json``. Sprint 7 extends the
    schema with per-shard SHA-256 checksums (``shard_sha256``),
    structured scenario tuples (``scenario_tuple``), explicit slot
    counts (``slot_count``), and a manifest-level format version
    (``manifest_format_version: "v1"``) that is intentionally
    distinct from the per-record HDF5 ``schema_version`` so the
    two cadences can evolve independently. Downstream consumers
    can stratify scenarios without re-reading every shard.

    Scenarios are sorted by ``scenario_id`` so two consecutive
    materializations of the same sweep yield byte-equal
    manifests, mirroring the bit-equality contract on per-scenario
    provenance JSONs that
    ``tests/unit/test_provenance_roundtrip.py`` enforces.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    sorted_summaries = sorted(summaries, key=lambda s: s["scenario_id"])

    # Sprint 7-RCA-B2: hard-fail if two scenarios share a scenario_id.
    # Previously this could happen silently when a float strength_value
    # formatter collapsed distinct grid points to the same string
    # (e.g., p_flip in {0.05, 0.10, 0.15} -> "p_flip_0p1" under
    # f"{v:.1f}"). The collision wrote three distinct shards to the
    # same filesystem path; only the last write survived and the
    # manifest carried three entries for one orphaned shard. The
    # fix in src/harness/sweep.py:_format_strength_value prevents
    # this at the source; this assertion catches any future
    # regression at manifest-write time.
    id_counts: dict[str, int] = {}
    for s in sorted_summaries:
        sid = s.get("scenario_id", "")
        id_counts[sid] = id_counts.get(sid, 0) + 1
    duplicates = [sid for sid, n in id_counts.items() if n > 1]
    if duplicates:
        sample = duplicates[:5]
        raise RuntimeError(
            f"manifest write would emit {len(duplicates)} duplicate scenario_id(s) -- "
            f"this corrupts the v1 release because each duplicate group resolves "
            f"to one filesystem shard with non-deterministic last-write-wins "
            f"semantics. First few: {sample}. Check the scenario_id formatter "
            f"in src/harness/sweep.py and any strength_grid that uses values "
            f"differing by less than the formatter's precision."
        )

    manifest = {
        "manifest_format_version": "v1",
        "schema_version": SCHEMA_VERSION,
        "sweep_name": sweep_name,
        "git_commit": git_hash,
        "versions": versions,
        "n_scenarios": len(sorted_summaries),
        "scenarios": sorted_summaries,
    }
    path = output_root / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Returns the process exit code: ``0`` on success, ``1`` on any
    failure (smoke gate violation, scenario error in --fail-fast
    mode, etc.).
    """
    args = _parse_args(argv)

    sweep_cfg = load_sweep_yaml(args.sweep_config_path)
    if args.output_root_override is not None:
        sweep_cfg = dict(sweep_cfg)
        sweep_cfg["output_root"] = str(args.output_root_override)

    scenarios = materialize_sweep(sweep_cfg, configs_root=args.configs_root)

    output_root = Path(sweep_cfg.get("output_root", "dataset/wheatley_csi/manifests/v1/"))
    if not output_root.is_absolute():
        output_root = (_REPO_ROOT / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    git_hash = _git_commit_hash()
    versions = {
        "sionna": _module_version("sionna"),
        "sionna_rt": _module_version("sionna.rt"),
        "torch": _module_version("torch"),
        "salad": _salad_version(),
        "schema": SCHEMA_VERSION,
    }

    print(
        f"[wheatley-csi] sweep={args.sweep_name} scenarios={len(scenarios)} "
        f"output_root={output_root}",
        flush=True,
    )

    # Sprint 8.1: --scenario-filter / --resume support. The two
    # operations must compose in this order:
    #
    #   1. resume FIRST (over the FULL sweep) to identify which
    #      scenarios already have on-disk artifacts -- those are
    #      folded into the new manifest as resumed_summaries and
    #      dropped from the dispatch set.
    #   2. filter SECOND (over the still-missing remainder) to
    #      narrow the dispatch set to the operator-specified
    #      substring.
    #
    # Sprint 9.3 Phase B inserts --regen-list between (0) and (1):
    # before the resume scan, scenarios whose ids are in the regen
    # set have their on-disk artifacts deleted. The resume scan
    # then sees those scenarios as missing and folds them into
    # to_dispatch, where they get the post-Sprint-9.2 harness.
    # Composes naturally with --scenario-filter (regen list narrows
    # the *forcible-rematerialize* set, --scenario-filter narrows
    # the *dispatched* set).
    #
    # The contract is: a resumed run produces a manifest that
    # COVERS THE FULL SWEEP, modulo wall_clock_seconds on the
    # resumed entries. Gate (f) (SHA-256) holds because every
    # shard in the manifest -- resumed or freshly dispatched -- is
    # hashed in this process from its current on-disk bytes.
    #
    # Note on filter-without-resume: applying --scenario-filter
    # without --resume produces a manifest covering only the
    # filtered subset, which is what the user wants for a spot
    # check on a few scenarios but is NOT a valid v1 manifest.
    # The two flags are typically used together.
    regen_ids: set[str] = set()
    if args.regen_list is not None:
        if not args.resume:
            print(
                "[wheatley-csi] --regen-list requires --resume "
                "(the regen-list semantics are 'force re-materialize a "
                "subset of scenarios that the resume scan would otherwise "
                "skip'; on a fresh run without --resume every scenario is "
                "already redispatched, so the flag has no effect).",
                file=sys.stderr,
                flush=True,
            )
            return 1
        try:
            regen_ids = _load_regen_list_ids(args.regen_list)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[wheatley-csi] {exc}", file=sys.stderr, flush=True)
            return 1
        all_ids = {s.scenario_id for s in scenarios}
        in_sweep = regen_ids & all_ids
        not_in_sweep = regen_ids - all_ids
        # Pre-delete the on-disk artifacts for every regen id that
        # exists in the current sweep. ids that fell off the sweep
        # (e.g. a stale regen list against an evolved sweep) are
        # logged but not deleted; the dispatch loop simply will not
        # produce a shard for them.
        deleted = 0
        for spec in scenarios:
            if spec.scenario_id in in_sweep and _force_regen_clear(spec, output_root=output_root):
                deleted += 1
        print(
            f"[wheatley-csi] --regen-list: {len(regen_ids)} ids requested, "
            f"{len(in_sweep)} matched current sweep, {deleted} on-disk "
            f"artifact pairs deleted (the resume scan below will fold "
            f"these into to_dispatch).",
            flush=True,
        )
        if not_in_sweep:
            preview = sorted(not_in_sweep)[:5]
            print(
                f"[wheatley-csi] --regen-list WARNING: {len(not_in_sweep)} "
                f"id(s) not present in the current sweep; first 5: {preview!r}. "
                f"The regen list may be stale against the current "
                f"configs/sweep YAML; regenerate it via "
                f"scripts/infra/build_sprint_9_3_phase_b_regen_list.py.",
                flush=True,
            )

    resumed_summaries: list[dict[str, Any]] = []
    if args.resume:
        to_dispatch: list[ScenarioSpec] = []
        for spec in scenarios:
            summary = _summary_from_existing_artifacts(spec, output_root=output_root)
            if summary is not None:
                resumed_summaries.append(summary)
            else:
                to_dispatch.append(spec)
        print(
            f"[wheatley-csi] --resume: {len(resumed_summaries)} scenarios "
            f"already on disk, {len(to_dispatch)} still to dispatch",
            flush=True,
        )
        scenarios = to_dispatch

    if args.scenario_filter is not None:
        kept = [s for s in scenarios if args.scenario_filter in s.scenario_id]
        skipped = len(scenarios) - len(kept)
        print(
            f"[wheatley-csi] --scenario-filter {args.scenario_filter!r}: "
            f"dispatching {len(kept)}, dropping {skipped} from this run "
            f"(the dropped {'are already covered by --resume' if args.resume else 'will be MISSING from the manifest'})",
            flush=True,
        )
        scenarios = kept

    # Phase 4 Sprint 9.3 Phase B: pre-load preferred-PMI sidecars for
    # every unique multi-rank channel in the materialized sweep. The
    # cache is forwarded to every worker so the four-stage scheduler
    # has its preferred-PMI mapping in-process without per-worker
    # disk I/O or races against concurrent sidecar regeneration.
    preferred_pmi_cache = _build_preferred_pmi_cache(scenarios, configs_root=args.configs_root)
    if preferred_pmi_cache:
        print(
            f"[wheatley-csi] preferred-PMI cache: pre-loaded sidecars for "
            f"{len(preferred_pmi_cache)} multi-rank channel(s): "
            f"{sorted(preferred_pmi_cache)!r}",
            flush=True,
        )

    summaries = _dispatch(
        scenarios,
        sweep_name=args.sweep_name,
        git_hash=git_hash,
        versions=versions,
        output_root=output_root,
        n_jobs=args.n_jobs,
        fail_fast=args.fail_fast,
        preferred_pmi_cache=preferred_pmi_cache,
    )
    summaries = list(summaries) + resumed_summaries

    manifest_path = _write_manifest(
        summaries,
        output_root=output_root,
        sweep_name=args.sweep_name,
        git_hash=git_hash,
        versions=versions,
    )
    print(f"[wheatley-csi] manifest written to {manifest_path}", flush=True)

    failures = [s for s in summaries if s.get("error") is not None]
    if failures and not args.fail_fast:
        for f in failures:
            print(
                f"[wheatley-csi] FAILED {f['scenario_id']}: {f['error']}",
                file=sys.stderr,
                flush=True,
            )

    if args.smoke:
        _smoke_acceptance_gates(summaries, output_root)
        print("[wheatley-csi] smoke acceptance gates passed.", flush=True)

    return 0 if not failures else 1


# Per-worker GPU footprint estimate (MiB). Each joblib worker imports
# Sionna PHY (TF backend) + PyTorch and pre-allocates a CUDA context
# (~300-500 MiB) plus an active tensor working set. Empirically observed
# at 488-954 MiB per worker on the v1 CDL-A 2x4 MIMO regen
# (Sprint 8.3 patch); 1024 MiB is the conservative upper bound that
# protects against the bimodal init/active distribution. Override via
# ``WHEATLEY_PER_WORKER_GPU_MIB`` if running on heavier (e.g. larger
# MIMO geometries) or lighter (CPU-only / SISO-only) workloads.
_DEFAULT_PER_WORKER_GPU_MIB = 1024
# Headroom (MiB) reserved for the parent / dispatcher process itself
# (joblib loky coordinator plus the script's own TF/torch contexts) and
# for any other GPU residents (Jupyter kernels, X server, nvidia-smi).
_DEFAULT_GPU_HEADROOM_MIB = 1024


def _resolve_n_jobs(n_jobs_request: int) -> int:
    """Resolve the requested ``n_jobs`` against host GPU capacity.

    Sprint 8.3 wired CDL-A from 1x1 SISO to 2x4 MIMO + ue_rank=2. After
    the upgrade, every joblib worker holds materially more on the GPU
    than it did during the original v1 sweep. The ``--resume`` dispatch
    that closes the validate_v1 workflow ships a uniformly-heavy CDL-A
    set, so the historical ``n_jobs=-1 == "all logical CPUs"`` default
    no longer fits inside a single 24 GiB device (32 workers x ~750 MiB
    >= 24 GiB; see ``v1_final.log`` 2026-05-07 OOM trace).

    This helper preserves the original semantics for explicit positive
    values (user knows their budget) and ``n_jobs == 1`` (serial-mode
    debug). For ``n_jobs <= 0`` (the historical "use all CPUs" alias),
    it queries CUDA for free memory at startup and clamps to whatever
    the GPU can actually host concurrently, divided by an empirical
    per-worker footprint. Falls back to ``os.cpu_count()`` on hosts
    without a usable CUDA device, matching the prior behavior.

    Two environment overrides exist for operational tuning:

    * ``WHEATLEY_PER_WORKER_GPU_MIB`` -- override the per-worker GPU
      footprint estimate (default 1024 MiB).
    * ``WHEATLEY_GPU_HEADROOM_MIB`` -- override the parent + 3rd-party
      GPU reservation (default 1024 MiB).
    """
    if n_jobs_request == 1:
        return 1
    if n_jobs_request > 1:
        # Honor explicit requests verbatim; users with multi-GPU rigs
        # or smaller MIMO grids may legitimately want a higher count.
        return n_jobs_request

    cpu_cap = os.cpu_count() or 1

    # Pull the budgets up front so a malformed override is loud.
    try:
        per_worker_mib = int(
            os.environ.get("WHEATLEY_PER_WORKER_GPU_MIB", _DEFAULT_PER_WORKER_GPU_MIB)
        )
        headroom_mib = int(os.environ.get("WHEATLEY_GPU_HEADROOM_MIB", _DEFAULT_GPU_HEADROOM_MIB))
    except ValueError:
        # Malformed env override -> fall through to CPU-cap behavior so
        # the sweep still runs; surface the issue on stderr.
        print(
            "[wheatley-csi] WARN: malformed WHEATLEY_PER_WORKER_GPU_MIB / "
            "WHEATLEY_GPU_HEADROOM_MIB; ignoring overrides",
            file=sys.stderr,
        )
        per_worker_mib = _DEFAULT_PER_WORKER_GPU_MIB
        headroom_mib = _DEFAULT_GPU_HEADROOM_MIB

    try:
        import torch

        if not torch.cuda.is_available():
            return cpu_cap
        # mem_get_info() returns (free, total) in *bytes* and reflects
        # the current state of the device, including memory held by
        # other processes (Jupyter kernels, prior leaked workers, etc.).
        # Querying free rather than total is the right move because the
        # OOM trace this fixes shows the GPU shared with several
        # ~954 MiB residents from a previous session.
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        free_mib = int(free_bytes // (1024 * 1024))
    except Exception as exc:  # broad on purpose: torch import / CUDA query
        # No torch, no CUDA driver, or a transient query failure: keep
        # the historical CPU-cap behavior so non-GPU hosts (CI, smoke
        # boxes) and broken drivers do not silently serialize.
        print(
            f"[wheatley-csi] WARN: GPU memory query failed ({exc!r}); "
            f"falling back to cpu_count={cpu_cap}",
            file=sys.stderr,
        )
        return cpu_cap

    budget_mib = max(0, free_mib - headroom_mib)
    gpu_cap = max(1, budget_mib // per_worker_mib)
    resolved = min(cpu_cap, gpu_cap)

    # Always log the resolution so the sweep logs are self-documenting
    # when re-run. Matches the existing ``[wheatley-csi]`` prefix used
    # by the dispatcher's progress lines.
    print(
        f"[wheatley-csi] n_jobs auto-resolved: cpu_cap={cpu_cap} "
        f"gpu_free={free_mib} MiB headroom={headroom_mib} MiB "
        f"per_worker={per_worker_mib} MiB -> n_jobs={resolved}",
        file=sys.stderr,
    )
    return resolved


def _dispatch(
    scenarios: list[ScenarioSpec],
    *,
    sweep_name: str,
    git_hash: str,
    versions: dict[str, str],
    output_root: Path,
    n_jobs: int,
    fail_fast: bool,
    preferred_pmi_cache: dict[str, dict[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Run every scenario through the joblib pool and gather summaries.

    Falls back to a serial loop when joblib is unavailable or when
    ``n_jobs == 1`` so the script is debuggable in single-process
    mode without changing the call site.

    Sprint 9.3 Phase B
    ------------------
    ``preferred_pmi_cache`` is forwarded through every dispatch
    branch (serial, joblib-import-fallback, joblib parallel) and
    ultimately consumed by :func:`_execute_scenario` /
    :func:`_execute_multiue_scenario` to activate the four-stage
    scheduler on multi-rank channels.
    """
    # Allow a hard override for tests that need a serial run regardless
    # of the runtime environment.
    if os.environ.get("WHEATLEY_FORCE_SERIAL") == "1":
        n_jobs = 1

    # Resolve "-1 = all CPUs" against the GPU's actual free-memory
    # budget. Sprint 8.3's CDL-A 2x4 MIMO upgrade pushed the per-worker
    # footprint past the point where 32 workers fit in a single 24 GiB
    # device; see ``_resolve_n_jobs`` for the rationale and overrides.
    n_jobs = _resolve_n_jobs(n_jobs)

    if n_jobs == 1:
        return [
            _run_one_scenario(
                spec,
                sweep_name=sweep_name,
                git_hash=git_hash,
                versions=versions,
                output_root=output_root,
                preferred_pmi_cache=preferred_pmi_cache,
            )
            for spec in scenarios
        ]

    try:
        from joblib import Parallel, delayed
    except ImportError:
        # joblib missing -> degrade to serial. Production environments
        # ship joblib (it's in requirements.txt); this branch is only
        # hit in test fixtures that intentionally strip dependencies.
        return [
            _run_one_scenario(
                spec,
                sweep_name=sweep_name,
                git_hash=git_hash,
                versions=versions,
                output_root=output_root,
                preferred_pmi_cache=preferred_pmi_cache,
            )
            for spec in scenarios
        ]

    backend = "loky"
    results = Parallel(n_jobs=n_jobs, backend=backend)(
        delayed(_run_one_scenario)(
            spec,
            sweep_name=sweep_name,
            git_hash=git_hash,
            versions=versions,
            output_root=output_root,
            preferred_pmi_cache=preferred_pmi_cache,
        )
        for spec in scenarios
    )

    if fail_fast:
        for r in results:
            if r.get("error") is not None:
                raise RuntimeError(
                    f"scenario {r['scenario_id']!r} failed in fail-fast mode: {r['error']}"
                )
    return list(results)


if __name__ == "__main__":
    raise SystemExit(main())
