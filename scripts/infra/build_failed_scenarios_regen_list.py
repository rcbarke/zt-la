"""Build a regen list from ``[wheatley-csi] FAILED`` lines in a run log.

Why this script exists
----------------------
``scripts/01_generate_wheatley_csi.py`` aggregates per-scenario errors
under joblib's ``loky`` backend and emits one
``[wheatley-csi] FAILED <scenario_id>: <ExcType>: <message>`` line per
failure at the end of a run. When a partial run fails for an operational
reason (Dr.Jit GPU-memory cache exhaustion, a transient worker timeout,
a one-off CUDA OOM under heavy RT path solving, etc.), the standard
salvage workflow is:

1. Parse the FAILED lines out of the run log.
2. Emit a regen list of just those scenario_ids.
3. Re-dispatch them with ``--regen-list`` + ``--resume`` and a smaller
   ``--n-jobs`` (or with the relevant ``WHEATLEY_*_GPU_MIB`` overrides)
   so the same shards re-run inside the GPU's working-set budget.

The ``--regen-list`` flag deletes the existing ``.h5`` and
``.provenance.json`` for every listed ``scenario_id`` before
re-dispatching it. ``--resume`` then folds the 13{,}443 - N already-
green shards back into the new manifest with their existing SHA-256
hashes, so the only scenarios that actually re-execute are the N in
this regen list. Byte-stability of the surviving shards is preserved.

The 7 OLLA-delta-up-fix failures
--------------------------------
The 2026-05-25 OLLA ``delta_up`` regen tripped on 7 scenarios that all
share one signature:

    tierA__ch_urban_canyon_multiue__atk_over_report__strength_db_*__\\
        bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__\\
        nues_4__alloc_pf

with strength_db in {9.0, 15.0, 16.0, 18.0, 19.0, 20.0, 21.0}. Twelve
``jit_flush_malloc_cache(): Dr.Jit exhausted the available memory``
warnings preceded a loky worker crash, after which the 7 affected
scenarios surfaced as ``dr.while_loop(): encountered an exception``.

Root cause is Dr.Jit's per-process JIT compilation cache growing past
its budget when 14 workers concurrently hold a rank-1 4-vehicle
urban-canyon RT scene plus the heavy over-report tail. The fix is
dispatch-side: rerun the 7 with a smaller ``--n-jobs`` (the README's
default recommendation for the urban-canyon block is 4-6 workers) or
with ``WHEATLEY_PER_WORKER_GPU_MIB=2048`` so the GPU-aware clamp in
``_resolve_n_jobs`` halves the concurrency.

How to use the output
---------------------
Drive this script with the run log copied into a file::

    python3 scripts/infra/build_failed_scenarios_regen_list.py \\
        --log /tmp/wheatley_csi_run.log \\
        --output scripts/infra/failed_scenarios_regen_list.json

Or with the failure lines on stdin::

    grep '^\\[wheatley-csi\\] FAILED' /tmp/wheatley_csi_run.log | \\
        python3 scripts/infra/build_failed_scenarios_regen_list.py \\
            --log - \\
            --output scripts/infra/failed_scenarios_regen_list.json

Then rerun the dataset generator with reduced concurrency::

    python3 scripts/01_generate_wheatley_csi.py \\
        --regen-list scripts/infra/failed_scenarios_regen_list.json \\
        --resume \\
        --n-jobs 4

The ``--n-jobs 4`` value is what the README recommends for the
urban-canyon block; pass a different value if the failure signature
suggests a different bottleneck. For the OLLA-delta-up-fix salvage
specifically, ``--n-jobs 4`` is sufficient -- only 7 scenarios run
and the GPU has ample room.

Output format
-------------
JSON with the following top-level keys (sorted, trailing newline)::

    name:           "failed_scenarios" (override via --name)
    description:    one-line summary citing the source log
    sweep_name:     source sweep (typically "v1")
    filter:         dict with {"source": "wheatley_csi_run_log"}
    n_scenarios:    len(scenario_ids)
    scenario_ids:   sorted list of scenario_id strings

Validation
----------
The script materializes the sweep (via ``harness.sweep``) so it can
confirm every parsed scenario_id is a real entry in the current sweep
manifest. Unknown scenario_ids fail loudly rather than being silently
dropped, because a typo in a manually edited log file would otherwise
produce an apparently-successful but empty regen list.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# -- src/ on path so the script runs without ``pip install -e .`` -----------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from harness.sweep import load_sweep_yaml, materialize_sweep

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT_PATH: Path = _REPO_ROOT / "scripts" / "infra" / "failed_scenarios_regen_list.json"

#: Regex matching the per-scenario failure lines emitted by
#: scripts/01_generate_wheatley_csi.py. The scenario_id is the first
#: token after ``FAILED`` and before the trailing ``: <ExcType>:`` tail.
#: scenario_ids use ASCII [A-Za-z0-9_], so the character class is tight.
_FAILED_LINE_RE = re.compile(
    r"^\[wheatley-csi\]\s+FAILED\s+(?P<sid>[A-Za-z0-9_]+)\s*:\s*(?P<tail>.*)$"
)


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------


def parse_failed_scenario_ids(log_text: str) -> list[tuple[str, str]]:
    """Extract ``(scenario_id, exception_tail)`` pairs from a run log.

    Returns a list of tuples in source order. Duplicate scenario_ids
    are preserved here (the caller deduplicates after validation) so
    a log with repeated failure lines surfaces the duplication in the
    diagnostic output before it gets collapsed.

    Parameters
    ----------
    log_text
        Multi-line string. Lines that do not match the failure regex
        are ignored.

    Returns
    -------
    list[tuple[str, str]]
        ``[(scenario_id, exception_tail), ...]``. Empty list when no
        failure lines are present.
    """
    pairs: list[tuple[str, str]] = []
    for line in log_text.splitlines():
        match = _FAILED_LINE_RE.match(line)
        if match is None:
            continue
        sid = match.group("sid").strip()
        tail = match.group("tail").strip()
        pairs.append((sid, tail))
    return pairs


def read_log(log_path: Path) -> str:
    """Read a log file, or stdin when ``log_path`` is ``Path("-")``."""
    if str(log_path) == "-":
        return sys.stdin.read()
    return log_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_regen_list(
    *,
    log_path: Path,
    sweep_config_path: Path,
    configs_root: Path,
    name: str,
    description: str | None,
) -> dict[str, Any]:
    """Parse the log, validate scenario_ids against the sweep, return payload.

    Parameters
    ----------
    log_path
        Path to the run log (or ``Path("-")`` for stdin).
    sweep_config_path
        Path to the sweep YAML (typically ``configs/sweep/v1.yaml``).
    configs_root
        Path to the ``configs/`` directory.
    name
        Top-level ``name`` field for the JSON payload.
    description
        Optional one-line description. Default is auto-generated from
        the parsed failure count and log basename.

    Returns
    -------
    dict
        Top-level keys: ``name``, ``description``, ``sweep_name``,
        ``filter``, ``n_scenarios``, ``scenario_ids``. The
        ``scenario_ids`` list is sorted lexicographically for
        deterministic on-disk byte-equality.

    Raises
    ------
    ValueError
        When the log contains zero failure lines, or when any parsed
        scenario_id is not a current member of the sweep manifest.
    """
    log_text = read_log(log_path)
    parsed = parse_failed_scenario_ids(log_text)
    if not parsed:
        raise ValueError(
            f"no '[wheatley-csi] FAILED ...' lines found in {log_path}; "
            "either the run completed successfully (nothing to rerun) or "
            "the log was truncated / filtered before the per-scenario "
            "failure tally was emitted by 01_generate_wheatley_csi.py."
        )

    sid_to_tail: dict[str, str] = {}
    duplicate_log_entries: list[str] = []
    for sid, tail in parsed:
        if sid in sid_to_tail:
            duplicate_log_entries.append(sid)
        else:
            sid_to_tail[sid] = tail

    # Materialize the current sweep so we can validate the parsed
    # scenario_ids against the manifest. A typo in a hand-edited log
    # file should fail loudly here rather than silently dropping the
    # bogus id and producing an empty (or short) regen list.
    sweep_cfg = load_sweep_yaml(sweep_config_path)
    sweep_name = str(sweep_cfg.get("name", sweep_config_path.stem))
    scenarios = materialize_sweep(sweep_cfg, configs_root=configs_root)
    valid_ids = {s.scenario_id for s in scenarios}

    unknown = sorted(set(sid_to_tail) - valid_ids)
    if unknown:
        sample = unknown[:5]
        raise ValueError(
            f"{len(unknown)} parsed scenario_id(s) from {log_path} are not "
            f"present in sweep {sweep_name!r}; this usually means the log "
            f"was produced against a different sweep version or contains a "
            f"typo. First few: {sample}. Either correct the log or pass a "
            f"different --sweep-config matching when the log was emitted."
        )

    scenario_ids = sorted(sid_to_tail)

    if description is None:
        description = (
            f"Rerun list for {len(scenario_ids)} scenario(s) that failed "
            f"during a previous 01_generate_wheatley_csi.py run "
            f"(source log: {log_path}). The --regen-list flag deletes "
            f"each listed .h5 + .provenance.json and re-dispatches it; "
            f"pair with --resume so the rest of the manifest is folded "
            f"in unchanged. If the failure cause was Dr.Jit GPU-memory "
            f"cache exhaustion or worker OOM, drop --n-jobs to 4-6 (or "
            f"raise WHEATLEY_PER_WORKER_GPU_MIB) before re-running."
        )

    return {
        "name": name,
        "description": description,
        "sweep_name": sweep_name,
        "filter": {
            "source": "wheatley_csi_run_log",
            "log_path": str(log_path),
            "duplicate_log_entries": sorted(set(duplicate_log_entries)),
        },
        "n_scenarios": len(scenario_ids),
        "scenario_ids": scenario_ids,
    }


def dump_regen_list(payload: dict[str, Any], output_path: Path) -> None:
    """Write the regen list to disk with byte-stable formatting.

    Sorted keys, 2-space indent, trailing newline -- same conventions
    as the manifest writer in scripts/01_generate_wheatley_csi.py and
    the sibling regen-list builders in scripts/infra/ so the output
    survives the same diff-discipline.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a regen list from '[wheatley-csi] FAILED <scenario_id>' "
            "lines in a 01_generate_wheatley_csi.py run log. Use to "
            "salvage transient operational failures (Dr.Jit cache "
            "exhaustion, worker OOM, etc.) without re-running the whole "
            "sweep."
        ),
    )
    parser.add_argument(
        "--log",
        type=Path,
        required=True,
        help=(
            "Path to the run log file, or '-' to read from stdin. The "
            "log must contain at least one '[wheatley-csi] FAILED ...' "
            "line; non-matching lines are ignored."
        ),
    )
    parser.add_argument(
        "--sweep-config",
        type=Path,
        default=_REPO_ROOT / "configs" / "sweep" / "v1.yaml",
        help="Sweep YAML to validate against. Default: configs/sweep/v1.yaml.",
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=_REPO_ROOT / "configs",
        help="Path to the configs/ directory. Default: <repo>/configs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=("Output path. Default: scripts/infra/failed_scenarios_regen_list.json."),
    )
    parser.add_argument(
        "--name",
        type=str,
        default="failed_scenarios",
        help=(
            "Top-level 'name' field in the JSON output. Set this to "
            "something descriptive if the same operator builds multiple "
            "rerun lists in a single salvage cycle (e.g. "
            "'olla_delta_up_fix_drjit_oom_salvage')."
        ),
    )
    parser.add_argument(
        "--description",
        type=str,
        default=None,
        help=(
            "Optional one-line description for the JSON 'description' "
            "field. Default is auto-generated from the failure count "
            "and log path."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        payload = build_regen_list(
            log_path=args.log,
            sweep_config_path=args.sweep_config,
            configs_root=args.configs_root,
            name=args.name,
            description=args.description,
        )
    except ValueError as exc:
        print(f"[failed-scenarios-regen-list] ERROR: {exc}", file=sys.stderr)
        return 2

    dump_regen_list(payload, args.output)
    print(
        f"[failed-scenarios-regen-list] wrote {payload['n_scenarios']} "
        f"scenario_ids to {args.output}"
    )
    dupes = payload["filter"]["duplicate_log_entries"]
    if dupes:
        print(
            f"[failed-scenarios-regen-list] NOTE: {len(dupes)} scenario_id(s) "
            f"appeared more than once in the log "
            f"(deduplicated in the output): {dupes[:5]}"
        )
    print(
        "[failed-scenarios-regen-list] next step: rerun with "
        "'python3 scripts/01_generate_wheatley_csi.py "
        f"--regen-list {args.output} --resume --n-jobs 4'"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
