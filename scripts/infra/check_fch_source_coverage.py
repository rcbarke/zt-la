"""Revision Sprint R0.4 -- f_ch source-family coverage check (Gate 0).

Asserts, for a generated smoke set, that **every** ``source_family``
present in the manifest (``phy`` and ``rt``, plus ``analytic`` if
present) emits the six Block 10 ``f_ch`` columns, and that at least
one **RT** channel's block is **non-sentinel** (``sinr_selectivity_
std_db > 0`` on at least one record). This is the fail-loud inverse
of the R0.2 AWGN exact-sentinel gate: where that gate proves a flat
channel yields exactly the sentinel block, this gate proves a
frequency-selective RT channel does NOT -- guarding the exact
regression where the scalar-typed RT cache (or a PHY-only wiring
patch) silently ships empty telemetry on every urban-canyon shard.

Why raw-HDF5 presence, not reader presence
------------------------------------------
:func:`harness.schema.load_trace_hdf5` synthesizes the FCH sentinel
columns for any pre-1.5 shard (the additive-only 1.4-byte-identity
contract). A checker that only inspected the loaded records would
therefore pass on a shard whose writer never stamped Block 10 at
all. This checker opens each shard with h5py directly and requires
the six datasets to be **physically present on disk** before it
consults the loaded values, so synthesized sentinels can never
masquerade as generated coverage.

Checks per non-errored manifest entry
-------------------------------------
1. The shard file exists on disk.
2. ``schema_version == "1.5"``.
3. All six :data:`harness.schema.FCH_FIELDS` datasets are physically
   present in the HDF5 file (not reader-synthesized).
4. Every FCH value is finite on every record.
5. ``run_metadata["fch_source"]`` carries the provenance label the
   R0.3 generator stamps for that family: ``"sionna_truth"`` for
   ``phy``/``rt``, ``"analytic_sentinel"`` for ``analytic``.

Checks over the whole manifest
------------------------------
6. Every ``source_family`` that appears in the manifest has at least
   one passing shard (and no failing shard).
7. The ``rt`` family is PRESENT -- a smoke set without an RT shard
   fails loud, because Gate 0 must not go green on PHY-only coverage
   (DEFENSE_PEER_REVIEW.md Sprint R0.4).
8. At least one RT shard carries a non-sentinel block
   (``sinr_selectivity_std_db > 0`` on >= 1 record).

Source-family resolution
------------------------
The manifest does not carry ``source_family`` directly; each
scenario's channel name resolves through
``configs/channels/<channel>.yaml`` exactly as the generator's
``_build_sinr_source`` dispatch does (missing key defaults to
``"analytic"``, mirroring ``scripts/01_generate_wheatley_csi.py``).

Exit codes (matching ``check_dataset.py``)
------------------------------------------
* ``0`` -- all checks passed
* ``1`` -- at least one check failed (each failure is printed)
* ``2`` -- the manifest could not be loaded

Usage
-----
    python scripts/infra/check_fch_source_coverage.py \\
        --manifest dataset/wheatley_csi/manifests/gate0_fch_smoke/manifest.json

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# -- src/ on path so the script runs without ``pip install -e .`` -----------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from harness.schema import FCH_FIELDS, load_trace_hdf5

# Manifest format the generator's ``_write_manifest`` emits. Kept in
# lockstep with ``check_dataset.py``; a bump there requires a bump here.
_EXPECTED_MANIFEST_FORMAT_VERSION: str = "v1"

#: The schema version whose writer stamps Block 10. Anything older on
#: a "generated smoke set" means the generation ran pre-R0.1 code.
_EXPECTED_SCHEMA_VERSION: str = "1.5"

#: source_family -> expected ``fch_source`` provenance label. This is
#: the R0.3 ``_FCH_SOURCE_BY_FAMILY`` contract restated at the gate:
#: the Sionna PHY/RT CFR reductions are the oracle-mediated channel
#: ground truth ("sionna_truth"); the analytic surrogate family has
#: no CFR and must be labelled distinctly so its sentinel block can
#: never be mistaken for a measured one. Foresight's ``cusense_dmrs``
#: will be a labelled sibling later -- never overwrite these.
EXPECTED_FCH_SOURCE_BY_FAMILY: dict[str, str] = {
    "phy": "sionna_truth",
    "rt": "sionna_truth",
    "analytic": "analytic_sentinel",
}

#: The non-sentinel predicate keys on selectivity ONLY. Per the
#: FCH_SENTINELS docstring (harness.schema), ``sinr_deep_fade_p10_db``
#: equals the mean SINR on a genuinely computed flat block and is
#: therefore useless for sentinel detection; a flat channel has
#: exactly zero per-subcarrier dispersion, so strictly positive
#: selectivity is the unambiguous "this block was measured on a
#: frequency-selective channel" signal.
_NON_SENTINEL_FIELD: str = "sinr_selectivity_std_db"


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShardFchReport:
    """Per-shard f_ch coverage verdict.

    Attributes
    ----------
    scenario_id
        Manifest scenario identifier.
    channel
        Channel name from the scenario tuple.
    source_family
        Family resolved from the channel YAML.
    passed
        ``True`` iff every per-shard check (existence, schema
        version, raw dataset presence, finiteness, provenance label)
        passed.
    non_sentinel
        ``True`` iff at least one record has
        ``sinr_selectivity_std_db > 0`` (only meaningful when
        ``passed``).
    failures
        Human-readable failure messages; empty iff ``passed``.
    """

    scenario_id: str
    channel: str
    source_family: str
    passed: bool
    non_sentinel: bool
    failures: tuple[str, ...] = ()


@dataclass
class CoverageReport:
    """Whole-manifest f_ch coverage verdict.

    Attributes
    ----------
    passed
        ``True`` iff every shard passed AND every manifest-level
        invariant (family coverage, RT presence, RT non-sentinel)
        held.
    shard_reports
        One :class:`ShardFchReport` per non-errored manifest entry.
    failures
        Manifest-level failure messages (per-shard failures live on
        the shard reports; they also force ``passed = False`` here).
    families_seen
        Sorted source families present in the manifest.
    """

    passed: bool
    shard_reports: list[ShardFchReport] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    families_seen: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Manifest + channel-YAML plumbing
# ---------------------------------------------------------------------------


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and validate a Wheatley-CSI manifest (check_dataset semantics).

    Raises
    ------
    ValueError
        If the manifest's format version differs from ``v1`` or a
        required top-level key is missing.
    """
    text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(text)
    fmt = manifest.get("manifest_format_version")
    if fmt != _EXPECTED_MANIFEST_FORMAT_VERSION:
        raise ValueError(
            f"manifest format version mismatch: expected "
            f"{_EXPECTED_MANIFEST_FORMAT_VERSION!r}, got {fmt!r}"
        )
    for key in ("schema_version", "sweep_name", "git_commit", "n_scenarios", "scenarios"):
        if key not in manifest:
            raise ValueError(f"manifest missing required top-level key: {key!r}")
    return manifest


def resolve_source_family(channel_name: str, *, configs_root: Path) -> str:
    """Resolve a channel's ``source_family`` from its YAML.

    Mirrors the generator's dispatch: reads
    ``configs/channels/<channel_name>.yaml`` and defaults a missing
    ``source_family`` key to ``"analytic"``. Fails loud on a missing
    YAML or an unknown family value rather than guessing, exactly as
    ``_build_sinr_source`` / ``_resolve_fch_source`` do.
    """
    import yaml

    yaml_path = configs_root / "channels" / f"{channel_name}.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"resolve_source_family: channel YAML not found at {yaml_path}; "
            f"cannot resolve source_family for channel {channel_name!r}"
        )
    with yaml_path.open("r", encoding="utf-8") as fh:
        cfg = dict(yaml.safe_load(fh) or {})
    family = str(cfg.get("source_family", "analytic")).lower()
    if family not in EXPECTED_FCH_SOURCE_BY_FAMILY:
        raise ValueError(
            f"resolve_source_family: unknown source_family={family!r} in "
            f"{yaml_path}; expected one of "
            f"{sorted(EXPECTED_FCH_SOURCE_BY_FAMILY)}"
        )
    return family


def _resolve_shard_path(entry: dict[str, Any], *, manifest_dir: Path) -> Path:
    """Resolve a manifest entry's shard path (gate-(f) idiom)."""
    shard_path = Path(entry["shard_path"])
    if not shard_path.is_absolute():
        shard_path = manifest_dir / shard_path.name
    return shard_path


def _raw_fch_datasets_present(shard_path: Path) -> list[str]:
    """Return the FCH field names PHYSICALLY MISSING from the HDF5.

    This is the load-bearing distinction from a reader-level check:
    ``load_trace_hdf5`` synthesizes sentinels for absent Block 10
    datasets, so only a raw h5py key inspection can prove the writer
    actually stamped the columns.
    """
    import h5py

    with h5py.File(shard_path, "r") as f:
        return [name for name in FCH_FIELDS if name not in f]


# ---------------------------------------------------------------------------
# Per-shard check
# ---------------------------------------------------------------------------


def check_shard_fch(
    entry: dict[str, Any],
    *,
    manifest_dir: Path,
    source_family: str,
) -> ShardFchReport:
    """Run the five per-shard f_ch checks on one manifest entry."""
    scenario_id = str(entry.get("scenario_id", "<missing scenario_id>"))
    channel = str(entry.get("scenario_tuple", {}).get("channel", "<missing channel>"))
    failures: list[str] = []
    non_sentinel = False

    shard_path = _resolve_shard_path(entry, manifest_dir=manifest_dir)
    if not shard_path.is_file():
        failures.append(f"shard missing on disk: {shard_path}")
        return ShardFchReport(
            scenario_id=scenario_id,
            channel=channel,
            source_family=source_family,
            passed=False,
            non_sentinel=False,
            failures=tuple(failures),
        )

    # Check 3 FIRST (raw presence) so a pre-1.5 shard cannot pass on
    # reader-synthesized sentinel columns.
    missing = _raw_fch_datasets_present(shard_path)
    if missing:
        failures.append(
            f"FCH dataset(s) physically absent from HDF5 (writer never "
            f"stamped Block 10; reader synthesis does not count): {missing}"
        )

    records, meta = load_trace_hdf5(shard_path)

    schema_version = str(meta.get("schema_version", "unknown"))
    if schema_version != _EXPECTED_SCHEMA_VERSION:
        failures.append(
            f"schema_version is {schema_version!r}, expected "
            f"{_EXPECTED_SCHEMA_VERSION!r} (shard generated pre-R0.1?)"
        )

    if not records:
        failures.append("shard contains zero records")

    for r in records:
        row_bad = [name for name in FCH_FIELDS if not np.isfinite(float(getattr(r, name)))]
        if row_bad:
            failures.append(
                f"non-finite f_ch value(s) at slot_idx={int(r.slot_idx)} "
                f"ue_id={int(r.ue_id)}: {row_bad}"
            )
            break  # one fail-loud example is enough; do not spam
        if float(getattr(r, _NON_SENTINEL_FIELD)) > 0.0:
            non_sentinel = True

    expected_label = EXPECTED_FCH_SOURCE_BY_FAMILY[source_family]
    actual_label = meta.get("run_metadata", {}).get("fch_source")
    if actual_label != expected_label:
        failures.append(
            f"run_metadata fch_source is {actual_label!r}, expected "
            f"{expected_label!r} for source_family={source_family!r} "
            f"(R0.3 provenance contract)"
        )

    return ShardFchReport(
        scenario_id=scenario_id,
        channel=channel,
        source_family=source_family,
        passed=not failures,
        non_sentinel=non_sentinel,
        failures=tuple(failures),
    )


# ---------------------------------------------------------------------------
# Whole-manifest check
# ---------------------------------------------------------------------------


def check_fch_source_coverage(
    manifest: dict[str, Any],
    *,
    manifest_dir: Path,
    configs_root: Path,
    require_rt: bool = True,
) -> CoverageReport:
    """Run the full Gate-0 f_ch coverage check over a manifest.

    Parameters
    ----------
    manifest
        Parsed manifest dict (see :func:`load_manifest`).
    manifest_dir
        Directory containing the manifest, for relative shard paths.
    configs_root
        The ``configs/`` root used to resolve channel YAMLs.
    require_rt
        When ``True`` (the Gate-0 default), a manifest with no
        ``rt``-family scenario fails loud -- the gate must not go
        green on PHY-only coverage. Exposed as a parameter only so
        unit tests can exercise both branches; the CLI never
        disables it.
    """
    report = CoverageReport(passed=True)

    entries = [e for e in manifest["scenarios"] if e.get("error") is None]
    errored = [e for e in manifest["scenarios"] if e.get("error") is not None]
    if errored:
        report.failures.append(
            f"{len(errored)} manifest entr(y/ies) carry a generation error "
            f"(first: {errored[0].get('scenario_id')!r}: "
            f"{errored[0].get('error')!r}); a Gate-0 smoke set must "
            "generate cleanly"
        )
    if not entries:
        report.failures.append("manifest contains zero non-errored scenarios")
        report.passed = False
        return report

    families_seen: set[str] = set()
    rt_non_sentinel_seen = False

    for entry in entries:
        channel = str(entry.get("scenario_tuple", {}).get("channel", ""))
        family = resolve_source_family(channel, configs_root=configs_root)
        families_seen.add(family)
        shard_report = check_shard_fch(entry, manifest_dir=manifest_dir, source_family=family)
        report.shard_reports.append(shard_report)
        if family == "rt" and shard_report.passed and shard_report.non_sentinel:
            rt_non_sentinel_seen = True

    report.families_seen = tuple(sorted(families_seen))

    failing = [s for s in report.shard_reports if not s.passed]
    for s in failing:
        report.failures.append(
            f"[{s.source_family}] {s.scenario_id} ({s.channel}): " + "; ".join(s.failures)
        )

    # Invariant 6: every family present emits f_ch on every shard.
    for family in report.families_seen:
        family_shards = [s for s in report.shard_reports if s.source_family == family]
        if not any(s.passed for s in family_shards):
            report.failures.append(
                f"source_family {family!r} has NO passing shard -- the family does not emit f_ch"
            )

    # Invariant 7: RT coverage must be present at all.
    if require_rt and "rt" not in report.families_seen:
        report.failures.append(
            "no rt-family scenario in the manifest -- Gate 0 must not go "
            "green on PHY-only coverage (add an RT channel, e.g. cdl_a_rt, "
            "to the smoke sweep)"
        )

    # Invariant 8: at least one RT shard is non-sentinel.
    if require_rt and "rt" in report.families_seen and not rt_non_sentinel_seen:
        report.failures.append(
            f"every RT shard's block is sentinel-only "
            f"({_NON_SENTINEL_FIELD} == 0.0 on all records) -- the "
            "scalar-typed RT-cache regression Sprint R0.2/R0.3 guard "
            "against has recurred, or the RT wiring was dropped"
        )

    report.passed = not report.failures and not failing
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_report(report: CoverageReport) -> None:
    tag = "[check_fch_source_coverage]"
    for s in report.shard_reports:
        verdict = "PASS" if s.passed else "FAIL"
        sentinel = "non-sentinel" if s.non_sentinel else "sentinel-only"
        print(
            f"{tag} shard {verdict}: {s.scenario_id} "
            f"(channel={s.channel}, family={s.source_family}, {sentinel})"
        )
    if report.passed:
        print(
            f"{tag} PASS -- families {list(report.families_seen)} all emit "
            f"f_ch; >=1 RT shard non-sentinel; "
            f"{len(report.shard_reports)} shard(s) checked"
        )
    else:
        print(f"{tag} FAIL:")
        for msg in report.failures:
            print(f"  - {msg}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Gate-0 f_ch source-family coverage check: every source_family "
            "in the manifest emits Block 10, and >= 1 RT channel is "
            "non-sentinel."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to the smoke-set manifest.json",
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=_REPO_ROOT / "configs",
        help="Path to the configs/ directory. Default: <repo>/configs",
    )
    ns = parser.parse_args(argv)

    try:
        manifest = load_manifest(ns.manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[check_fch_source_coverage] FATAL: cannot load manifest: {exc}")
        return 2

    report = check_fch_source_coverage(
        manifest,
        manifest_dir=ns.manifest.parent,
        configs_root=ns.configs_root,
    )
    _print_report(report)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
