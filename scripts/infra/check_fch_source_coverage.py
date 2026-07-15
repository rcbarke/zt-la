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

Gate-1 full-release mode (Sprint R3.1)
--------------------------------------
``--full-release`` switches the checker from the Gate-0 smoke
semantics above to the Gate-1 whole-manifest semantics of
DEFENSE_PEER_REVIEW.md Sprint R3.1. The per-shard reads are
vectorized (raw h5py column reads; no per-record dataclass
materialization) so the full 28,695-shard v1.5 release is tractable
on the host. The mode strengthens the smoke contract in three ways:

A. **Exact-sentinel channels.** Every ``analytic``-family shard must
   carry the exact sentinel block on every record (all six fields,
   ``sinr_deep_fade_p10_db == 0.0`` included -- the analytic
   surrogate has no CFR, so its p10 is the synthesized-absent
   sentinel). Every shard of an exact-sentinel PHY channel
   (default: ``awgn``) must carry the five flat-channel sentinels
   exactly and ``sinr_deep_fade_p10_db`` within ``--awgn-p10-atol-db``
   of ``sinr_true_db`` on every record (the R0.2 accumulation-order
   ulp is ~1e-6 dB; the default 1e-3 dB tolerance is deliberately
   tight).

B. **Per-RT-channel non-sentinel, two axes.** EVERY ``rt``-family
   channel present in the manifest must be non-sentinel on BOTH:

   * the selectivity axis: ``sinr_selectivity_std_db > 0`` on at
     least one record of at least one shard, and
   * the deep-fade axis: ``|sinr_deep_fade_p10_db - sinr_true_db| >
     --deep-fade-min-dev-db`` on at least one record that ALSO shows
     measured dispersion (``sinr_selectivity_std_db > 0`` on the same
     record) of at least one shard. A genuinely computed FLAT block
     has ``p10 == x_t`` (up to the ulp); measurable deviation on a
     dispersive record proves sub-scalar tail depth. The per-record
     conjunction is load-bearing: the sentinel block ships
     ``p10 == 0.0`` (the synthesized-absent value), which trivially
     deviates from any realistic ``x_t``, so a deviation-only
     predicate would let an all-sentinel shard fire the axis.
     ``n_deep_fade_subcarriers`` is deliberately NOT the deep-fade
     predicate: the R0.2 physics finding pins the urban-canyon
     1.92 MHz grid's maximum fade depth at ~1.2 dB, structurally
     below the 10 dB deep-fade threshold, so the count is expected
     to be zero on every v1.5 urban-canyon shard and would make the
     gate structurally red.

   This is the per-cell RT regression net a small-N smoke shard can
   miss (Gate 1's stated purpose).

C. **Doc-named RT channel roll call.** The Sprint R3.1 gate text
   names ``cdl_a_rt``, ``urban_canyon_multiue``, and
   ``urban_canyon_multiue_mimo``. ``cdl_a_rt`` is registered but
   contributes zero scenarios to the v1 sweep (reserved for SRK-RT
   integration; see ``regenerate_dataset.sh``), so an absent
   doc-named RT channel is surfaced as a loud WARNING for
   adjudication rather than a hard failure. ``--require-rt-channels``
   escalates any named channel's absence to a failure.

The mode also refuses LFS pointer stubs per shard (Gate 1's "zero
LFS pointer stubs" clause) and reports a PARTIAL banner whenever
``--limit`` truncates the scan, so a partial run can never
masquerade as a Gate-1 verdict.

Usage
-----
    python scripts/infra/check_fch_source_coverage.py \\
        --manifest dataset/wheatley_csi/manifests/gate0_fch_smoke/manifest.json

    python scripts/infra/check_fch_source_coverage.py \\
        --manifest dataset/wheatley_csi/manifests/v1/manifest.json \\
        --full-release

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import argparse
import json
import re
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

from harness.schema import FCH_FIELDS, FCH_SENTINELS, load_trace_hdf5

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

#: The deep-fade axis field for the Gate-1 per-RT-channel check. The
#: predicate is DEVIATION FROM ``sinr_true_db`` (a computed flat block
#: has p10 == x_t up to the ~1e-6 dB accumulation-order ulp), never
#: the ``n_deep_fade_subcarriers`` count -- the R0.2 physics finding
#: (diagnose_rt_fch_fade_depth.py) pins the urban-canyon grid's
#: maximum fade depth at ~1.2 dB, structurally below the 10 dB count
#: threshold, so the count is expected to be zero on every v1.5
#: urban-canyon shard.
_DEEP_FADE_FIELD: str = "sinr_deep_fade_p10_db"

#: RT channels named in DEFENSE_PEER_REVIEW.md Sprint R3.1 Gate 1.
#: Absence from the manifest is a loud WARNING (cdl_a_rt contributes
#: zero scenarios to the v1 sweep by design); presence obliges the
#: two-axis non-sentinel check like every other RT channel.
_DOC_NAMED_RT_CHANNELS: tuple[str, ...] = (
    "cdl_a_rt",
    "urban_canyon_multiue",
    "urban_canyon_multiue_mimo",
)

#: PHY channels expected to carry the exact flat-channel sentinel
#: block on every record of every shard (Gate-1 clause "AWGN/analytic
#: are exact sentinels"). Overridable via --exact-sentinel-channels.
_DEFAULT_EXACT_SENTINEL_CHANNELS: tuple[str, ...] = ("awgn",)

#: Default |p10 - sinr_true_db| tolerance (dB) for the AWGN
#: exact-sentinel check. The compute-seam ulp is ~1e-6 dB
#: (test_sionna_models_fch.py asserts atol=1e-5 at the seam); 1e-3 dB
#: keeps the disk-level gate tight while immune to storage rounding.
_DEFAULT_AWGN_P10_ATOL_DB: float = 1e-3

#: Default minimum |p10 - sinr_true_db| deviation (dB) for the RT
#: deep-fade axis to count as non-sentinel. Urban-canyon selectivity
#: yields O(0.1-1 dB) p10-below-mean gaps, orders of magnitude above
#: this floor; the floor only rejects flat-block ulp noise.
_DEFAULT_DEEP_FADE_MIN_DEV_DB: float = 1e-3

#: git-lfs pointer stub signature (src/attacks/impact/replay.py
#: idiom). Gate 1 demands zero pointer stubs across the release.
_LFS_POINTER_HEADER_RE = re.compile(rb"^version\s+https://git-lfs\.github\.com/spec/")

#: The five Block 10 fields whose exact-sentinel expectation is an
#: exact value comparison. ``sinr_deep_fade_p10_db`` is excluded: on
#: an analytic shard it must equal the 0.0 synthesized-absent
#: sentinel exactly, but on a computed AWGN block it equals the mean
#: effective SINR (see FCH_SENTINELS docstring), so the p10 check is
#: family-dependent and handled separately.
_EXACT_SENTINEL_FIELDS: tuple[str, ...] = tuple(
    name for name in FCH_FIELDS if name != _DEEP_FADE_FIELD
)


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
# Gate-1 full-release mode (Sprint R3.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShardFchFullReport:
    """Per-shard verdict under the Gate-1 full-release semantics.

    Attributes
    ----------
    scenario_id, channel, source_family
        As :class:`ShardFchReport`.
    passed
        ``True`` iff every per-shard check passed (existence, not an
        LFS pointer stub, schema version, physical Block 10 presence,
        finiteness, provenance label, exact-sentinel conformance
        where required).
    selectivity_non_sentinel
        ``True`` iff ``sinr_selectivity_std_db > 0`` on >= 1 record.
    deep_fade_non_sentinel
        ``True`` iff ``|sinr_deep_fade_p10_db - sinr_true_db|``
        exceeds the deep-fade deviation floor on >= 1 record.
    failures
        Human-readable failure messages; empty iff ``passed``.
    """

    scenario_id: str
    channel: str
    source_family: str
    passed: bool
    selectivity_non_sentinel: bool
    deep_fade_non_sentinel: bool
    failures: tuple[str, ...] = ()


@dataclass
class FullReleaseReport:
    """Whole-manifest verdict under the Gate-1 full-release semantics."""

    passed: bool
    shard_reports: list[ShardFchFullReport] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    families_seen: tuple[str, ...] = ()
    rt_channels_seen: tuple[str, ...] = ()
    n_checked: int = 0
    partial: bool = False


def _is_lfs_pointer_stub(path: Path) -> bool:
    """``True`` iff the file's head matches the git-lfs pointer spec."""
    try:
        with path.open("rb") as fh:
            head = fh.read(120)
    except OSError:
        return False
    return _LFS_POINTER_HEADER_RE.match(head) is not None


def _read_shard_columns_raw(
    shard_path: Path,
) -> tuple[dict[str, np.ndarray], np.ndarray | None, str, dict[str, Any], list[str]]:
    """Vectorized raw column read for the full-release path.

    Returns ``(fch_columns, sinr_true_db, schema_version,
    run_metadata, missing_fch_names)``. Only physically present
    Block 10 datasets appear in ``fch_columns`` -- reader-level
    sentinel synthesis (``load_trace_hdf5``) is deliberately
    bypassed so a pre-1.5 shard can never pass on synthesized
    columns, exactly as the smoke path's raw-presence check.
    """
    import h5py

    with h5py.File(shard_path, "r") as f:
        missing = [name for name in FCH_FIELDS if name not in f]
        cols: dict[str, np.ndarray] = {
            name: np.asarray(f[name][()], dtype=np.float64)
            for name in FCH_FIELDS
            if name not in missing
        }
        sinr_true: np.ndarray | None = None
        if "sinr_true_db" in f:
            sinr_true = np.asarray(f["sinr_true_db"][()], dtype=np.float64)
        schema_version = str(f.attrs.get("schema_version", "unknown"))
        run_metadata = json.loads(str(f.attrs.get("run_metadata", "{}")))
    return cols, sinr_true, schema_version, run_metadata, missing


def check_shard_fch_full_release(
    entry: dict[str, Any],
    *,
    manifest_dir: Path,
    source_family: str,
    exact_sentinel_channels: tuple[str, ...],
    awgn_p10_atol_db: float,
    deep_fade_min_dev_db: float,
) -> ShardFchFullReport:
    """Run the Gate-1 per-shard checks on one manifest entry (vectorized)."""
    scenario_id = str(entry.get("scenario_id", "<missing scenario_id>"))
    channel = str(entry.get("scenario_tuple", {}).get("channel", "<missing channel>"))
    failures: list[str] = []
    selectivity_non_sentinel = False
    deep_fade_non_sentinel = False

    def _fail_report() -> ShardFchFullReport:
        return ShardFchFullReport(
            scenario_id=scenario_id,
            channel=channel,
            source_family=source_family,
            passed=False,
            selectivity_non_sentinel=selectivity_non_sentinel,
            deep_fade_non_sentinel=deep_fade_non_sentinel,
            failures=tuple(failures),
        )

    shard_path = _resolve_shard_path(entry, manifest_dir=manifest_dir)
    if not shard_path.is_file():
        failures.append(f"shard missing on disk: {shard_path}")
        return _fail_report()

    if _is_lfs_pointer_stub(shard_path):
        failures.append(
            f"shard is a git-lfs pointer stub (Gate 1 demands zero stubs); "
            f"run 'git lfs pull' or regenerate: {shard_path}"
        )
        return _fail_report()

    try:
        cols, sinr_true, schema_version, run_metadata, missing = _read_shard_columns_raw(shard_path)
    except OSError as exc:
        failures.append(f"h5py cannot open shard ({exc}): {shard_path}")
        return _fail_report()

    if missing:
        failures.append(
            f"FCH dataset(s) physically absent from HDF5 (writer never "
            f"stamped Block 10; reader synthesis does not count): {missing}"
        )

    if schema_version != _EXPECTED_SCHEMA_VERSION:
        failures.append(
            f"schema_version is {schema_version!r}, expected "
            f"{_EXPECTED_SCHEMA_VERSION!r} (shard generated pre-R0.1?)"
        )

    n_records = min((arr.shape[0] for arr in cols.values()), default=0)
    if not cols or n_records == 0:
        failures.append("shard contains zero records")
        return _fail_report()

    for name, arr in cols.items():
        if not np.all(np.isfinite(arr)):
            bad_idx = int(np.flatnonzero(~np.isfinite(arr))[0])
            failures.append(f"non-finite f_ch value(s) in {name} (first at row {bad_idx})")

    expected_label = EXPECTED_FCH_SOURCE_BY_FAMILY[source_family]
    actual_label = run_metadata.get("fch_source")
    if actual_label != expected_label:
        failures.append(
            f"run_metadata fch_source is {actual_label!r}, expected "
            f"{expected_label!r} for source_family={source_family!r} "
            f"(R0.3 provenance contract)"
        )

    # -- Axis flags (informational on non-RT; load-bearing on RT) ------
    # Deep-fade axis is a PER-RECORD CONJUNCTION with the selectivity
    # axis: |p10 - x_t| > tol counts only on a record that also shows
    # measured dispersion (selectivity > 0). The sentinel block ships
    # p10 == 0.0 (the synthesized-absent value), which trivially
    # deviates from any realistic x_t -- without the conjunction, an
    # all-sentinel shard would falsely fire the deep-fade axis.
    if _NON_SENTINEL_FIELD in cols and bool(np.any(cols[_NON_SENTINEL_FIELD] > 0.0)):
        selectivity_non_sentinel = True
    if (
        _NON_SENTINEL_FIELD in cols
        and _DEEP_FADE_FIELD in cols
        and sinr_true is not None
        and sinr_true.shape == cols[_DEEP_FADE_FIELD].shape
        and bool(
            np.any(
                (cols[_NON_SENTINEL_FIELD] > 0.0)
                & (np.abs(cols[_DEEP_FADE_FIELD] - sinr_true) > deep_fade_min_dev_db)
            )
        )
    ):
        deep_fade_non_sentinel = True

    # -- Exact-sentinel conformance (Gate-1 clause A) -------------------
    is_analytic = source_family == "analytic"
    is_exact_sentinel_phy = source_family == "phy" and channel in exact_sentinel_channels
    if (is_analytic or is_exact_sentinel_phy) and not missing:
        for name in _EXACT_SENTINEL_FIELDS:
            sentinel = float(FCH_SENTINELS[name])
            arr = cols[name]
            if not np.all(arr == sentinel):
                bad_idx = int(np.flatnonzero(arr != sentinel)[0])
                failures.append(
                    f"exact-sentinel violation: {name} != {sentinel} at row "
                    f"{bad_idx} (value {float(arr[bad_idx])!r}) on "
                    f"{'analytic' if is_analytic else 'flat-PHY'} channel "
                    f"{channel!r}"
                )
        p10 = cols[_DEEP_FADE_FIELD]
        if is_analytic:
            p10_sentinel = float(FCH_SENTINELS[_DEEP_FADE_FIELD])
            if not np.all(p10 == p10_sentinel):
                bad_idx = int(np.flatnonzero(p10 != p10_sentinel)[0])
                failures.append(
                    f"exact-sentinel violation: {_DEEP_FADE_FIELD} != "
                    f"{p10_sentinel} at row {bad_idx} (value "
                    f"{float(p10[bad_idx])!r}) on analytic channel {channel!r}"
                )
        elif sinr_true is None:
            failures.append(
                "sinr_true_db dataset absent; cannot verify the AWGN "
                f"p10-equals-x_t identity on channel {channel!r}"
            )
        elif sinr_true.shape != p10.shape:
            failures.append(
                f"sinr_true_db shape {sinr_true.shape} != "
                f"{_DEEP_FADE_FIELD} shape {p10.shape} on channel {channel!r}"
            )
        else:
            dev = np.abs(p10 - sinr_true)
            if not np.all(dev <= awgn_p10_atol_db):
                bad_idx = int(np.flatnonzero(dev > awgn_p10_atol_db)[0])
                failures.append(
                    f"AWGN p10 deviates from sinr_true_db by "
                    f"{float(dev[bad_idx]):.6f} dB at row {bad_idx} "
                    f"(> atol {awgn_p10_atol_db} dB) on channel {channel!r}"
                )

    return ShardFchFullReport(
        scenario_id=scenario_id,
        channel=channel,
        source_family=source_family,
        passed=not failures,
        selectivity_non_sentinel=selectivity_non_sentinel,
        deep_fade_non_sentinel=deep_fade_non_sentinel,
        failures=tuple(failures),
    )


def check_fch_full_release(
    manifest: dict[str, Any],
    *,
    manifest_dir: Path,
    configs_root: Path,
    exact_sentinel_channels: tuple[str, ...] = _DEFAULT_EXACT_SENTINEL_CHANNELS,
    awgn_p10_atol_db: float = _DEFAULT_AWGN_P10_ATOL_DB,
    deep_fade_min_dev_db: float = _DEFAULT_DEEP_FADE_MIN_DEV_DB,
    require_rt_channels: tuple[str, ...] = (),
    limit: int = 0,
    progress_every: int = 0,
) -> FullReleaseReport:
    """Run the Gate-1 full-release f_ch coverage check over a manifest.

    Parameters
    ----------
    manifest, manifest_dir, configs_root
        As :func:`check_fch_source_coverage`.
    exact_sentinel_channels
        PHY channels whose shards must carry the exact flat-channel
        sentinel block (Gate-1 clause A). Default: ``("awgn",)``.
    awgn_p10_atol_db
        |p10 - sinr_true_db| tolerance on exact-sentinel PHY shards.
    deep_fade_min_dev_db
        Minimum |p10 - sinr_true_db| deviation for the RT deep-fade
        axis to count as non-sentinel (Gate-1 clause B).
    require_rt_channels
        RT channels whose ABSENCE from the manifest is escalated
        from a WARNING to a failure. Default: none (the doc-named
        roll call stays a warning; see module docstring).
    limit
        When > 0, check only the first ``limit`` non-errored entries
        and mark the report PARTIAL. Smoke/testing convenience only;
        a partial run is never a Gate-1 verdict.
    progress_every
        When > 0, print a progress line every N shards.
    """
    report = FullReleaseReport(passed=True)

    entries = [e for e in manifest["scenarios"] if e.get("error") is None]
    errored = [e for e in manifest["scenarios"] if e.get("error") is not None]
    if errored:
        report.failures.append(
            f"{len(errored)} manifest entr(y/ies) carry a generation error "
            f"(first: {errored[0].get('scenario_id')!r}: "
            f"{errored[0].get('error')!r}); Gate 1 requires a clean "
            "28,695-shard release"
        )
    if not entries:
        report.failures.append("manifest contains zero non-errored scenarios")
        report.passed = False
        return report

    if limit > 0 and len(entries) > limit:
        entries = entries[:limit]
        report.partial = True

    families_seen: set[str] = set()
    rt_channels_seen: set[str] = set()
    rt_selectivity_ok: dict[str, bool] = {}
    rt_deep_fade_ok: dict[str, bool] = {}
    family_cache: dict[str, str] = {}
    n_failing = 0

    for i, entry in enumerate(entries):
        channel = str(entry.get("scenario_tuple", {}).get("channel", ""))
        if channel not in family_cache:
            family_cache[channel] = resolve_source_family(channel, configs_root=configs_root)
        family = family_cache[channel]
        families_seen.add(family)

        shard_report = check_shard_fch_full_release(
            entry,
            manifest_dir=manifest_dir,
            source_family=family,
            exact_sentinel_channels=exact_sentinel_channels,
            awgn_p10_atol_db=awgn_p10_atol_db,
            deep_fade_min_dev_db=deep_fade_min_dev_db,
        )

        if family == "rt":
            rt_channels_seen.add(channel)
            rt_selectivity_ok.setdefault(channel, False)
            rt_deep_fade_ok.setdefault(channel, False)
            if shard_report.passed:
                if shard_report.selectivity_non_sentinel:
                    rt_selectivity_ok[channel] = True
                if shard_report.deep_fade_non_sentinel:
                    rt_deep_fade_ok[channel] = True

        if not shard_report.passed:
            n_failing += 1
            # Retain failing shard reports only: on a 28,695-shard
            # release, materializing every passing report is pure
            # memory pressure with no diagnostic value.
            report.shard_reports.append(shard_report)
            report.failures.append(
                f"[{shard_report.source_family}] {shard_report.scenario_id} "
                f"({shard_report.channel}): " + "; ".join(shard_report.failures)
            )

        if progress_every > 0 and (i + 1) % progress_every == 0:
            print(
                f"[check_fch_source_coverage] ... {i + 1}/{len(entries)} "
                f"shards checked ({n_failing} failing so far)"
            )

    report.families_seen = tuple(sorted(families_seen))
    report.rt_channels_seen = tuple(sorted(rt_channels_seen))
    report.n_checked = len(entries)

    # Invariant: RT coverage must be present at all.
    if "rt" not in report.families_seen:
        report.failures.append(
            "no rt-family scenario in the manifest -- Gate 1 must not go green on PHY-only coverage"
        )

    # Invariant (clause B): EVERY RT channel present is non-sentinel
    # on BOTH the selectivity and deep-fade axes.
    for channel in sorted(rt_channels_seen):
        if not rt_selectivity_ok.get(channel, False):
            report.failures.append(
                f"RT channel {channel!r}: NO passing shard is non-sentinel "
                f"on the selectivity axis ({_NON_SENTINEL_FIELD} > 0) -- "
                "the scalar-typed RT-cache regression has recurred on this "
                "channel, or its RT wiring was dropped"
            )
        if not rt_deep_fade_ok.get(channel, False):
            report.failures.append(
                f"RT channel {channel!r}: NO passing shard is non-sentinel "
                f"on the deep-fade axis (|{_DEEP_FADE_FIELD} - sinr_true_db|"
                f" > {deep_fade_min_dev_db} dB) -- the p10 telemetry is "
                "flat on every shard of this channel"
            )

    # Clause C: doc-named RT channel roll call.
    for channel in _DOC_NAMED_RT_CHANNELS:
        if channel not in rt_channels_seen:
            msg = (
                f"doc-named RT channel {channel!r} (DEFENSE_PEER_REVIEW.md "
                "Sprint R3.1 Gate 1) is absent from the manifest"
            )
            if channel in require_rt_channels:
                report.failures.append(msg + " -- escalated by --require-rt-channels")
            else:
                report.warnings.append(
                    msg + "; cdl_a_rt contributes zero scenarios to the v1 "
                    "sweep by design (reserved for SRK-RT integration) -- "
                    "adjudicate, do not silently re-pin"
                )

    report.passed = not report.failures and n_failing == 0
    return report


def _print_full_release_report(report: FullReleaseReport) -> None:
    tag = "[check_fch_source_coverage]"
    if report.partial:
        print(f"{tag} ############################################################")
        print(f"{tag} # PARTIAL RUN (--limit): {report.n_checked} shard(s) only. #")
        print(f"{tag} # This verdict is NOT a Gate-1 verdict.                    #")
        print(f"{tag} ############################################################")
    for msg in report.warnings:
        print(f"{tag} WARNING: {msg}")
    if report.passed:
        print(
            f"{tag} FULL-RELEASE PASS -- {report.n_checked} shard(s) checked; "
            f"families {list(report.families_seen)}; every RT channel "
            f"{list(report.rt_channels_seen)} non-sentinel on the "
            "selectivity AND deep-fade axes; exact-sentinel channels "
            "conform; zero LFS pointer stubs"
        )
    else:
        print(f"{tag} FULL-RELEASE FAIL ({report.n_checked} shard(s) checked):")
        for msg in report.failures:
            print(f"  - {msg}")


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
    parser.add_argument(
        "--full-release",
        action="store_true",
        help=(
            "Gate-1 (Sprint R3.1) semantics: vectorized whole-manifest "
            "scan; exact sentinels on AWGN/analytic; EVERY RT channel "
            "non-sentinel on the selectivity AND deep-fade axes; zero "
            "LFS pointer stubs."
        ),
    )
    parser.add_argument(
        "--exact-sentinel-channels",
        type=str,
        default=",".join(_DEFAULT_EXACT_SENTINEL_CHANNELS),
        help=(
            "Comma-separated PHY channels expected to carry the exact "
            "flat-channel sentinel block (full-release mode only). "
            "Default: awgn"
        ),
    )
    parser.add_argument(
        "--awgn-p10-atol-db",
        type=float,
        default=_DEFAULT_AWGN_P10_ATOL_DB,
        help=(
            "|p10 - sinr_true_db| tolerance (dB) on exact-sentinel PHY "
            f"shards (full-release mode only). Default: "
            f"{_DEFAULT_AWGN_P10_ATOL_DB}"
        ),
    )
    parser.add_argument(
        "--deep-fade-min-dev-db",
        type=float,
        default=_DEFAULT_DEEP_FADE_MIN_DEV_DB,
        help=(
            "Minimum |p10 - sinr_true_db| deviation (dB) for the RT "
            "deep-fade axis to count as non-sentinel (full-release mode "
            f"only). Default: {_DEFAULT_DEEP_FADE_MIN_DEV_DB}"
        ),
    )
    parser.add_argument(
        "--require-rt-channels",
        type=str,
        default="",
        help=(
            "Comma-separated RT channels whose absence from the manifest "
            "is a FAILURE rather than a warning (full-release mode only)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "Check only the first N non-errored entries and print a "
            "PARTIAL banner (full-release mode only; never a Gate-1 "
            "verdict). Default: 0 (all)."
        ),
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help=(
            "Print a progress line every N shards (full-release mode "
            "only). 0 disables. Default: 1000."
        ),
    )
    ns = parser.parse_args(argv)

    try:
        manifest = load_manifest(ns.manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[check_fch_source_coverage] FATAL: cannot load manifest: {exc}")
        return 2

    if ns.full_release:
        exact_channels = tuple(
            c.strip() for c in ns.exact_sentinel_channels.split(",") if c.strip()
        )
        required_rt = tuple(c.strip() for c in ns.require_rt_channels.split(",") if c.strip())
        full_report = check_fch_full_release(
            manifest,
            manifest_dir=ns.manifest.parent,
            configs_root=ns.configs_root,
            exact_sentinel_channels=exact_channels,
            awgn_p10_atol_db=float(ns.awgn_p10_atol_db),
            deep_fade_min_dev_db=float(ns.deep_fade_min_dev_db),
            require_rt_channels=required_rt,
            limit=int(ns.limit),
            progress_every=int(ns.progress_every),
        )
        _print_full_release_report(full_report)
        return 0 if full_report.passed else 1

    report = check_fch_source_coverage(
        manifest,
        manifest_dir=ns.manifest.parent,
        configs_root=ns.configs_root,
    )
    _print_report(report)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
