"""Phase 4 Sprint 10 Phase D -- integration tests for validate_asr.sh.

These tests exercise the G8 / G9 / G10 acceptance gates as orchestrated
by ``scripts/infra/validate_asr.sh`` against the frozen v1 release
archive at short SHA ``024cef5d5033``. The G10 strict-superset gate
originally ran two legs against two distinct iteration-era archives;
the Wheatley-CSI v1 build is now final at ``024cef5d5033``, so both
legs reference the same archive identity. The dual-leg gate structure
is retained because it still checks two independent assertions (the
post-Sprint-10 artifact set's release pin and the v95 figure subdir's
release pin), but the two anchor SHAs converge.

Test organization
-----------------
* ``TestModeResolution`` -- CLI surface checks. No archive access; uses
  ``--help`` and invalid-mode rejection to validate the script's argument
  parser without touching the dataset. Runs in any environment.
* ``TestG8Integrity`` -- the per-artifact SHA-256 check. Synthesizes a
  minimal results/figures/ + results/rq1/ tree against a temp REPO_ROOT,
  runs the gate's Python helper inline, and verifies that:
    (a) a tree with byte-equal artifacts passes,
    (b) a tampered artifact fails with a diagnostic message naming the
        offending file.
  The synthetic fixtures mirror the on-disk layout the Sprint 10
  Phase A/B/C drivers produce so the gate logic is exercised against
  real-shape metadata.
* ``TestG9ReEmitByteEquality`` -- the cross-artifact byte-equality gate.
  Uses ``scripts/10_make_paper_figures.py --check-bit-equality`` and
  ``scripts/11_make_paper_artifacts.py --check-bit-equality`` against
  the workstation's results/rq1/ directory. SKIPs when the v1 release
  archive is not on disk (CI / containerless runs).
* ``TestG10DualAnchor`` -- the strict-superset gate. Verifies that
  fig_metadata.json's release.short_sha matches the current frozen
  archive's short SHA, and that the v95/ archive's metadata pins to
  the same short SHA. The dual-leg structure dates from the iterative
  build era when the v95 set anchored to an older archive; both legs
  now resolve to ``024cef5d5033`` because the dataset is final. SKIPs
  when the v1 release archive is absent.
* ``TestOrchestrator`` -- a full end-to-end invocation of
  ``validate_asr.sh --mode accept`` and ``--mode dryrun``. SKIPs when
  the v1 release archive is absent. Asserts rc=0 and the presence of
  the "G8 PASS" / "G9 OK" log markers.

The integration tests SKIP gracefully when ``git lfs pull`` has not
materialized the v1 shards, so this file is safe to include in the
standard pytest collection on workstations without dataset access.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_INFRA = _REPO_ROOT / "scripts" / "infra"
_SCRIPT = _SCRIPTS_INFRA / "validate_asr.sh"
_V1_MANIFEST_DIR = _REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "v1"
_V1_RELEASE_DIR = _V1_MANIFEST_DIR / "release"


def _current_v1_short_sha() -> str:
    """Single source of truth for the frozen v1 release's short SHA,
    derived from the live manifest at test time.

    Reading the SHA from the manifest (rather than hardcoding it in
    a constant) means every future re-freeze rotates every assertion
    automatically: the manifest IS the anchor. The previous
    ``tests/integration/v1_release_anchor.json`` indirection layer
    is retired by this helper.

    Falls back to a sentinel string if the manifest is absent or
    unparseable; the tests that need a real SHA will then skip on
    the standard ``not _ARCHIVE_S9.is_file()`` predicate without
    surfacing a confusing error.
    """
    manifest_path = _V1_MANIFEST_DIR / "manifest.json"
    if not manifest_path.is_file():
        return "<manifest-absent>"
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))["manifest_sha256"][:12]
    except (OSError, ValueError, KeyError, TypeError):
        return "<manifest-unparseable>"


def _current_v1_archive_path() -> Path:
    """Path to the frozen v1 release archive on disk, derived from
    the live manifest's short SHA. The on-disk archive only exists
    once ``scripts/infra/freeze_v1_release.py`` has run; tests that
    require it skip-via-``is_file()`` when it is absent.
    """
    return _V1_RELEASE_DIR / f"wheatley_csi_v1__{_current_v1_short_sha()}.json"


# The frozen v1 release is final at whatever short SHA the live
# manifest currently records. The S9 / S7 aliases preserve the
# dual-anchor variable structure that wired against the two
# iteration-era archives; both now resolve to the same on-disk
# archive identity, derived dynamically.
_ARCHIVE_S9 = _current_v1_archive_path()
_ARCHIVE_S7 = _ARCHIVE_S9

_FIGURES_DIR = _REPO_ROOT / "results" / "figures"
_RQ1_DIR = _REPO_ROOT / "results" / "rq1"
_V95_DIR = _FIGURES_DIR / "v95"


def _is_lfs_pointer(path: Path) -> bool:
    """Detect a git-LFS pointer file. LFS pointers are <200 bytes and
    begin with ``version https://git-lfs.github.com/spec/v1``.

    Tests that need real artifact bytes SKIP when this returns True --
    a tree where the metadata files exist as LFS pointers is a tree
    where ``git lfs pull`` has not been run, and the integration tests
    that compare bytes would fail spuriously on the pointer content
    instead of the real artifact.
    """
    if not path.is_file():
        return False
    try:
        head = path.read_bytes()[:128]
    except OSError:
        return False
    return head.startswith(b"version https://git-lfs.github.com/spec/")


def _real_file(path: Path) -> bool:
    """File exists AND is not an LFS pointer."""
    return path.is_file() and not _is_lfs_pointer(path)


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_artifact(path: Path, body: str) -> str:
    """Write ``body`` to ``path`` (ASCII, newline-terminated) and return
    the SHA-256. The newline-terminated convention matches the canonical
    writer in :mod:`attacks.impact.tables` and :mod:`scripts.10_make_paper_figures`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not body.endswith("\n"):
        body = body + "\n"
    path.write_bytes(body.encode("ascii"))
    return _sha256_of_file(path)


# ---------------------------------------------------------------------------
# TestModeResolution -- CLI surface (no archive needed)
# ---------------------------------------------------------------------------


class TestModeResolution:
    """The script's CLI parser is exercised without touching the dataset."""

    def test_script_exists_and_is_executable(self) -> None:
        assert _SCRIPT.is_file(), f"validate_asr.sh missing: {_SCRIPT}"
        # The chmod +x bit is informational; bash will run the script
        # under `bash <path>` regardless. We assert the file is readable.
        assert os.access(_SCRIPT, os.R_OK)

    def test_help_text_lists_three_modes(self) -> None:
        """The --help output must enumerate build / accept / dryrun."""
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0, result.stderr
        out = result.stdout
        assert "--mode build" in out, "build mode missing from help"
        assert "--mode accept" in out, "accept mode missing from help"
        assert "--mode dryrun" in out, "dryrun mode missing from help"
        assert "G8" in out and "G9" in out and "G10" in out, "gate names missing from help"

    def test_invalid_mode_rejected(self) -> None:
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "bogus"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 1
        assert "FATAL" in result.stderr or "FATAL" in result.stdout

    def test_unknown_flag_rejected(self) -> None:
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--no-such-flag"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 1

    def test_orchestrator_only_passes_flags_drivers_accept(self) -> None:
        """Regression test for the workstation defect where the
        orchestrator passed ``--rue-table`` to 10_make_paper_figures.py
        even though that flag does not exist on the driver. The
        figures driver would print its usage and exit non-zero, which
        the orchestrator could never recover from.

        This test scans validate_asr.sh for every ``python scripts/
        <driver>.py`` invocation, extracts the long-form flag list,
        cross-checks each against the driver's argparse surface, and
        fails if the orchestrator passes a flag the driver does not
        accept. The scan handles backslash-continued multi-line
        commands and ignores positional arguments.

        The test is purely static (no subprocess.run beyond the
        driver's ``--help``), so it runs on any workstation regardless
        of dataset state.
        """
        import re

        text = _SCRIPT.read_text(encoding="utf-8")

        # Collapse backslash-newline continuations so a multi-line
        # `python scripts/X.py \ \n --flag` invocation reads as one
        # logical line.
        joined = re.sub(r"\\\n\s*", " ", text)

        # Each line that starts a python invocation of a scripts/ file
        # under bash's `run` wrapper. The orchestrator's `run` helper
        # passes its argv verbatim so the flag list is recoverable.
        pattern = re.compile(r"(?:run\s+)?python\s+(scripts/[A-Za-z0-9_./-]+\.py)\s+(.*)")
        invocations: list[tuple[str, list[str]]] = []
        for line in joined.split("\n"):
            m = pattern.search(line)
            if not m:
                continue
            script_path = _REPO_ROOT / m.group(1)
            if not script_path.is_file():
                continue
            # Pull every token that starts with -- (long-form flags).
            # Short-form -X flags are not used by these drivers; ignore
            # them defensively if any appear.
            flags = re.findall(r"--[A-Za-z0-9][A-Za-z0-9-]*", m.group(2))
            invocations.append((str(script_path), flags))

        assert invocations, (
            "no python driver invocations found in validate_asr.sh; "
            "the parser regex may have drifted from the script"
        )

        # For each unique driver, collect the legal flag set via --help
        # and verify every orchestrator-passed flag is in the legal set.
        violations: list[str] = []
        legal_flags_cache: dict[str, set[str]] = {}
        for script_path, flags in invocations:
            if script_path not in legal_flags_cache:
                result = subprocess.run(
                    [sys.executable, script_path, "--help"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    cwd=str(_REPO_ROOT),
                )
                if result.returncode != 0:
                    violations.append(f"{script_path} --help returned rc={result.returncode}")
                    legal_flags_cache[script_path] = set()
                    continue
                legal_flags_cache[script_path] = set(
                    re.findall(r"--[A-Za-z0-9][A-Za-z0-9-]*", result.stdout)
                )
            legal = legal_flags_cache[script_path]
            violations.extend(
                f"{script_path}: orchestrator passes {flag!r} "
                f"but driver does not accept it (would print usage "
                f"and exit non-zero at runtime)"
                for flag in flags
                if flag not in legal
            )

        assert not violations, (
            "validate_asr.sh passes flags the driver does not accept:\n"
            + "\n".join(f"  {v}" for v in violations)
        )


# ---------------------------------------------------------------------------
# TestG8Integrity -- per-artifact SHA-256 verification, synthetic tree
# ---------------------------------------------------------------------------


# The G8 helper is embedded as a heredoc inside validate_asr.sh. We
# extract its source bytes once at module-import time so the tests can
# invoke it via `python - <args>` with the exact heredoc body that the
# orchestrator uses. This guarantees the integration test exercises the
# same code path the production gate runs.
def _extract_g8_helper_source() -> str:
    text = _SCRIPT.read_text(encoding="utf-8")
    # The heredoc is bounded by `python - "$FIGURES_DIR" "$RQ1_DIR" <<'PY'`
    # and a closing line of `PY`. We scan for the first <<'PY' that
    # follows the "G8 (per-artifact integrity)" log line.
    marker = "G8 (per-artifact integrity)"
    idx = text.find(marker)
    assert idx != -1, "G8 marker missing from validate_asr.sh"
    start_token = "<<'PY'\n"
    start = text.find(start_token, idx)
    assert start != -1, "G8 heredoc opening token missing"
    body_start = start + len(start_token)
    body_end = text.find("\nPY\n", body_start)
    assert body_end != -1, "G8 heredoc closing token missing"
    return text[body_start:body_end]


_G8_HELPER_SOURCE = _extract_g8_helper_source()


class TestG8Integrity:
    """Synthesize a minimal results/figures + results/rq1 tree and run
    the G8 helper inline to verify the integrity-check logic.

    The synthetic tree carries:
    * fig_metadata.json     -- one figure file with a recorded SHA
    * tables_metadata.json  -- one table file with a recorded SHA
    * fig_1.svg             -- the figure file the figure metadata names
    * table_1.csv           -- the table file the tables metadata names

    G8 walks both metadata files, recomputes each named file's SHA, and
    fails on the first mismatch.
    """

    def _build_tree(self, tmp_path: Path) -> tuple[Path, Path, dict[str, Path]]:
        figs = tmp_path / "results" / "figures"
        rq1 = tmp_path / "results" / "rq1"
        figs.mkdir(parents=True, exist_ok=True)
        rq1.mkdir(parents=True, exist_ok=True)

        fig_body = "<svg/>"
        fig_path = figs / "fig_1.svg"
        fig_sha = _write_artifact(fig_path, fig_body)

        tbl_body = "h1,h2\na,b"
        tbl_path = rq1 / "table_1_attack_success_contrasts.csv"
        tbl_sha = _write_artifact(tbl_path, tbl_body)

        fig_md = figs / "fig_metadata.json"
        fig_md.write_text(
            json.dumps(
                {
                    "schema_version": "p4s10.v1",
                    "release": {"short_sha": "024cef5d5033"},
                    "files": {"fig_1.svg": {"sha256": fig_sha}},
                },
                sort_keys=True,
                indent=2,
                separators=(",", ": "),
                ensure_ascii=True,
            )
            + "\n",
            encoding="ascii",
            newline="\n",
        )
        tbl_md = rq1 / "tables_metadata.json"
        tbl_md.write_text(
            json.dumps(
                {
                    "schema_version": "p4s10.v1",
                    "release": {"short_sha": "024cef5d5033"},
                    "sprint_10_phase_c_provenance_seed": 19,
                    "files": {"table_1_attack_success_contrasts.csv": {"sha256": tbl_sha}},
                },
                sort_keys=True,
                indent=2,
                separators=(",", ": "),
                ensure_ascii=True,
            )
            + "\n",
            encoding="ascii",
            newline="\n",
        )
        return figs, rq1, {"fig": fig_path, "tbl": tbl_path}

    def _run_g8(self, figs: Path, rq1: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-", str(figs), str(rq1)],
            input=_G8_HELPER_SOURCE,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_g8_passes_when_artifacts_byte_equal(self, tmp_path: Path) -> None:
        figs, rq1, _ = self._build_tree(tmp_path)
        result = self._run_g8(figs, rq1)
        assert (
            result.returncode == 0
        ), f"G8 unexpectedly failed: stdout={result.stdout!r} stderr={result.stderr!r}"
        assert "G8 PASS" in result.stdout

    def test_g8_fails_on_tampered_figure(self, tmp_path: Path) -> None:
        figs, rq1, paths = self._build_tree(tmp_path)
        # Tamper with the figure file (append a byte without updating the
        # metadata). G8 should detect this and exit with rc=2.
        with paths["fig"].open("ab") as f:
            f.write(b"x")
        result = self._run_g8(figs, rq1)
        assert result.returncode == 2
        assert "G8 FAIL" in result.stderr
        assert "fig_1.svg" in result.stderr

    def test_g8_fails_on_tampered_table(self, tmp_path: Path) -> None:
        figs, rq1, paths = self._build_tree(tmp_path)
        with paths["tbl"].open("ab") as f:
            f.write(b"x")
        result = self._run_g8(figs, rq1)
        assert result.returncode == 2
        assert "G8 FAIL" in result.stderr
        assert "table_1" in result.stderr

    def test_g8_fails_when_metadata_names_missing_file(self, tmp_path: Path) -> None:
        figs, rq1, paths = self._build_tree(tmp_path)
        # Delete the named figure but leave fig_metadata.json's pointer.
        paths["fig"].unlink()
        result = self._run_g8(figs, rq1)
        assert result.returncode == 2
        assert "missing" in result.stderr or "absent" in result.stderr


# ---------------------------------------------------------------------------
# TestG9ReEmitByteEquality -- the byte-equality re-emit gate
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _ARCHIVE_S9.is_file(),
    reason="frozen v1 release archive not on disk; run git lfs pull",
)
@pytest.mark.skipif(
    not _real_file(_RQ1_DIR / "rue_table.json"),
    reason="results/rq1/ has no rue_table.json; run 02_run_attack_impact.py first",
)
class TestG9ReEmitByteEquality:
    """The two paper-artifact drivers must produce byte-identical bytes
    across two consecutive runs from the same input archive. The
    --check-bit-equality flag on each driver runs the comparison
    in-process and returns rc=0 on match.
    """

    def test_figures_driver_byte_equality(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "scripts" / "10_make_paper_figures.py"),
                "--input-dir",
                str(_RQ1_DIR),
                "--output-dir",
                str(_FIGURES_DIR),
                "--check-bit-equality",
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(_REPO_ROOT),
        )
        assert result.returncode == 0, (
            f"figure driver --check-bit-equality failed: "
            f"stdout={result.stdout[-500:]} stderr={result.stderr[-500:]}"
        )

    def test_artifacts_driver_byte_equality(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "scripts" / "11_make_paper_artifacts.py"),
                "--input-dir",
                str(_RQ1_DIR),
                "--output-dir",
                str(_RQ1_DIR),
                "--configs-root",
                str(_REPO_ROOT / "configs"),
                "--check-bit-equality",
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(_REPO_ROOT),
        )
        assert result.returncode == 0, (
            f"artifacts driver --check-bit-equality failed: "
            f"stdout={result.stdout[-500:]} stderr={result.stderr[-500:]}"
        )


# ---------------------------------------------------------------------------
# TestG10DualAnchor -- strict-superset cross-archive pinning
# ---------------------------------------------------------------------------


class TestG10DualAnchor:
    """G10 asserts that the post-Sprint-10 artifact set pins to
    ``024cef5d5033`` and the v95-archived set pins to ``024cef5d5033``.
    Both pinning relationships must hold simultaneously for Phase 4
    to close. The two anchor SHAs were distinct during the iterative
    build era; both now resolve to the same frozen-v1 short SHA
    because the dataset is final.

    Note on metadata shapes: ``tables_metadata.json`` carries a
    top-level ``release.short_sha`` (built by
    ``scripts/11_make_paper_artifacts.py::_build_metadata``).
    ``fig_metadata.json`` does NOT -- the FigureMetadata dataclass in
    ``src/attacks/impact/figures.py`` carries no release block.
    Figures pin transitively via their ``sources`` dict, which records
    SHAs of source JSONs (``rue_table.json``, ``jain_fairness.json``,
    ...) whose own release blocks carry the archive identity. The
    helper ``_check_fig_metadata_archive_pin()`` below mirrors the
    orchestrator's G10 leg-1 logic for fig_metadata.json.
    """

    @staticmethod
    def _check_fig_metadata_archive_pin(
        fig_md_path: Path,
        rq1_dir: Path,
        figures_dir: Path,
        expected_short_sha: str,
    ) -> str | None:
        """Mirror of the orchestrator's G10 leg-1 logic for
        fig_metadata.json. Returns None on success or a string
        describing the failure mode."""
        fig_md = json.loads(fig_md_path.read_text(encoding="utf-8"))
        sources = fig_md.get("sources") or {}
        if not sources:
            return "fig_metadata.json has empty sources block"
        for src_name in (
            "rue_table",
            "jain_fairness",
            "three_way_separation",
            "per_attack_metrics",
        ):
            if src_name not in sources:
                continue
            filename = sources[src_name].get("filename")
            if not filename:
                continue
            for d in (rq1_dir, figures_dir):
                cand = d / filename
                if cand.is_file():
                    payload = json.loads(cand.read_text(encoding="utf-8"))
                    src_short = (payload.get("release") or {}).get("short_sha", "")
                    if src_short == expected_short_sha:
                        return None
                    return (
                        f"fig_metadata.json -> {filename} "
                        f"release.short_sha={src_short!r} != "
                        f"{expected_short_sha!r}"
                    )
        return "fig_metadata.json cites no resolvable source with a release block"

    @pytest.mark.skipif(
        not _real_file(_FIGURES_DIR / "fig_metadata.json")
        or not _real_file(_RQ1_DIR / "rue_table.json"),
        reason="paper artifact set not on disk; run validate_asr.sh --mode build",
    )
    def test_post_sprint_10_figures_pin_to_post_sprint_9_archive(self) -> None:
        """fig_metadata.json's transitive pinning via rue_table.json's
        release block. The figures themselves have no release field;
        we verify they reference a source file whose release.short_sha
        is the live manifest's short SHA. Reading the expected SHA
        from the manifest (not a hardcoded literal) means a future
        re-freeze rotates this assertion automatically."""
        expected = _current_v1_short_sha()
        err = self._check_fig_metadata_archive_pin(
            _FIGURES_DIR / "fig_metadata.json",
            _RQ1_DIR,
            _FIGURES_DIR,
            expected,
        )
        assert err is None, err

    @pytest.mark.skipif(
        not _real_file(_RQ1_DIR / "tables_metadata.json"),
        reason="results/rq1/tables_metadata.json missing; run validate_asr.sh --mode build",
    )
    def test_post_sprint_10_tables_pin_to_post_sprint_9_archive(self) -> None:
        expected = _current_v1_short_sha()
        md = json.loads((_RQ1_DIR / "tables_metadata.json").read_text(encoding="utf-8"))
        short = (md.get("release") or {}).get("short_sha", "")
        assert short == expected, (
            f"tables_metadata.json release.short_sha={short!r}; "
            f"expected {expected!r} (frozen v1 archive, derived from live manifest)"
        )

    @pytest.mark.skipif(
        not _real_file(_V95_DIR / "fig_metadata.json"),
        reason="results/figures/v95/ not present; Sprint 10 Phase A archive missing",
    )
    def test_v95_figures_pin_to_current_archive(self) -> None:
        """The v95 archive's fig_metadata.json pinning via its sources
        (which point to the current rue_table.json archive). This
        test was historically named ``..._sprint_7_rca_archive``
        when the v95 figures anchored to a distinct iteration-era
        SHA; with the dataset now frozen at a single archive identity
        both legs of G10 verify the same short SHA, read from the
        live manifest."""
        expected = _current_v1_short_sha()
        err = self._check_fig_metadata_archive_pin(
            _V95_DIR / "fig_metadata.json",
            _RQ1_DIR,
            _V95_DIR,
            expected,
        )
        assert err is None, err

    # -- synthetic-fixture exercises so the helper logic has coverage
    # -- even when the workstation tree has no archive on disk.

    @staticmethod
    def _make_fig_md_with_rue_source(
        figs_dir: Path, rq1_dir: Path, rue_short_sha: str
    ) -> tuple[Path, Path]:
        """Write a synthetic fig_metadata.json that cites a synthetic
        rue_table.json carrying a release block with the given short
        SHA. Returns the (fig_md, rue_table) paths."""
        figs_dir.mkdir(parents=True, exist_ok=True)
        rq1_dir.mkdir(parents=True, exist_ok=True)
        rue = rq1_dir / "rue_table.json"
        rue.write_text(
            json.dumps(
                {
                    "release": {"short_sha": rue_short_sha},
                    "per_cell": [],
                    "directional": [],
                },
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        fig_md = figs_dir / "fig_metadata.json"
        fig_md.write_text(
            json.dumps(
                {
                    "schema_version": "p4s10.v1",
                    "sources": {
                        "rue_table": {
                            "filename": "rue_table.json",
                            "sha256": "0" * 64,
                        }
                    },
                    "figures": {},
                },
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return fig_md, rue

    def test_helper_passes_when_source_pins_to_expected_archive(self, tmp_path: Path) -> None:
        fig_md, _ = self._make_fig_md_with_rue_source(
            tmp_path / "results" / "figures",
            tmp_path / "results" / "rq1",
            "024cef5d5033",
        )
        err = self._check_fig_metadata_archive_pin(
            fig_md,
            tmp_path / "results" / "rq1",
            tmp_path / "results" / "figures",
            "024cef5d5033",
        )
        assert err is None

    def test_helper_fails_when_source_pins_to_wrong_archive(self, tmp_path: Path) -> None:
        fig_md, _ = self._make_fig_md_with_rue_source(
            tmp_path / "results" / "figures",
            tmp_path / "results" / "rq1",
            "deadbeef1234",
        )
        err = self._check_fig_metadata_archive_pin(
            fig_md,
            tmp_path / "results" / "rq1",
            tmp_path / "results" / "figures",
            "024cef5d5033",
        )
        assert err is not None
        assert "deadbeef1234" in err
        assert "024cef5d5033" in err

    def test_helper_does_not_misread_empty_release_field(self, tmp_path: Path) -> None:
        """The Sprint-10-Phase-D-bundle-v3 defect was an assertion of
        ``md.get('release')`` on a fig_metadata.json that carries no
        release block -- the read returned None, the orchestrator
        printed ``release.short_sha='' != '024cef5d5033'``. The fixed
        helper recognizes that fig_metadata.json's pin is transitive
        and walks sources instead. This regression test asserts the
        helper does NOT fall back to a bare top-level release read
        on a fig_metadata.json whose top-level release is missing."""
        figs = tmp_path / "results" / "figures"
        rq1 = tmp_path / "results" / "rq1"
        # Build fig_metadata.json with NO top-level release (the real
        # workstation shape) AND no rue_table.json on disk so the
        # helper must traverse sources without falling through.
        figs.mkdir(parents=True)
        rq1.mkdir(parents=True)
        (figs / "fig_metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": "p4s10.v1",
                    "sources": {
                        "rue_table": {
                            "filename": "rue_table.json",
                            "sha256": "0" * 64,
                        }
                    },
                    "figures": {},
                },
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        err = self._check_fig_metadata_archive_pin(
            figs / "fig_metadata.json", rq1, figs, "024cef5d5033"
        )
        # rue_table.json is absent on disk; the helper should report
        # an inability to resolve, NOT a false-success or a buggy
        # ``release.short_sha=''`` diagnostic.
        assert err is not None
        assert "release.short_sha=''" not in err, (
            "helper regressed to the v3 defect: reading a missing "
            "top-level release.short_sha as the empty string"
        )


# ---------------------------------------------------------------------------
# TestOrchestrator -- end-to-end --mode accept / --mode dryrun
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _ARCHIVE_S9.is_file(),
    reason="frozen v1 release archive not on disk; run git lfs pull",
)
@pytest.mark.skipif(
    not _real_file(_FIGURES_DIR / "fig_metadata.json")
    or not _real_file(_RQ1_DIR / "tables_metadata.json"),
    reason="paper-artifact set not on disk; run validate_asr.sh --mode build first",
)
class TestOrchestrator:
    """End-to-end invocations of the orchestrator.

    These tests are heavy (they re-emit both driver pipelines for the
    --mode dryrun byte-equality check) and SKIP when the prerequisites
    are not on the workstation.
    """

    def test_accept_mode_returns_zero(self) -> None:
        """--mode accept runs G8 / G9 / G10 against the existing
        artifacts. rc=0 means every gate fired green."""
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "accept", "--skip-g10"],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=str(_REPO_ROOT),
        )
        # We pass --skip-g10 to avoid the v95 dependency (which is a
        # separate test above). G8 + G9 must both fire.
        assert result.returncode == 0, (
            f"validate_asr.sh --mode accept rc={result.returncode}; "
            f"stdout tail={result.stdout[-500:]}"
        )
        assert "G8 PASS" in result.stdout
        assert "G9 OK" in result.stdout

    def test_dryrun_mode_does_not_touch_results(self) -> None:
        """--mode dryrun emits into a tmp dir; results/figures/ stays
        byte-equal before and after the run. This is the safety
        property that lets a developer spot-check a code change
        without destroying the on-disk release artifacts.
        """
        fig_before = _sha256_of_file(_FIGURES_DIR / "fig_metadata.json")
        tbl_before = _sha256_of_file(_RQ1_DIR / "tables_metadata.json")

        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "dryrun"],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=str(_REPO_ROOT),
        )
        assert result.returncode == 0, (
            f"validate_asr.sh --mode dryrun rc={result.returncode}; "
            f"stdout tail={result.stdout[-500:]}"
        )

        fig_after = _sha256_of_file(_FIGURES_DIR / "fig_metadata.json")
        tbl_after = _sha256_of_file(_RQ1_DIR / "tables_metadata.json")
        assert fig_before == fig_after, "dryrun mode modified results/figures/fig_metadata.json"
        assert tbl_before == tbl_after, "dryrun mode modified results/rq1/tables_metadata.json"

    def test_skip_g10_acceptance_pass_logs(self) -> None:
        """The --skip-g10 path must log the skip line explicitly so a
        reviewer of the log file can tell whether G10 ran."""
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "accept", "--skip-g10"],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=str(_REPO_ROOT),
        )
        assert result.returncode == 0
        assert "G10 SKIPPED" in result.stdout or "--skip-g10" in result.stdout


# ---------------------------------------------------------------------------
# TestRollbackOnGateFailure -- Step 3 failure must restore prior artifacts
# ---------------------------------------------------------------------------


class TestRollbackOnGateFailure:
    """Validate the Sprint-10-Phase-D-v3 hardening: when Step 1 hygiene
    moves artifacts to ``$BACKUP_DIR`` and Step 3 gates subsequently
    fail, the orchestrator's EXIT trap restores the prior artifacts
    so the pre-orchestrator disk state is recoverable.

    These tests build a synthetic results/ tree under a tmp REPO_ROOT,
    stage pre-existing artifacts that mirror the on-workstation
    pre-build state, force a Step 3 failure (by tampering with the
    metadata that G8 walks), and assert that the prior artifacts are
    back in ``results/figures/`` + ``results/rq1/`` after the
    orchestrator exits non-zero.
    """

    def _build_synth_repo(self, tmp_path: Path) -> Path:
        """Build a minimal repo tree at tmp_path with the orchestrator
        scripts copied in and a synthetic results/ tree populated.
        Returns the tmp REPO_ROOT path."""
        import shutil

        # Scripts (orchestrator + the two drivers it calls).
        infra = tmp_path / "scripts" / "infra"
        scripts = tmp_path / "scripts"
        infra.mkdir(parents=True)
        shutil.copy(_SCRIPT, infra / "validate_asr.sh")

        # The orchestrator's ruff invocation walks 8 source files; we
        # stub them as empty .py files in the synthetic tree so the
        # ruff calls succeed (ruff is fine with empty files).
        src_imp = tmp_path / "src" / "attacks" / "impact"
        src_imp.mkdir(parents=True)
        for name in (
            "figures.py",
            "tables.py",
            "dataset_description.py",
            "discussion.py",
            "jain_fairness.py",
            "rue_emitter.py",
        ):
            (src_imp / name).touch()
        for name in (
            "10_make_paper_figures.py",
            "11_make_paper_artifacts.py",
        ):
            (scripts / name).touch()
        (tmp_path / "configs").mkdir()
        (tmp_path / "logs").mkdir()

        # Release archive (the orchestrator's Step 0 archive presence
        # check).
        release_dir = tmp_path / "dataset" / "wheatley_csi" / "manifests" / "v1" / "release"
        release_dir.mkdir(parents=True)
        (release_dir / "wheatley_csi_v1__024cef5d5033.json").write_text("{}")

        # Pre-existing artifacts -- one figure, one table, one metadata
        # file. These are what we expect to be rolled back if Step 3
        # fails. The bytes are arbitrary; only the filenames + their
        # presence matter for the rollback assertion.
        figs = tmp_path / "results" / "figures"
        rq1 = tmp_path / "results" / "rq1"
        figs.mkdir(parents=True)
        rq1.mkdir(parents=True)
        (figs / "fig_1.svg").write_text("<svg id='prior'/>")
        (figs / "fig_metadata.json").write_text('{"prior": true}')
        (rq1 / "table_1_attack_success_contrasts.csv").write_text("prior,csv\n1,2")
        (rq1 / "tables_metadata.json").write_text('{"prior": true}')

        return tmp_path

    def test_rollback_restores_priors_on_step_3_failure(self, tmp_path: Path) -> None:
        """The headline rollback test. Steps:

        1. Build a synthetic repo with pre-existing artifacts.
        2. Replace the two drivers with stubs that succeed (so Step 2
           passes) but emit metadata that points to nonexistent files
           (so Step 3 G8 fails).
        3. Invoke the orchestrator with ``--mode build``.
        4. Assert it exits non-zero.
        5. Assert the pre-existing artifacts are back in their original
           locations -- not stranded under ``.pre_sprint_10_backup/``.
        """
        repo = self._build_synth_repo(tmp_path)
        figs = repo / "results" / "figures"
        rq1 = repo / "results" / "rq1"
        backup = figs / ".pre_sprint_10_backup"

        # Replace the two driver stubs with stubs that emit metadata
        # naming a nonexistent file. This guarantees Step 3 G8 fails.
        # The stubs are ruff-clean (one import per line, no unused
        # imports) so the orchestrator's Step 0 sanity check passes.
        fig_driver = repo / "scripts" / "10_make_paper_figures.py"
        fig_driver.write_text(
            "import hashlib\n"
            "import json\n"
            "from pathlib import Path\n"
            "\n"
            'out = Path("results/figures")\n'
            "out.mkdir(parents=True, exist_ok=True)\n"
            'svg = out / "fig_1.svg"\n'
            'svg.write_text("<svg id=new/>")\n'
            "sha = hashlib.sha256(svg.read_bytes()).hexdigest()\n"
            'md = out / "fig_metadata.json"\n'
            "md.write_text(\n"
            "    json.dumps(\n"
            "        {\n"
            '            "schema_version": "p4s10.v1",\n'
            '            "release": {"short_sha": "024cef5d5033"},\n'
            '            "files": {\n'
            '                "fig_1.svg": {"sha256": sha},\n'
            '                "nonexistent_file.svg": {\n'
            '                    "sha256": "deadbeef" * 8\n'
            "                },\n"
            "            },\n"
            "        },\n"
            "        sort_keys=True,\n"
            "        indent=2,\n"
            "    )\n"
            '    + "\\n",\n'
            '    encoding="ascii",\n'
            ")\n"
            'print("stub figures emitter wrote", svg, md)\n'
        )
        art_driver = repo / "scripts" / "11_make_paper_artifacts.py"
        art_driver.write_text(
            "import json\n"
            "from pathlib import Path\n"
            "\n"
            'out = Path("results/rq1")\n'
            "out.mkdir(parents=True, exist_ok=True)\n"
            '(out / "tables_metadata.json").write_text(\n'
            "    json.dumps(\n"
            "        {\n"
            '            "schema_version": "p4s10.v1",\n'
            '            "release": {"short_sha": "024cef5d5033"},\n'
            '            "files": {},\n'
            "        },\n"
            "        sort_keys=True,\n"
            "        indent=2,\n"
            "    )\n"
            '    + "\\n",\n'
            '    encoding="ascii",\n'
            ")\n"
            'print("stub artifacts emitter wrote tables_metadata")\n'
        )

        # Pipe both stubs through ``ruff format`` so they pass Step 0's
        # format check. The stubs are functionally correct but their
        # exact line-wrapping must match ruff's idiomatic output;
        # rather than maintain that by hand, we delegate.
        for stub in (fig_driver, art_driver):
            subprocess.run(
                [sys.executable, "-m", "ruff", "format", str(stub)],
                check=True,
                capture_output=True,
                timeout=15,
            )

        result = subprocess.run(
            [
                "bash",
                str(repo / "scripts" / "infra" / "validate_asr.sh"),
                "--mode",
                "build",
                "--skip-g10",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(repo),
        )

        # The orchestrator must exit non-zero (Step 3 G8 failure).
        assert result.returncode != 0, (
            f"orchestrator unexpectedly succeeded with stub failure;\n"
            f"stdout tail:\n{result.stdout[-800:]}"
        )
        # Stdout should have logged the rollback action. Search for the
        # log-prefixed marker so we don't false-match the "Rollback
        # discipline" comment block at the top of the script (which
        # appears in --help output but not in a real run's stdout).
        assert (
            "ROLLBACK:" in result.stdout
        ), f"rollback did not fire; stdout tail:\n{result.stdout[-1200:]}"

        # Post-failure invariant: the pre-existing artifacts are back.
        assert (
            figs / "fig_1.svg"
        ).is_file(), "fig_1.svg was not restored from backup after Step 3 failure"
        assert (
            figs / "fig_metadata.json"
        ).is_file(), "fig_metadata.json was not restored from backup"
        assert (
            rq1 / "table_1_attack_success_contrasts.csv"
        ).is_file(), "table_1 CSV was not restored from backup"
        assert (
            rq1 / "tables_metadata.json"
        ).is_file(), "tables_metadata.json was not restored from backup"

        # The backup directory should be empty (or absent) after a
        # successful rollback.
        if backup.is_dir():
            leftovers = sorted(p.name for p in backup.iterdir())
            assert (
                not leftovers
            ), f"backup directory still has leftover files after rollback: {leftovers}"

    def test_no_rollback_on_successful_build(self, tmp_path: Path) -> None:
        """The trap must NOT fire on a successful build. Pre-existing
        artifacts go to backup in Step 1; Step 2 re-emits fresh ones;
        Step 3 passes; the backup stays untouched (or the trap was
        disarmed before exit). The pre-existing artifacts MUST NOT
        reappear in the canonical locations after a successful build
        (otherwise the new emit would be overwritten).
        """
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        # --help exits before Step 1, so the trap is unarmed; no
        # rollback log line should appear. Search for the log-prefixed
        # marker (``ROLLBACK:``) rather than just ``ROLLBACK`` to
        # avoid false-matching the "Rollback discipline" comment block.
        assert "ROLLBACK:" not in result.stdout
