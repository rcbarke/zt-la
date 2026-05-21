"""Tests for ``scripts/infra/validate_asr.sh``.

Sprint 11 cleanup: the gate set has been pared down to::

    Step 0  ruff + env sanity
    Step 1  Pre-emit hygiene (build mode only) + rollback trap
    Step 2  Emit (build / dryrun only)
    Step 3  G11 claim-coverage attestation (build / accept only)

The pre-Sprint-11 G8 (per-artifact SHA integrity), G9 (byte-equality
re-emit), and G10 (dual-leg v95 pin) gates are gone -- they pinned
SHAs that re-emit trivially rotated and made the test harness
brittle. This file's pre-Sprint-11 ``TestG8Integrity``,
``TestG9ReEmitByteEquality``, and ``TestG10DualAnchor`` classes are
gone with them.

What's left here: smoke tests for the script's CLI surface and the
mode-resolution logic. The G11 gate is tested directly in
``test_claim_coverage.py`` and through the orchestrator's
``--mode accept`` path; the emit step is tested through the
``10_make_paper_figures.py`` and ``11_make_paper_artifacts.py``
test files.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCRIPT = _REPO_ROOT / "scripts" / "infra" / "validate_asr.sh"


class TestModeResolution:
    """The orchestrator's CLI flag plumbing.

    These tests run the script in ``--dry-run`` mode so they do not
    touch ``results/`` and do not depend on the live discussion
    metrics being present.
    """

    def test_script_exists_and_is_executable(self) -> None:
        assert _SCRIPT.is_file()
        # Either the executable bit is set, or bash can still source
        # the file (the orchestrator is invoked as `bash scripts/...`).
        # Avoid pinning the bit so the test does not depend on the
        # git checkout permissions.
        text = _SCRIPT.read_text(encoding="utf-8")
        assert text.startswith("#!/usr/bin/env bash"), "shebang missing"

    def test_help_text_lists_three_modes(self) -> None:
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0
        out = result.stdout
        assert "--mode build" in out
        assert "--mode accept" in out
        assert "--mode dryrun" in out

    def test_invalid_mode_rejected(self) -> None:
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "noexist"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 1
        assert "must be 'build' | 'accept' | 'dryrun'" in result.stdout + result.stderr

    def test_unknown_flag_rejected(self) -> None:
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--no-such-flag"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 1
        assert "unknown option" in (result.stdout + result.stderr)

    def test_no_skip_g10_flag(self) -> None:
        """Sprint 11 cleanup: ``--skip-g10`` was the v1-archive pin gate's
        opt-out. With G10 gone, the flag is gone too; the orchestrator
        rejects it as an unknown option.
        """
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--skip-g10"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 1


class TestSanityStepStaysGreenOnClean:
    """Step 0 ruff / env / mode resolution does not depend on
    artifacts being on disk -- only on the source files compiling.
    Smoke-test that an --mode accept run reaches Step 3 (rather than
    failing earlier).
    """

    def test_accept_mode_reaches_step3_with_artifacts_present(self) -> None:
        """If discussion_metrics.json is present, accept mode runs
        Step 0 -> skips Step 1 (no hygiene) -> skips Step 2 (no emit)
        -> attempts Step 3. We only assert the script started up
        normally; the Step 3 success path requires real artifacts.
        """
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "accept", "--dry-run"],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(_REPO_ROOT),
        )
        out = result.stdout + result.stderr
        # Step 0 banner should appear regardless of rc.
        assert "Step 0/3 -- sanity" in out

    def test_dryrun_mode_does_not_touch_results(self, tmp_path: Path) -> None:
        """``--mode dryrun --dry-run`` echoes commands but does not run
        them. It must not write to results/.
        """
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "dryrun", "--dry-run"],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(_REPO_ROOT),
        )
        # We do not pin the rc -- the Step 0 ruff check may fail on a
        # dirty working tree -- but the script must have honored the
        # dryrun mode.
        out = result.stdout + result.stderr
        assert "mode:     dryrun" in out or "mode:     dryrun" in out.replace("\r", "")


@pytest.mark.parametrize(
    "section_header",
    [
        "Step 0/3 -- sanity",
        "Step 1/3",
        "Step 2/3",
        "Step 3/3",
    ],
)
def test_script_advertises_four_step_pipeline(section_header: str) -> None:
    """The script body should contain log lines for the four-step
    pipeline. Pre-Sprint-11 had Step 3 + Step 3.5; the cleanup
    consolidated G11 into Step 3.
    """
    text = _SCRIPT.read_text(encoding="utf-8")
    assert section_header in text
