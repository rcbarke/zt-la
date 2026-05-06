#!/usr/bin/env bash
# =============================================================================
# Phase 3 Sprint 8 closing artifact: validate_v1.sh
# =============================================================================
# End-to-end validation pipeline for the Wheatley-CSI v1 dataset.
# Intended invocation: from the repo root, with the wheatley-csi
# venv (or conda env) activated and CUDA / Sionna / Sionna RT
# already installed.
#
# What this script does (in order)
# --------------------------------
#   1. ruff lint + format check (fast static gate)
#   2. pytest -q on tests/unit and tests/integration (the Sprint 8
#      regression surface; ~40 s on i9-14900K)
#   3. smoke regen via 01_generate_wheatley_csi.py --smoke
#      (12 single-UE scenarios; ~3 min)
#   4. Tier-A dryrun (12 scenarios with RT cache hits)
#   5. Multi-UE dryrun (2 scenarios; Sprint 8 dispatch path)
#   6. preflight_v1.py orchestrator (re-runs 3-5 + check_dataset
#      on the smoke manifest; idempotent under --skip-* flags)
#   7. Full v1 sweep: scripts/01_generate_wheatley_csi.py +sweep=v1
#      (~7-11 hours wall clock on RTX 4090; the user is expected
#      to nohup or screen this, see ./logs/v1_<timestamp>.log).
#   8. check_dataset.py against the v1 manifest (gates a-g)
#   9. freeze_v1_release.py to tag the manifest
#
# Steps 1-6 are gates: any non-zero exit aborts the script before
# the long v1 wall-clock burns. Steps 7-9 are sequential; step 7
# is the only one that takes hours.
#
# Reference workstation profile (per docs/reproducing_results.md
# Sec. 1.1)
# -----------------------------------------------------------
#   * Intel Core i9-14900K (8P + 16E = 24 logical cores)
#   * NVIDIA RTX 4090 (24 GB GDDR6X)
#   * 64 GB DDR5-6400 RAM
#   * Ubuntu 22.04 LTS, CUDA 12.x
# Substitute equivalents (RTX A6000 Ada, RTX 5090, Threadripper
# PRO 7965WX) scale roughly linearly with single-GPU FP32
# throughput. The expected v1 wall-clock on this profile is
# 7-11 hours; on RTX 6000 Ada it is 9-13 hours.
#
# Usage
# -----
#   bash scripts/infra/validate_v1.sh                  # full pipeline
#   bash scripts/infra/validate_v1.sh --skip-tests     # skip step 2
#   bash scripts/infra/validate_v1.sh --dry-run        # echo commands only
#   bash scripts/infra/validate_v1.sh --skip-v1-build  # everything except step 7
#
# Exit codes
# ----------
#   0 -- every step succeeded; v1 manifest is frozen and ready for
#        release.
#   1 -- a gate (steps 1-6) failed; v1 build NOT attempted.
#   2 -- the v1 build (step 7) or check_dataset (step 8) failed.
#   3 -- freeze_v1_release.py (step 9) failed; v1 build is on
#        disk but not tagged.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# ----- CLI flags -------------------------------------------------------------
SKIP_TESTS=0
DRY_RUN=0
SKIP_V1_BUILD=0
SKIP_FREEZE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --skip-v1-build)
            SKIP_V1_BUILD=1
            shift
            ;;
        --skip-freeze)
            SKIP_FREEZE=1
            shift
            ;;
        -h|--help)
            grep '^# ' "$0" | sed 's/^# \?//' | head -80
            exit 0
            ;;
        *)
            echo "[validate_v1] unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

# ----- Logging helpers -------------------------------------------------------
TS=$(date +%Y%m%dT%H%M%S)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validate_v1_${TS}.log"

log() {
    printf '[validate_v1 %s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG_FILE"
}

run() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    # ${PIPESTATUS[0]} is bash's way to read the exit status of
    # the first command in the pipeline (i.e., the `"$@"` we
    # actually care about). Without this we read tee's exit code
    # and never see the underlying failure.
    return "${PIPESTATUS[0]}"
}

log "Phase 3 Sprint 8 v1 validation pipeline"
log "log file: $LOG_FILE"
log "repo: $REPO_ROOT"
log "dry-run mode: $DRY_RUN"

# =============================================================================
# Step 1 -- ruff lint + format check
# =============================================================================
log "step 1/9 -- ruff lint + format check"
run python -m ruff check src/ scripts/ tests/ || {
    log "step 1 FAILED: ruff check found violations"
    exit 1
}
run python -m ruff format --check src/ scripts/ tests/ || {
    log "step 1 FAILED: ruff format would change files; run 'ruff format' locally"
    exit 1
}
log "step 1 PASS"

# =============================================================================
# Step 2 -- unit + integration tests
# =============================================================================
if [[ "$SKIP_TESTS" -eq 0 ]]; then
    log "step 2/9 -- pytest unit + integration"
    run python -m pytest -q tests/unit tests/integration || {
        log "step 2 FAILED: tests"
        exit 1
    }
    log "step 2 PASS"
else
    log "step 2/9 -- SKIPPED via --skip-tests"
fi

# =============================================================================
# Step 3 -- smoke regen
# =============================================================================
log "step 3/9 -- smoke regen (~3 min on RTX 4090)"
run python scripts/01_generate_wheatley_csi.py --smoke || {
    log "step 3 FAILED: smoke generation"
    exit 1
}
log "step 3 PASS"

# =============================================================================
# Step 4 -- Tier-A dryrun
# =============================================================================
log "step 4/9 -- Tier-A dryrun (12 scenarios, RT cache hit verification)"
run python scripts/01_generate_wheatley_csi.py \
    +sweep=dryrun_tier_a \
    --output-root dataset/wheatley_csi/manifests/dryrun_tier_a/ \
    --n-jobs 1 || {
    log "step 4 FAILED: Tier-A dryrun"
    exit 1
}
log "step 4 PASS"

# =============================================================================
# Step 5 -- Multi-UE dryrun (Sprint 8)
# =============================================================================
log "step 5/9 -- Multi-UE dryrun (2 scenarios; Sprint 8 dispatch path)"
run python scripts/01_generate_wheatley_csi.py \
    +sweep=dryrun_multiue \
    --output-root dataset/wheatley_csi/manifests/dryrun_multiue/ \
    --n-jobs 1 || {
    log "step 5 FAILED: multi-UE dryrun"
    exit 1
}
log "step 5 PASS"

# =============================================================================
# Step 6 -- preflight orchestrator (idempotent re-check of 3-5)
# =============================================================================
log "step 6/9 -- preflight orchestrator (idempotent; --skip-* flags re-use 3-5)"
run python scripts/infra/preflight_v1.py \
    --skip-smoke \
    --skip-dryrun \
    --skip-multiue-dryrun || {
    log "step 6 FAILED: preflight (check_dataset on smoke manifest)"
    exit 1
}
log "step 6 PASS -- gates green; cleared for v1 build"

# =============================================================================
# Step 7 -- full v1 sweep (the long one)
# =============================================================================
if [[ "$SKIP_V1_BUILD" -eq 1 ]]; then
    log "step 7/9 -- SKIPPED via --skip-v1-build"
else
    log "step 7/9 -- full v1 sweep (~7-11 hours wall-clock on RTX 4090)"
    log "this is the long one. Output: dataset/wheatley_csi/manifests/v1/"
    run python scripts/01_generate_wheatley_csi.py +sweep=v1 || {
        log "step 7 FAILED: v1 build (partial output may be in dataset/wheatley_csi/manifests/v1/)"
        exit 2
    }
    log "step 7 PASS"
fi

# =============================================================================
# Step 8 -- check_dataset on v1 manifest
# =============================================================================
log "step 8/9 -- check_dataset on v1 manifest (gates a-g)"
run python scripts/infra/check_dataset.py \
    dataset/wheatley_csi/manifests/v1/manifest.json || {
    log "step 8 FAILED: check_dataset on v1"
    exit 2
}
log "step 8 PASS -- v1 dataset integrity verified"

# =============================================================================
# Step 9 -- freeze v1 release
# =============================================================================
if [[ "$SKIP_FREEZE" -eq 1 ]]; then
    log "step 9/9 -- SKIPPED via --skip-freeze"
else
    log "step 9/9 -- freeze v1 release (tag manifest, write release notes)"
    run python scripts/infra/freeze_v1_release.py \
        dataset/wheatley_csi/manifests/v1/manifest.json || {
        log "step 9 FAILED: freeze_v1_release (v1 manifest is on disk but not tagged)"
        exit 3
    }
    log "step 9 PASS -- v1 release tagged"
fi

log "validate_v1.sh COMPLETE -- Phase 3 closing artifact produced"
log "next steps: review $LOG_FILE, push the v1 manifest tag, kick off Phase 4"
