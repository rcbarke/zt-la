#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Phase ASR Analysis Sprint D orchestrator
# =============================================================================
# Sister script to validate_asr.sh. validate_asr.sh closes Phase 4 by gating
# the paper-artifact set (G11); validate_asr_vignettes.sh closes Phase ASR
# Analysis by gating the per-slot mechanism vignette set (ASR-G1 through
# ASR-G5) and the Sprint D inverse-coverage check.
#
# Five gates fire on the frozen v1 release for Phase ASR Analysis to close.
# Each is pinned by an integration test that this orchestrator selects via
# pytest -k:
#
#   ASR-G1  Uniformity attestation. Every v1 scenario resolves to the same
#           _DEFAULT_RG_* constants and the same SchedulingConfig defaults.
#           Pinned by tests/integration/test_vignette_loader.py::
#           TestNumerologyUniformityAcrossV1Manifest.
#   ASR-G2  Numerology interpretation attestation. Every vignette's derived
#           n_slots * slot_duration_s equals
#           urllc_deadline_window_interpretation_s (= 0.1) within float64
#           epsilon. Pinned by tests/unit/test_numerology.py.
#   ASR-G3  Paired-leg integrity. The attacked and null legs share
#           sinr_true_db byte-equally and differ on at least one column
#           in the attack family's column set. Pinned by
#           tests/integration/test_vignette_emit.py.
#   ASR-G4  Mechanism verdict pass. Every non-supplementary vignette's
#           mechanism_verdict.passed is True against the v1 release shard.
#           Pinned by tests/integration/test_vignette_emit.py::
#           TestEmitRoundTripsEveryRegisteredVignette.
#   ASR-G5  Bit-equality re-emit. Every JSON under data_samples/ and every
#           SVG under data_samples/figures/ round-trips byte-equal on a
#           second emit. Pinned by tests/integration/test_vignette_emit.py
#           and tests/integration/test_vignette_figures.py.
#
# Plus the Sprint D inverse-coverage check (this script's reason to exist):
#   - Every vignette resolves to a claim in claim_anchor_map.yaml.
#   - Every claim with mechanism_required: true has at least one
#     non-supplementary vignette.
#
# Modes
# -----
#   --mode build    Run Sprint A/B/C emit (scripts/12_make_vignette_figures.py
#                   --emit-data-samples), then ASR-G1 through ASR-G5 and the
#                   Sprint D coverage check against the on-disk artifacts.
#   --mode accept   Run ASR-G1 through ASR-G5 and the Sprint D coverage check
#                   against the existing on-disk data_samples/ tree (no emit).
#   --mode dryrun   Emit Sprint B / Sprint C to a tmp dir; skip the gates.
#                   Useful for spot-checking a code change without touching
#                   the archive.
#
# Composite
# ---------
#   bash scripts/infra/validate_v1.sh --mode close-phase-asr
#       chains validate_v1.sh --mode accept + validate_asr.sh --mode accept
#       + validate_asr_vignettes.sh --mode accept. Phase ASR Analysis closes
#       when this composite returns rc=0.
#
# Usage
# -----
#   bash scripts/infra/validate_asr_vignettes.sh                # auto-detect
#   bash scripts/infra/validate_asr_vignettes.sh --mode build
#   bash scripts/infra/validate_asr_vignettes.sh --mode accept
#   bash scripts/infra/validate_asr_vignettes.sh --mode dryrun
#   bash scripts/infra/validate_asr_vignettes.sh --dry-run      # echo commands
#
# Exit codes
# ----------
#   0  Every gate passed.
#   1  Step 0 sanity (ruff / env) failed.
#   2  Step 2 emit or Step 3 gates failed.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# PYTHONPATH must include src/ so python -m validation.* and the pytest
# discovery surface both resolve the validation package. The existing
# integration tests inject src/ themselves via sys.path, but the
# python -m calls below need it set in the environment.
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

DATA_SAMPLES_DIR="data_samples"
FIGURES_DIR="${DATA_SAMPLES_DIR}/figures"
COVERAGE_OUTPUT="${DATA_SAMPLES_DIR}/vignette_coverage.json"

VIGNETTES_YAML="configs/paper/vignettes.yaml"
CLAIM_MAP_YAML="configs/paper/claim_anchor_map.yaml"

# Backup dir for build-mode hygiene. Mirrors validate_asr.sh's
# pre_rebuild_backup convention but inside data_samples/ so the
# Sprint D artifact rollback is local to the directory it manages.
BACKUP_DIR="${DATA_SAMPLES_DIR}/.pre_rebuild_backup"

# ----- CLI flags -------------------------------------------------------------
MODE_OVERRIDE=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE_OVERRIDE="$2"
            shift 2
            ;;
        --mode=*)
            MODE_OVERRIDE="${1#*=}"
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            # The same --help / SIGPIPE guard validate_v1.sh uses
            # (Sprint 10 Phase D bug-fix). The `|| true` localizes
            # rc=141 from head's pipe-close.
            grep '^# ' "$0" | sed 's/^# \?//' | head -120 || true
            exit 0
            ;;
        *)
            echo "[validate_asr_vignettes] unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

# ----- Mode resolution -------------------------------------------------------
if [[ -n "$MODE_OVERRIDE" ]]; then
    MODE="$MODE_OVERRIDE"
elif [[ -f "$COVERAGE_OUTPUT" ]]; then
    MODE="accept"
else
    MODE="build"
fi

case "$MODE" in
    build|accept|dryrun) ;;
    *)
        echo "[validate_asr_vignettes] FATAL: --mode must be 'build' | 'accept' | 'dryrun' (got: $MODE)" >&2
        exit 1
        ;;
esac

# ----- Logging helpers -------------------------------------------------------
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validate_asr_vignettes_${MODE}_${TS}.log"

log() {
    printf '[validate_asr_vignettes %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOG_FILE"
}

run() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    return "${PIPESTATUS[0]}"
}

log "Closing the Loop -- Phase ASR Analysis Sprint D validation pipeline"
log "log file: $LOG_FILE"
log "repo:     $REPO_ROOT"
log "mode:     $MODE"
log "dry-run:  $DRY_RUN"

# ----- Rollback discipline ---------------------------------------------------
# Step 1 hygiene moves prior coverage.json to $BACKUP_DIR. If Step 2 (emit)
# or Step 3 (gates) fails afterwards, the operator should be left with
# the prior artifact restored. Mirrors validate_asr.sh's trap.
_ROLLBACK_ARMED=0

_rollback_from_backup() {
    if [[ "$_ROLLBACK_ARMED" -ne 1 ]]; then
        return 0
    fi
    if [[ ! -d "$BACKUP_DIR" ]]; then
        return 0
    fi
    log "ROLLBACK: restoring prior artifacts from $BACKUP_DIR"
    shopt -s nullglob
    local restored=0
    for f in "$BACKUP_DIR"/*; do
        [[ -f "$f" ]] || continue
        local fname
        fname=$(basename "$f")
        if mv "$f" "$DATA_SAMPLES_DIR/$fname" 2>/dev/null; then
            restored=$((restored + 1))
        fi
    done
    shopt -u nullglob
    log "ROLLBACK: restored ${restored} artifact(s) from backup"
    if [[ -d "$BACKUP_DIR" ]] && [[ -z "$(ls -A "$BACKUP_DIR" 2>/dev/null)" ]]; then
        rmdir "$BACKUP_DIR" 2>/dev/null || true
    fi
}

trap _rollback_from_backup EXIT

# =============================================================================
# Step 0 -- sanity (ruff + env)
# =============================================================================
log "Step 0/3 -- sanity (ruff + env)"

# Lint Sprint D's two new files plus the upstream Sprint A-C files this
# orchestrator depends on, so any regression surfaces here before the
# wall-clock-heavy gate step.
run python -m ruff check \
    src/validation/claim_coverage.py \
    src/validation/vignette_coverage.py \
    src/attacks/impact/vignette_registry.py \
    src/attacks/impact/vignette_loader.py \
    src/attacks/impact/vignette_emit.py \
    src/attacks/impact/vignette_figures.py \
    scripts/12_make_vignette_figures.py \
    || {
        log "Step 0 FAILED: ruff check"
        exit 1
    }

run python -m ruff format --check \
    src/validation/claim_coverage.py \
    src/validation/vignette_coverage.py \
    src/attacks/impact/vignette_registry.py \
    src/attacks/impact/vignette_loader.py \
    src/attacks/impact/vignette_emit.py \
    src/attacks/impact/vignette_figures.py \
    scripts/12_make_vignette_figures.py \
    || {
        log "Step 0 FAILED: ruff format"
        exit 1
    }

if [[ "${CONDA_DEFAULT_ENV:-}" != "wheatley-csi" ]]; then
    log "Step 0 WARNING: CONDA_DEFAULT_ENV='${CONDA_DEFAULT_ENV:-<unset>}' (expected 'wheatley-csi'); continuing"
fi

log "Step 0 PASS"

# =============================================================================
# Step 1 -- pre-emit hygiene (build mode only)
# =============================================================================
if [[ "$MODE" == "build" ]]; then
    log "Step 1/3 -- pre-emit hygiene (move prior coverage.json to backup)"
    mkdir -p "$BACKUP_DIR"
    if [[ -f "$COVERAGE_OUTPUT" ]]; then
        mv "$COVERAGE_OUTPUT" "$BACKUP_DIR/" || true
    fi
    _ROLLBACK_ARMED=1
    log "Step 1 PASS"
else
    log "Step 1/3 -- SKIPPED (mode=${MODE} preserves existing artifacts)"
fi

# =============================================================================
# Step 2 -- Emit (build / dryrun)
# =============================================================================
if [[ "$MODE" == "build" ]]; then
    log "Step 2/3 -- emit Sprint B/C artifacts via 12_make_vignette_figures.py"
    run python scripts/12_make_vignette_figures.py \
        --emit-data-samples \
        --data-samples-dir "$DATA_SAMPLES_DIR" \
        --output-dir "$FIGURES_DIR" \
        || {
            log "Step 2 FAILED: 12_make_vignette_figures.py emit"
            exit 2
        }

    log "Step 2/3 -- emit Sprint D coverage report"
    run python -m validation.vignette_coverage \
        --vignette-registry "$VIGNETTES_YAML" \
        --claim-anchor-map "$CLAIM_MAP_YAML" \
        --output "$COVERAGE_OUTPUT" \
        --quiet \
        || {
            log "Step 2 FAILED: vignette_coverage emit"
            exit 2
        }

    log "Step 2 PASS"
elif [[ "$MODE" == "dryrun" ]]; then
    DRYRUN_TMPDIR="$(mktemp -d -t validate_asr_vignettes_dryrun.XXXXXX)"
    log "Step 2/3 -- dryrun emit to $DRYRUN_TMPDIR"
    run python scripts/12_make_vignette_figures.py \
        --emit-data-samples \
        --data-samples-dir "$DRYRUN_TMPDIR" \
        --output-dir "${DRYRUN_TMPDIR}/figures" \
        || {
            log "Step 2 FAILED: dryrun 12_make_vignette_figures.py emit"
            rm -rf "$DRYRUN_TMPDIR"
            exit 2
        }
    run python -m validation.vignette_coverage \
        --vignette-registry "$VIGNETTES_YAML" \
        --claim-anchor-map "$CLAIM_MAP_YAML" \
        --output "${DRYRUN_TMPDIR}/vignette_coverage.json" \
        --quiet \
        || {
            log "Step 2 FAILED: dryrun vignette_coverage emit"
            rm -rf "$DRYRUN_TMPDIR"
            exit 2
        }
    log "Step 2 PASS (dryrun artifacts at $DRYRUN_TMPDIR)"
    log "Step 3 SKIPPED (dryrun mode)"
    _ROLLBACK_ARMED=0
    log ""
    log "validate_asr_vignettes.sh COMPLETE -- mode=${MODE}, log=${LOG_FILE}"
    exit 0
else
    log "Step 2/3 -- SKIPPED (accept mode; emit already done)"
fi

# =============================================================================
# Step 3 -- ASR-G1 through ASR-G5 + Sprint D coverage check
# =============================================================================
log "Step 3/3 -- ASR-G1..G5 + Sprint D coverage check"

# ASR-G1..G5 are pinned by integration tests already on disk. The orchestrator
# selects them via pytest path / class selectors so a renamed test surfaces
# as a clear failure (no silent test-set drift). One pytest invocation runs
# all five so a single failure aborts the close.
ASR_GATE_TESTS=(
    # ASR-G1: numerology uniformity across the v1 manifest.
    "tests/integration/test_vignette_loader.py::TestNumerologyUniformityAcrossV1Manifest"
    # ASR-G2: numerology interpretation (n_slots * slot_duration_s == 0.1).
    "tests/unit/test_numerology.py"
    # ASR-G3 + ASR-G4 + ASR-G5: paired-leg integrity, mechanism verdict
    # pass, and byte-equal re-emit on every registered vignette.
    "tests/integration/test_vignette_emit.py::TestEmitRoundTripsEveryRegisteredVignette"
    # ASR-G5 (figures): byte-equality on every registered figure.
    "tests/integration/test_vignette_figures.py"
)

if ! run python -m pytest -v "${ASR_GATE_TESTS[@]}"; then
    log "Step 3 FAILED: ASR-G1..G5 pytest"
    exit 2
fi

log "Step 3 (ASR-G1..G5) PASS"

# Sprint D coverage check against on-disk YAMLs. --check-only so this
# accept-mode invocation does not re-emit the JSON (the emit happened in
# Step 2 for build mode; accept mode expects the on-disk artifact to
# already exist).
if ! run python -m validation.vignette_coverage \
    --vignette-registry "$VIGNETTES_YAML" \
    --claim-anchor-map "$CLAIM_MAP_YAML" \
    --check-only \
    --quiet; then
    log "Step 3 FAILED: vignette_coverage check"
    exit 2
fi

log "Step 3 (Sprint D coverage) PASS"

# Build/accept emit + gates succeeded: disarm the rollback trap.
_ROLLBACK_ARMED=0

# =============================================================================
# Done
# =============================================================================
SHORT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo "<commit>")"
log ""
log "validate_asr_vignettes.sh COMPLETE -- mode=${MODE}, log=${LOG_FILE}"
log ""
log "Phase ASR Analysis vignette set built and gated at commit ${SHORT_SHA}."
