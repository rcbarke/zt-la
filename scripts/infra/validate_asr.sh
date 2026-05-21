#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Phase 4 paper-artifact orchestrator
# =============================================================================
# Sister script to validate_v1.sh. validate_v1.sh closes Phase 3 by gating
# the v1 dataset; validate_asr.sh closes Phase 4 by gating the paper-ready
# attack-success-rate (ASR) artifact set that the figure / table / metrics
# drivers emit on top of the v1 dataset.
#
# Sprint 11 cleanup
# -----------------
# SHA-256 crypto stamping has been removed from the paper-artifact tree.
# The dataset itself (under dataset/wheatley_csi/manifests/v1/) is the
# only crypto-signed surface in the repository. The pre-Sprint-11 G8 /
# G9 / G10 gates (per-artifact SHA integrity, byte-equality re-run, and
# dual-leg archive pinning) are gone -- they pinned SHAs that re-emit
# trivially rotated and made the test harness brittle. What remains:
#
#   Step 0  Sanity: ruff check + ruff format --check on the paper-artifact
#           drivers and the conda environment assertion.
#   Step 1  Hygiene (build mode only): move any prior figure / table /
#           metadata artifacts into a backup directory so the rebuild
#           runs from a clean tree. The rollback trap restores the
#           backup if a subsequent step fails.
#   Step 2  Emit: run scripts/10_make_paper_figures.py and
#           scripts/11_make_paper_artifacts.py.
#   Step 3  G11 (claim-coverage attestation): every numerical claim in
#           configs/paper/claim_anchor_map.yaml resolves to a finite
#           scalar in results/rq1/discussion_metrics.json, and every
#           named entry under discussion_metrics.headline_findings is
#           referenced by at least one claim. Forward-declared entries
#           carry ``mechanism_required: false`` and are SKIPPED rather
#           than failing.
#
# Modes
# -----
#   --mode build    Run Step 1 + Step 2 + Step 3 (clean rebuild + gate).
#   --mode accept   Run Step 3 only against existing artifacts (no emit).
#                   Equivalent of validate_v1.sh --mode accept.
#   --mode dryrun   Emit to a tmp dir and skip Step 3 (no rewrite of
#                   results/, no gate). Useful for spot-checking a code
#                   change without touching the archive.
#
# Usage
# -----
#   bash scripts/infra/validate_asr.sh                  # auto-detect
#   bash scripts/infra/validate_asr.sh --mode build
#   bash scripts/infra/validate_asr.sh --mode accept
#   bash scripts/infra/validate_asr.sh --mode dryrun
#   bash scripts/infra/validate_asr.sh --dry-run        # echo commands
#
# Exit codes
# ----------
#   0  Step 3 (G11) passed against the live discussion-metrics.
#   1  Step 0 sanity (ruff / env) failed; later steps not reached.
#   2  Step 2 emit failed, or Step 3 reported a content mismatch.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

FIGURES_DIR="results/figures"
RQ1_DIR="results/rq1"
BACKUP_DIR="${FIGURES_DIR}/.pre_rebuild_backup"

# Artifact filename stems the drivers emit. The hygiene step in Step 1
# walks these to move any prior artifacts into the backup directory.
declare -a FIGURE_STEMS=("fig_1" "fig_2" "fig_2_supplementary")
declare -a FIGURE_FORMATS=("svg" "pdf" "png")
declare -a TABLE_STEMS=(
    "table_1_attack_success_contrasts"
    "table_2_multiue_jain_fairness"
    "table_3_rue_waste_across_threats"
    "dataset_axes_table"
)
declare -a TABLE_FORMATS=("tex" "csv" "md")
declare -a DESCRIPTION_STEMS=("dataset_description")
declare -a DESCRIPTION_FORMATS=("tex" "md")
declare -a METADATA_FILES=(
    "fig_metadata.json"
    "tables_metadata.json"
    "discussion_metrics.json"
)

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
            grep '^# ' "$0" | sed 's/^# \?//' | head -80 || true
            exit 0
            ;;
        *)
            echo "[validate_asr] unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

# ----- Mode resolution -------------------------------------------------------
if [[ -n "$MODE_OVERRIDE" ]]; then
    MODE="$MODE_OVERRIDE"
elif [[ -f "$RQ1_DIR/tables_metadata.json" ]]; then
    MODE="accept"
else
    MODE="build"
fi

case "$MODE" in
    build|accept|dryrun) ;;
    *)
        echo "[validate_asr] FATAL: --mode must be 'build' | 'accept' | 'dryrun' (got: $MODE)" >&2
        exit 1
        ;;
esac

# ----- Logging helpers -------------------------------------------------------
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validate_asr_${MODE}_${TS}.log"

log() {
    printf '[validate_asr %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOG_FILE"
}

run() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    return "${PIPESTATUS[0]}"
}

log "Closing the Loop -- Phase 4 paper-artifact validation pipeline"
log "log file: $LOG_FILE"
log "repo:     $REPO_ROOT"
log "mode:     $MODE"
log "dry-run:  $DRY_RUN"

# ----- Rollback discipline ---------------------------------------------------
# Step 1 hygiene moves prior artifacts to $BACKUP_DIR. If Step 2 (emit) or
# Step 3 (G11) fails afterwards, the operator is left with neither the
# prior artifacts nor passing artifacts. The trap restores them on any
# non-zero exit between the arm point and the disarm point. No-op in
# accept / dryrun modes (which do not run hygiene).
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
        local dest
        case "$fname" in
            fig_*.svg|fig_*.pdf|fig_*.png|fig_metadata.json)
                dest="$FIGURES_DIR"
                ;;
            table_*.tex|table_*.csv|table_*.md)
                dest="$RQ1_DIR"
                ;;
            dataset_*.tex|dataset_*.csv|dataset_*.md)
                dest="$RQ1_DIR"
                ;;
            discussion_metrics.json|tables_metadata.json)
                dest="$RQ1_DIR"
                ;;
            *)
                dest="$FIGURES_DIR"
                ;;
        esac
        if mv "$f" "$dest/$fname" 2>/dev/null; then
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
# Step 0 -- Sanity
# =============================================================================
log "Step 0/3 -- sanity (ruff + env)"

run python -m ruff check \
    src/attacks/impact/figures.py \
    src/attacks/impact/tables.py \
    src/attacks/impact/dataset_description.py \
    src/attacks/impact/discussion.py \
    src/attacks/impact/jain_fairness.py \
    src/attacks/impact/rue_emitter.py \
    scripts/10_make_paper_figures.py \
    scripts/11_make_paper_artifacts.py \
    || {
        log "Step 0 FAILED: ruff check"
        exit 1
    }
run python -m ruff format --check \
    src/attacks/impact/figures.py \
    src/attacks/impact/tables.py \
    src/attacks/impact/dataset_description.py \
    src/attacks/impact/discussion.py \
    src/attacks/impact/jain_fairness.py \
    src/attacks/impact/rue_emitter.py \
    scripts/10_make_paper_figures.py \
    scripts/11_make_paper_artifacts.py \
    || {
        log "Step 0 FAILED: ruff format"
        exit 1
    }

if [[ "${CONDA_DEFAULT_ENV:-}" != "wheatley-csi" ]]; then
    log "Step 0 WARNING: CONDA_DEFAULT_ENV='${CONDA_DEFAULT_ENV:-<unset>}' (expected 'wheatley-csi'); continuing anyway"
fi

log "Step 0 PASS"

# =============================================================================
# Step 1 -- Pre-emit hygiene (build mode only)
# =============================================================================
if [[ "$MODE" == "build" ]]; then
    log "Step 1/3 -- pre-emit hygiene (move prior artifacts to backup)"
    mkdir -p "$BACKUP_DIR"
    shopt -s nullglob
    moved=0
    for stem in "${FIGURE_STEMS[@]}"; do
        for ext in "${FIGURE_FORMATS[@]}"; do
            src="$FIGURES_DIR/${stem}.${ext}"
            if [[ -f "$src" ]]; then
                mv "$src" "$BACKUP_DIR/" && moved=$((moved + 1))
            fi
        done
    done
    for stem in "${TABLE_STEMS[@]}"; do
        for ext in "${TABLE_FORMATS[@]}"; do
            for d in "$FIGURES_DIR" "$RQ1_DIR"; do
                src="$d/${stem}.${ext}"
                if [[ -f "$src" ]]; then
                    mv "$src" "$BACKUP_DIR/" && moved=$((moved + 1))
                fi
            done
        done
    done
    for stem in "${DESCRIPTION_STEMS[@]}"; do
        for ext in "${DESCRIPTION_FORMATS[@]}"; do
            for d in "$FIGURES_DIR" "$RQ1_DIR"; do
                src="$d/${stem}.${ext}"
                if [[ -f "$src" ]]; then
                    mv "$src" "$BACKUP_DIR/" && moved=$((moved + 1))
                fi
            done
        done
    done
    for f in "${METADATA_FILES[@]}"; do
        for d in "$FIGURES_DIR" "$RQ1_DIR"; do
            src="$d/${f}"
            if [[ -f "$src" ]]; then
                mv "$src" "$BACKUP_DIR/" && moved=$((moved + 1))
            fi
        done
    done
    shopt -u nullglob
    log "Step 1 PASS (${moved} artifacts moved to ${BACKUP_DIR}/)"
    _ROLLBACK_ARMED=1
else
    log "Step 1/3 -- SKIPPED (mode=${MODE} preserves existing artifacts)"
fi

# =============================================================================
# Step 2 -- Emit
# =============================================================================
if [[ "$MODE" == "build" ]]; then
    log "Step 2/3 -- run 10_make_paper_figures.py"
    run python scripts/10_make_paper_figures.py \
        --input-dir "$RQ1_DIR" \
        --output-dir "$FIGURES_DIR" \
        || {
            log "Step 2 FAILED: 10_make_paper_figures.py emit"
            exit 2
        }

    log "Step 2/3 -- run 11_make_paper_artifacts.py"
    run python scripts/11_make_paper_artifacts.py \
        --input-dir "$RQ1_DIR" \
        --output-dir "$RQ1_DIR" \
        --configs-root "configs" \
        || {
            log "Step 2 FAILED: 11_make_paper_artifacts.py emit"
            exit 2
        }

    log "Step 2 PASS"
elif [[ "$MODE" == "dryrun" ]]; then
    DRYRUN_TMPDIR="$(mktemp -d -t validate_asr_dryrun.XXXXXX)"
    log "Step 2/3 -- emit to dryrun tmp dir: $DRYRUN_TMPDIR"
    run python scripts/10_make_paper_figures.py \
        --input-dir "$RQ1_DIR" \
        --output-dir "$DRYRUN_TMPDIR" \
        || {
            log "Step 2 FAILED: dryrun 10_make_paper_figures.py emit"
            rm -rf "$DRYRUN_TMPDIR"
            exit 2
        }
    run python scripts/11_make_paper_artifacts.py \
        --input-dir "$RQ1_DIR" \
        --output-dir "$DRYRUN_TMPDIR" \
        --configs-root "configs" \
        || {
            log "Step 2 FAILED: dryrun 11_make_paper_artifacts.py emit"
            rm -rf "$DRYRUN_TMPDIR"
            exit 2
        }
    log "Step 2 PASS (dryrun artifacts at $DRYRUN_TMPDIR)"
    log "Step 3 SKIPPED (dryrun mode)"
    _ROLLBACK_ARMED=0
    log ""
    log "validate_asr.sh COMPLETE -- mode=${MODE}, log=${LOG_FILE}"
    exit 0
else
    log "Step 2/3 -- SKIPPED (accept mode; emit already done)"
fi

# =============================================================================
# Step 3 -- G11 (claim-coverage attestation)
# =============================================================================
log "Step 3/3 -- G11 (claim-coverage attestation)"

CLAIM_MAP_PATH="${REPO_ROOT}/configs/paper/claim_anchor_map.yaml"
DISCUSSION_PATH=""
for _d in "${REPO_ROOT}/${RQ1_DIR}" "${REPO_ROOT}/${FIGURES_DIR}"; do
    if [[ -f "${_d}/discussion_metrics.json" ]]; then
        DISCUSSION_PATH="${_d}/discussion_metrics.json"
        break
    fi
done
if [[ -z "$DISCUSSION_PATH" ]]; then
    log "Step 3 FAILED: discussion_metrics.json not found under ${RQ1_DIR}/ or ${FIGURES_DIR}/"
    log "          (run validate_asr.sh --mode build first to emit it)"
    exit 2
fi
log "Step 3 reads ${DISCUSSION_PATH#${REPO_ROOT}/}"
if [[ ! -f "$CLAIM_MAP_PATH" ]]; then
    log "Step 3 FAILED: claim_anchor_map.yaml missing at $CLAIM_MAP_PATH"
    exit 2
fi
if ! PYTHONPATH="${REPO_ROOT}/src" python3 -m validation.claim_coverage \
    --discussion-metrics "$DISCUSSION_PATH" \
    --claim-anchor-map "$CLAIM_MAP_PATH" \
    --quiet; then
    log "Step 3 FAILED (G11)"
    exit 2
fi
log "Step 3 PASS (G11 OK)"

# Step 2 + Step 3 succeeded: disarm the rollback trap.
_ROLLBACK_ARMED=0

# =============================================================================
# Done
# =============================================================================
SHORT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo "<commit>")"
log ""
log "validate_asr.sh COMPLETE -- mode=${MODE}, log=${LOG_FILE}"
log ""
log "Phase-4 paper-artifact set built and gated at commit ${SHORT_SHA}."
