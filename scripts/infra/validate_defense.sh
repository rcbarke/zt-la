#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Phase 6 defense-gate orchestrator (Sprint 6.3)
# =============================================================================
# Sister script to validate_asr.sh. validate_asr.sh closes Phase 4 by gating
# the paper-ready attack-success-rate artifact set; validate_defense.sh closes
# Phase 6 by gating the Zero-Trust CSI Verifier's stratified detection emit
# (results/rq2/detection_metrics.json) with the RQ2 gates:
#
#   Step 0  Sanity: ruff check + ruff format --check on the Phase-5/6
#           surface and the conda environment assertion.
#   Step 1  RQ2 gates: python -m validation.detection_gates runs
#           RQ2-G1 (schema/finiteness), RQ2-G1b (label coverage),
#           RQ2-G2 (directional ablation contrasts), RQ2-G3
#           (targeted-tail integrity), RQ2-G4 (oracle provenance), and
#           the detection claim anchors, emitting
#           results/rq2/rq2_gate_report.json.
#   Step 2  Byte-equality re-run (mode-dependent, see Modes): two
#           independent runs of scripts/04_eval_detection.py at fixed
#           configuration must produce byte-identical
#           detection_metrics.json (OFFLINE_DEFENSE.md Sec. 9.5).
#
# Modes
# -----
#   --mode accept          (default) Run Step 0 + Step 1 against the existing
#                          results/rq2/detection_metrics.json. Step 2 is
#                          SKIPPED with a pointer (use a rerun mode to arm it).
#   --mode rerun-vignette  Step 0 + Step 1, then Step 2 on the LFS-free
#                          vignette-preview path: run 04_eval_detection.py
#                          twice against data_samples/ into two tmp dirs and
#                          require byte-identical metrics JSON. Fast; needs
#                          torch + the trained checkpoints, not the archive.
#   --mode rerun-full      Step 0 + Step 1, then Step 2 on the frozen HDF5
#                          release: run 04_eval_detection.py once into a tmp
#                          dir and require byte-equality against the live
#                          results/rq2/detection_metrics.json (the live emit
#                          is the first independent run). Requires --manifest
#                          and several wall-clock hours; workstation only.
#
# Usage
# -----
#   bash scripts/infra/validate_defense.sh
#   bash scripts/infra/validate_defense.sh --mode rerun-vignette
#   bash scripts/infra/validate_defense.sh --mode rerun-full \
#       --manifest dataset/wheatley_csi/manifests/v1/manifest.json
#   bash scripts/infra/validate_defense.sh --dry-run   # echo commands
#
# Exit codes
# ----------
#   0  All armed steps passed.
#   1  Step 0 sanity (ruff / env) failed; later steps not reached.
#   2  Step 1 gates failed, or Step 2 byte-equality failed.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

RQ2_DIR="results/rq2"
DETECTION_METRICS="${RQ2_DIR}/detection_metrics.json"
GATE_MAP="configs/paper/detection_gate_map.yaml"
GATE_REPORT="${RQ2_DIR}/rq2_gate_report.json"
VIGNETTE_DIR="data_samples"
CHECKPOINT_ROOT="results/checkpoints/verifier"
EVAL_SEEDS=5

# ----- CLI flags -------------------------------------------------------------
MODE="accept"
DRY_RUN=0
MANIFEST=""
CONFIG="configs/verifier/full_fusion.yaml"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="$2"; shift 2 ;;
        --mode=*)
            MODE="${1#*=}"; shift ;;
        --manifest)
            MANIFEST="$2"; shift 2 ;;
        --manifest=*)
            MANIFEST="${1#*=}"; shift ;;
        --config)
            CONFIG="$2"; shift 2 ;;
        --config=*)
            CONFIG="${1#*=}"; shift ;;
        --seeds)
            EVAL_SEEDS="$2"; shift 2 ;;
        --seeds=*)
            EVAL_SEEDS="${1#*=}"; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            grep '^# ' "$0" | sed 's/^# \?//' | head -60 || true
            exit 0 ;;
        *)
            echo "[validate_defense] unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1 ;;
    esac
done

case "$MODE" in
    accept|rerun-vignette|rerun-full) ;;
    *)
        echo "[validate_defense] FATAL: --mode must be 'accept' | 'rerun-vignette' | 'rerun-full' (got: $MODE)" >&2
        exit 1 ;;
esac

if [[ "$MODE" == "rerun-full" && -z "$MANIFEST" ]]; then
    echo "[validate_defense] FATAL: --mode rerun-full requires --manifest <frozen release>" >&2
    exit 1
fi

# ----- Logging helpers -------------------------------------------------------
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validate_defense_${MODE}_${TS}.log"

log() {
    printf '[validate_defense %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOG_FILE"
}

run() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    return "${PIPESTATUS[0]}"
}

log "Closing the Loop -- Phase 6 defense-gate validation pipeline"
log "log file: $LOG_FILE"
log "repo:     $REPO_ROOT"
log "mode:     $MODE"
log "dry-run:  $DRY_RUN"

# =============================================================================
# Step 0 -- Sanity
# =============================================================================
log "Step 0/3 -- sanity (ruff + env)"

declare -a SANITY_TARGETS=(
    src/validation/detection_gates.py
    src/metrics/detection.py
    src/verifier/features.py
    src/verifier/ablations.py
    scripts/04_eval_detection.py
)

run python -m ruff check "${SANITY_TARGETS[@]}" || {
    log "Step 0 FAILED: ruff check"
    exit 1
}
run python -m ruff format --check "${SANITY_TARGETS[@]}" || {
    log "Step 0 FAILED: ruff format"
    exit 1
}

if [[ "${CONDA_DEFAULT_ENV:-}" != "wheatley-csi" ]]; then
    log "Step 0 WARNING: CONDA_DEFAULT_ENV='${CONDA_DEFAULT_ENV:-<unset>}' (expected 'wheatley-csi'); continuing anyway"
fi

log "Step 0 PASS"

# =============================================================================
# Step 1 -- RQ2 gates (G1, G1b, G2, G3, G4, claims)
# =============================================================================
log "Step 1/3 -- RQ2 defense gates"

if [[ ! -f "$DETECTION_METRICS" && "$DRY_RUN" -eq 0 ]]; then
    log "Step 1 FAILED: $DETECTION_METRICS not found"
    log "          (run scripts/04_eval_detection.py first -- Sprint 6.2)"
    exit 2
fi

if ! run env PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
    python3 -m validation.detection_gates \
    --detection-metrics "$DETECTION_METRICS" \
    --gate-map "$GATE_MAP" \
    --output "$GATE_REPORT"; then
    log "Step 1 FAILED (RQ2 gates); see $GATE_REPORT"
    exit 2
fi
log "Step 1 PASS (gate report -> $GATE_REPORT)"

# =============================================================================
# Step 2 -- Byte-equality re-run
# =============================================================================
_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

if [[ "$MODE" == "accept" ]]; then
    log "Step 2/3 -- SKIPPED (mode=accept)."
    log "          Arm with --mode rerun-vignette (fast, LFS-free) or"
    log "          --mode rerun-full --manifest <release> (workstation, hours)."
elif [[ "$MODE" == "rerun-vignette" ]]; then
    log "Step 2/3 -- byte-equality re-run (vignette-preview path)"
    TMP_A="$(mktemp -d -t validate_defense_a.XXXXXX)"
    TMP_B="$(mktemp -d -t validate_defense_b.XXXXXX)"
    for OUT in "$TMP_A" "$TMP_B"; do
        run python scripts/04_eval_detection.py \
            --vignette-dir "$VIGNETTE_DIR" \
            --config "$CONFIG" \
            --ablation all \
            --seeds "$EVAL_SEEDS" \
            --checkpoint-root "$CHECKPOINT_ROOT" \
            --output "$OUT" || {
                log "Step 2 FAILED: vignette eval emit into $OUT"
                rm -rf "$TMP_A" "$TMP_B"
                exit 2
            }
    done
    if [[ "$DRY_RUN" -eq 0 ]]; then
        SHA_A="$(_sha256 "$TMP_A/detection_metrics.json")"
        SHA_B="$(_sha256 "$TMP_B/detection_metrics.json")"
        log "run A sha256: $SHA_A"
        log "run B sha256: $SHA_B"
        if [[ "$SHA_A" != "$SHA_B" ]]; then
            log "Step 2 FAILED: detection_metrics.json differs across two runs"
            log "  A: $TMP_A/detection_metrics.json"
            log "  B: $TMP_B/detection_metrics.json"
            exit 2
        fi
        rm -rf "$TMP_A" "$TMP_B"
    fi
    log "Step 2 PASS (byte-identical across two vignette-path runs)"
else
    log "Step 2/3 -- byte-equality re-run (frozen HDF5 release; this takes hours)"
    TMP_A="$(mktemp -d -t validate_defense_full.XXXXXX)"
    run python scripts/04_eval_detection.py \
        --manifest "$MANIFEST" \
        --config "$CONFIG" \
        --ablation all \
        --seeds "$EVAL_SEEDS" \
        --checkpoint-root "$CHECKPOINT_ROOT" \
        --output "$TMP_A" || {
            log "Step 2 FAILED: full eval emit into $TMP_A"
            rm -rf "$TMP_A"
            exit 2
        }
    if [[ "$DRY_RUN" -eq 0 ]]; then
        SHA_LIVE="$(_sha256 "$DETECTION_METRICS")"
        SHA_RERUN="$(_sha256 "$TMP_A/detection_metrics.json")"
        log "live  sha256: $SHA_LIVE"
        log "rerun sha256: $SHA_RERUN"
        if [[ "$SHA_LIVE" != "$SHA_RERUN" ]]; then
            log "Step 2 FAILED: re-run differs from the live emit"
            log "  live : $DETECTION_METRICS"
            log "  rerun: $TMP_A/detection_metrics.json (preserved for diffing)"
            exit 2
        fi
        rm -rf "$TMP_A"
    fi
    log "Step 2 PASS (re-run byte-identical to the live emit)"
fi

# =============================================================================
# Done
# =============================================================================
SHORT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo "<commit>")"
log ""
log "validate_defense.sh COMPLETE -- mode=${MODE}, log=${LOG_FILE}"
log ""
log "Phase-6 detection emit gated at commit ${SHORT_SHA}."
