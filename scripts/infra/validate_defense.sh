#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Phase 6/8 defense-gate orchestrator
# (Sprint 6.3 detection gates + Sprint 8.5 DEF-G1..G5 defense gates)
# =============================================================================
# Sister script to validate_asr.sh. validate_asr.sh closes Phase 4 by gating
# the paper-ready attack-success-rate artifact set; validate_defense.sh gates
# the Zero-Trust defense: the RQ2 verifier detection emit AND the Phase-8
# hybrid ZT-LA ladder.
#
#   Step 0   Sanity: ruff check + ruff format --check on the Phase-5/6/8
#            defense surface + the conda-env assertion.
#   Step 1   RQ2 detection gates: python -m validation.detection_gates over
#            results/rq2/detection_metrics.json (RQ2-G1..G4 + detection
#            claim anchors), emitting results/rq2/rq2_gate_report.json.
#   Step 1b  DEF-G1..G5 defense gates (Sprint 8.5): python -m
#            validation.defense_gates over the Sprint 8.2
#            results/rq4/defended_rue_metrics.json (DEF-G1..G4) and the
#            Sprint 8.4 results/defense/defense_metrics.json + the re-pinned
#            configs/paper/claim_anchor_map.yaml defense_claims (DEF-G5),
#            emitting results/defense/def_gate_report.json.
#   Step 2   Byte-equality re-run -- ADVISORY (Sprint 8.5). Report-only:
#            prints PASS/DIVERGED and NEVER affects the exit code. The
#            Wheatley-CSI materializer blocks were regenerated during RL/AD
#            tuning (new experiment hashes), so a whole-emit byte-comparison
#            against a pre-regeneration emit is no longer meaningful. Within-
#            emit determinism that IS load-bearing stays enforced elsewhere:
#            the Sprint 8.4 double-write byte-stability unit tests
#            (JSON / SVG / tex) and the DEF-G2 per-trace passthrough
#            byte-identity attestation. Neither is relaxed here.
#
# Exit discipline (Sprint 8.5)
# ----------------------------
# validate_defense.sh exits 0 IFF Step 0 sanity AND every gate in Step 1 +
# Step 1b pass. Byte-equality (Step 2) is advisory: its divergence is logged
# in the gate transcript, never fatal.
#
# Modes
# -----
#   --mode accept          (default) Step 0 + Step 1 + Step 1b against the
#                          existing results/rq2 + results/rq4 + results/defense
#                          emits. Step 2 is SKIPPED with a pointer.
#   --mode rerun-vignette  Step 0 + Step 1 + Step 1b, then the ADVISORY Step 2
#                          on the LFS-free vignette-preview path (two runs of
#                          04_eval_detection.py into tmp dirs; PASS/DIVERGED
#                          printed, exit code unaffected). Needs torch + the
#                          trained checkpoints, not the archive.
#   --mode rerun-full      Step 0 + Step 1 + Step 1b, then the ADVISORY Step 2
#                          on the frozen HDF5 release (one run against the live
#                          emit; PASS/DIVERGED printed, exit code unaffected).
#                          Requires --manifest and several wall-clock hours.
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
#   0  Step 0 sanity + all Step 1 / Step 1b gates passed (Step 2 advisory).
#   1  Step 0 sanity (ruff / env) failed; later steps not reached.
#   2  Step 1 detection gates OR Step 1b DEF gates failed.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

RQ2_DIR="results/rq2"
RQ4_DIR="results/rq4"
DEFENSE_DIR="results/defense"
DETECTION_METRICS="${RQ2_DIR}/detection_metrics.json"
GATE_MAP="configs/paper/detection_gate_map.yaml"
GATE_REPORT="${RQ2_DIR}/rq2_gate_report.json"
DEFENDED_RUE_METRICS="${RQ4_DIR}/defended_rue_metrics.json"
DEFENSE_METRICS="${DEFENSE_DIR}/defense_metrics.json"
CLAIM_ANCHOR_MAP="configs/paper/claim_anchor_map.yaml"
DEF_GATE_REPORT="${DEFENSE_DIR}/def_gate_report.json"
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
            grep '^# ' "$0" | sed 's/^# \?//' | head -80 || true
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

log "Closing the Loop -- Phase 6/8 defense-gate validation pipeline"
log "log file: $LOG_FILE"
log "repo:     $REPO_ROOT"
log "mode:     $MODE"
log "dry-run:  $DRY_RUN"

# =============================================================================
# Step 0 -- Sanity
# =============================================================================
log "Step 0/4 -- sanity (ruff + env)"

declare -a SANITY_TARGETS=(
    src/validation/detection_gates.py
    src/validation/defense_gates.py
    src/validation/defense_claims.py
    src/metrics/detection.py
    src/verifier/features.py
    src/verifier/ablations.py
    src/attacks/impact/defense_artifacts.py
    scripts/04_eval_detection.py
    scripts/06_eval_resilient_la.py
    scripts/07_eval_rue.py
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
# Step 1 -- RQ2 detection gates (G1, G1b, G2, G3, G4, claims)
# =============================================================================
log "Step 1/4 -- RQ2 detection gates"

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
    log "Step 1 FAILED (RQ2 detection gates); see $GATE_REPORT"
    exit 2
fi
log "Step 1 PASS (detection gate report -> $GATE_REPORT)"

# =============================================================================
# Step 1b -- DEF-G1..G5 defense gates (Sprint 8.5)
# =============================================================================
log "Step 1b/4 -- DEF-G1..G5 defense gates"

if [[ "$DRY_RUN" -eq 0 ]]; then
    for req in "$DEFENDED_RUE_METRICS" "$DEFENSE_METRICS" "$CLAIM_ANCHOR_MAP"; do
        if [[ ! -f "$req" ]]; then
            log "Step 1b FAILED: required input not found: $req"
            log "          (run scripts/07_eval_rue.py -- Sprint 8.2 -- and"
            log "           scripts/11_make_paper_artifacts.py --defense -- Sprint 8.4)"
            exit 2
        fi
    done
fi

if ! run env PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
    python3 -m validation.defense_gates \
    --defended-rue-metrics "$DEFENDED_RUE_METRICS" \
    --defense-metrics "$DEFENSE_METRICS" \
    --claim-anchor-map "$CLAIM_ANCHOR_MAP" \
    --output "$DEF_GATE_REPORT"; then
    log "Step 1b FAILED (DEF-G1..G5 gates); see $DEF_GATE_REPORT"
    exit 2
fi
log "Step 1b PASS (DEF gate report -> $DEF_GATE_REPORT)"

# =============================================================================
# Step 2 -- Byte-equality re-run (ADVISORY -- never affects the exit code)
# =============================================================================
# Sprint 8.5 demotion. The Wheatley-CSI materializer blocks were regenerated
# during RL/AD tuning (new experiment hashes), so a whole-emit byte-comparison
# against a pre-regeneration emit no longer proves anything. We keep the rerun
# machinery so an operator can still SEE within-run determinism, but its result
# is PRINTED, not gated: a DIVERGED result logs a warning and exits Step 2
# with a note, never changing the pipeline exit code. The determinism that IS
# load-bearing (single-emit byte-stability; DEF-G2 per-trace passthrough) is
# enforced by the Sprint 8.4 unit tests and DEF-G2, not here.
_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

_advisory_note() {
    log "Step 2 ADVISORY: $* (informational only; does NOT affect exit code)"
}

if [[ "$MODE" == "accept" ]]; then
    log "Step 2/4 -- SKIPPED (mode=accept; byte-equality is advisory in Sprint 8.5)."
    log "          Arm with --mode rerun-vignette (fast, LFS-free) or"
    log "          --mode rerun-full --manifest <release> (workstation, hours)."
    log "          Either way the result is REPORT-ONLY and never gates the exit."
elif [[ "$MODE" == "rerun-vignette" ]]; then
    log "Step 2/4 -- byte-equality re-run (vignette-preview path; ADVISORY)"
    TMP_A="$(mktemp -d -t validate_defense_a.XXXXXX)"
    TMP_B="$(mktemp -d -t validate_defense_b.XXXXXX)"
    RERUN_OK=1
    for OUT in "$TMP_A" "$TMP_B"; do
        run python scripts/04_eval_detection.py \
            --vignette-dir "$VIGNETTE_DIR" \
            --config "$CONFIG" \
            --ablation all \
            --seeds "$EVAL_SEEDS" \
            --checkpoint-root "$CHECKPOINT_ROOT" \
            --output "$OUT" || {
                _advisory_note "vignette eval emit into $OUT failed"
                RERUN_OK=0
            }
    done
    if [[ "$DRY_RUN" -eq 0 && "$RERUN_OK" -eq 1 ]]; then
        SHA_A="$(_sha256 "$TMP_A/detection_metrics.json")"
        SHA_B="$(_sha256 "$TMP_B/detection_metrics.json")"
        log "run A sha256: $SHA_A"
        log "run B sha256: $SHA_B"
        if [[ "$SHA_A" != "$SHA_B" ]]; then
            _advisory_note "detection_metrics.json DIVERGED across two vignette-path runs"
        else
            log "Step 2 ADVISORY: PASS (byte-identical across two vignette-path runs)"
        fi
    fi
    rm -rf "$TMP_A" "$TMP_B"
else
    log "Step 2/4 -- byte-equality re-run (frozen HDF5 release; ADVISORY; hours)"
    TMP_A="$(mktemp -d -t validate_defense_full.XXXXXX)"
    RERUN_OK=1
    run python scripts/04_eval_detection.py \
        --manifest "$MANIFEST" \
        --config "$CONFIG" \
        --ablation all \
        --seeds "$EVAL_SEEDS" \
        --checkpoint-root "$CHECKPOINT_ROOT" \
        --output "$TMP_A" || {
            _advisory_note "full eval emit into $TMP_A failed"
            RERUN_OK=0
        }
    if [[ "$DRY_RUN" -eq 0 && "$RERUN_OK" -eq 1 ]]; then
        SHA_LIVE="$(_sha256 "$DETECTION_METRICS")"
        SHA_RERUN="$(_sha256 "$TMP_A/detection_metrics.json")"
        log "live  sha256: $SHA_LIVE"
        log "rerun sha256: $SHA_RERUN"
        if [[ "$SHA_LIVE" != "$SHA_RERUN" ]]; then
            _advisory_note "re-run DIVERGED from the live emit (expected post-regeneration)"
        else
            log "Step 2 ADVISORY: PASS (re-run byte-identical to the live emit)"
        fi
    fi
    rm -rf "$TMP_A"
fi

# =============================================================================
# Done
# =============================================================================
SHORT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo "<commit>")"
log ""
log "validate_defense.sh COMPLETE -- mode=${MODE}, log=${LOG_FILE}"
log ""
log "Phase-6 detection emit + Phase-8 DEF-G1..G5 gated at commit ${SHORT_SHA}."
log "Byte-equality re-run is advisory (Sprint 8.5); it never gated this exit."
