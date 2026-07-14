#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Revision Sprint R0.4: Gate-0 f_ch validation harness
# =============================================================================
# Orchestrates the Sprint R0.1-R0.4 checks into one go/no-go gate. Gate 0
# (DEFENSE_PEER_REVIEW.md Part IV) must be green BEFORE any v1.5
# regeneration: it proves the schema bump is additive, the f_ch computation
# is wired through BOTH source families, the runner/generator stamp the
# columns, the verifier surface is frozen, and -- load-bearing -- that a
# freshly generated smoke set contains BOTH a PHY and an RT shard with
# populated Block 10 columns, the RT one non-sentinel. The gate is
# structurally unable to pass on PHY-only coverage.
#
#   Step 0   Sanity: ruff check + ruff format --check on the R0 surface +
#            conda-env assertion (warning only). Full mode additionally
#            preflights the heavy stack (torch + sionna.rt + SALAD table).
#   Step 1   R0.1 schema gates: pytest test_harness_schema.py +
#            test_manifest_schema.py (schema 1.5 bump, Block 10 round-trip,
#            pre-1.5 sentinel synthesis, 1.4-byte-identity additive proof).
#   Step 2   R0.2 computation gates: pytest test_sionna_models_fch.py +
#            test_sionna_rt_fch.py + test_fch_phy_rt_parity.py (AWGN exact
#            sentinels, CDL-A PHY + urban-canyon RT selectivity, RT
#            cache-hit block preservation, PHY/RT scale parity, x_t
#            bit-unchanged).
#   Step 3   R0.3 stamping gates: pytest test_runner_fch_stamping.py +
#            tests/integration/test_generate_smoke_fch.py (per-(slot,ue)
#            column stamping, fch_source provenance, per-UE multi-UE
#            blocks).
#   Step 4   R0.4 gates: pytest test_verifier_surface_frozen.py +
#            test_fch_source_coverage.py, then
#            check_verifier_surface_frozen.py (the "no f_ch in the
#            detector" invariant, executable form).
#   Step 5   [full mode only] Generate the 2-scenario Gate-0 smoke set
#            (configs/sweep/gate0_fch_smoke.yaml: tdl_c PHY + cdl_a_rt RT)
#            and run check_fch_source_coverage.py on its manifest. The gate
#            log records that BOTH a PHY and an RT smoke shard were
#            validated.
#
# Sandbox/host split
# ------------------
#   --mode full     (default) All five steps. Requires torch + sionna.rt +
#                   the SALAD sigmoid table (is-win-14 / wheatley-csi env);
#                   the Step 0 preflight fails loud if they are absent so a
#                   PHY-less host can never emit a hollow PASS.
#   --mode sandbox  Steps 0-4 only. The heavy pytest cases inside Steps 2-3
#                   skip cleanly (PASS/XFAIL/SKIP only; zero hard failures
#                   acceptable) and Step 5 is SKIPPED with a pointer. This
#                   is the coding-agent-provable leg; Gate 0 itself is only
#                   recorded as passed from a full-mode run.
#
# Usage
# -----
#   bash scripts/infra/validate_gate0_fch.sh
#   bash scripts/infra/validate_gate0_fch.sh --mode sandbox
#   bash scripts/infra/validate_gate0_fch.sh --output-root /tmp/gate0_smoke
#   bash scripts/infra/validate_gate0_fch.sh --n-jobs 2
#   bash scripts/infra/validate_gate0_fch.sh --dry-run   # echo commands
#
# Exit codes
# ----------
#   0  Gate 0 green (full mode) / sandbox steps green (sandbox mode).
#   1  Step 0 sanity (ruff / stack preflight) failed.
#   2  A pytest gate (Steps 1-4) or the frozen-surface checker failed.
#   3  Step 5 generation or f_ch source-coverage check failed.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# Tests and infra scripts import the src-layout packages directly; export
# the path so the gate runs identically on a fresh checkout and under the
# editable install.
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

SWEEP_CONFIG="configs/sweep/gate0_fch_smoke.yaml"
DEFAULT_OUTPUT_ROOT="dataset/wheatley_csi/manifests/gate0_fch_smoke"

# ----- CLI flags -------------------------------------------------------------
MODE="full"
OUTPUT_ROOT="$DEFAULT_OUTPUT_ROOT"
N_JOBS=1
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="$2"; shift 2 ;;
        --mode=*)
            MODE="${1#*=}"; shift ;;
        --output-root)
            OUTPUT_ROOT="$2"; shift 2 ;;
        --output-root=*)
            OUTPUT_ROOT="${1#*=}"; shift ;;
        --n-jobs)
            N_JOBS="$2"; shift 2 ;;
        --n-jobs=*)
            N_JOBS="${1#*=}"; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            grep '^# ' "$0" | sed 's/^# \?//' | head -70 || true
            exit 0 ;;
        *)
            echo "[validate_gate0_fch] unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1 ;;
    esac
done

case "$MODE" in
    full|sandbox) ;;
    *)
        echo "[validate_gate0_fch] FATAL: --mode must be 'full' | 'sandbox' (got: $MODE)" >&2
        exit 1 ;;
esac

# ----- Logging helpers -------------------------------------------------------
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validate_gate0_fch_${MODE}_${TS}.log"

log() {
    printf '[validate_gate0_fch %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOG_FILE"
}

run() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    return "${PIPESTATUS[0]}"
}

log "Closing the Loop -- Revision Sprint R0.4 Gate-0 f_ch validation"
log "log file:    $LOG_FILE"
log "repo:        $REPO_ROOT"
log "mode:        $MODE"
log "output root: $OUTPUT_ROOT"
log "n-jobs:      $N_JOBS"
log "dry-run:     $DRY_RUN"

# =============================================================================
# Step 0 -- Sanity (ruff + env + full-mode stack preflight)
# =============================================================================
log "Step 0/5 -- sanity (ruff + env)"

declare -a SANITY_TARGETS=(
    src/harness/schema.py
    src/harness/offline_runner.py
    src/channel/sionna_models.py
    src/channel/sionna_rt_scenes.py
    src/verifier/features.py
    scripts/01_generate_wheatley_csi.py
    scripts/infra/check_fch_source_coverage.py
    scripts/infra/check_verifier_surface_frozen.py
    tests/unit/test_harness_schema.py
    tests/unit/test_sionna_models_fch.py
    tests/unit/test_sionna_rt_fch.py
    tests/unit/test_fch_phy_rt_parity.py
    tests/unit/test_runner_fch_stamping.py
    tests/unit/test_verifier_surface_frozen.py
    tests/unit/test_fch_source_coverage.py
    tests/integration/test_generate_smoke_fch.py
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

if [[ "$MODE" == "full" && "$DRY_RUN" -eq 0 ]]; then
    log "Step 0 preflight: full mode requires torch + sionna.rt + the SALAD sigmoid table"
    # ``if ! pipeline`` keeps set -e / pipefail from aborting before the
    # diagnostic is logged; pipefail routes python's exit status (not
    # tee's) into the branch.
    if ! python - <<'PYEOF' 2>&1 | tee -a "$LOG_FILE"
import importlib.util
import sys


def _has_module(name: str) -> bool:
    # find_spec on a dotted submodule imports the parent and raises
    # ModuleNotFoundError when the parent itself is absent -- treat
    # every failure mode as "missing" so a stack-less host gets the
    # clean PREFLIGHT FAIL line instead of a traceback.
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


missing = [name for name in ("torch", "sionna", "sionna.rt") if not _has_module(name)]
if missing:
    print(f"PREFLIGHT FAIL: missing module(s): {missing}")
    sys.exit(1)
try:
    from link_adaptation.bler_curves import get_salad_sigmoid_params

    get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)
except Exception as exc:  # noqa: BLE001 -- preflight reports any failure
    print(f"PREFLIGHT FAIL: SALAD sigmoid table unavailable: {exc}")
    sys.exit(1)
print("PREFLIGHT OK: torch + sionna.rt + SALAD table present")
PYEOF
    then
        log "Step 0 FAILED: heavy-stack preflight (run with --mode sandbox on hosts without torch/sionna)"
        exit 1
    fi
fi

log "Step 0 PASS"

# =============================================================================
# Steps 1-4 -- pytest gates (R0.1 -> R0.4)
# =============================================================================
# Exit-code discipline: pytest exits 0 on PASS/XFAIL/SKIP-only runs, which
# is exactly the sprint acceptance bar (zero hard failures; skips are the
# expected sandbox-mode outcome for the heavy PHY/RT cases).

log "Step 1/5 -- R0.1 schema gates (1.5 bump, Block 10 round-trip, 1.4 byte-identity)"
run python -m pytest -q \
    tests/unit/test_harness_schema.py \
    tests/unit/test_manifest_schema.py || {
    log "Step 1 FAILED: R0.1 schema gates"
    exit 2
}
log "Step 1 PASS"

log "Step 2/5 -- R0.2 computation gates (AWGN sentinels, PHY+RT selectivity, cache-hit, parity)"
run python -m pytest -q \
    tests/unit/test_sionna_models_fch.py \
    tests/unit/test_sionna_rt_fch.py \
    tests/unit/test_fch_phy_rt_parity.py || {
    log "Step 2 FAILED: R0.2 computation gates"
    exit 2
}
log "Step 2 PASS"

log "Step 3/5 -- R0.3 stamping gates (runner columns, generator threading, per-UE RT)"
run python -m pytest -q \
    tests/unit/test_runner_fch_stamping.py \
    tests/integration/test_generate_smoke_fch.py || {
    log "Step 3 FAILED: R0.3 stamping gates"
    exit 2
}
log "Step 3 PASS"

log "Step 4/5 -- R0.4 gates (verifier surface frozen, coverage checker unit tests)"
run python -m pytest -q \
    tests/unit/test_verifier_surface_frozen.py \
    tests/unit/test_fch_source_coverage.py || {
    log "Step 4 FAILED: R0.4 unit gates"
    exit 2
}
run python scripts/infra/check_verifier_surface_frozen.py || {
    log "Step 4 FAILED: verifier surface diverged from the frozen v1 set"
    exit 2
}
log "Step 4 PASS"

# =============================================================================
# Step 5 -- Generate PHY + RT smoke shards and check f_ch coverage
# =============================================================================
if [[ "$MODE" == "sandbox" ]]; then
    log "Step 5/5 -- SKIPPED (sandbox mode): generation requires the heavy stack."
    log "Run 'bash scripts/infra/validate_gate0_fch.sh' on is-win-14 (wheatley-csi env) for the full gate."
    log "SANDBOX STEPS GREEN -- Gate 0 is NOT recorded as passed from sandbox mode."
    exit 0
fi

log "Step 5/5 -- generate Gate-0 smoke set (PHY tdl_c + RT cdl_a_rt) and check coverage"

run python scripts/01_generate_wheatley_csi.py \
    --sweep-config "$SWEEP_CONFIG" \
    --output-root "$OUTPUT_ROOT" \
    --n-jobs "$N_JOBS" \
    --fail-fast || {
    log "Step 5 FAILED: Gate-0 smoke generation"
    exit 3
}

MANIFEST="$OUTPUT_ROOT/manifest.json"
if [[ "$DRY_RUN" -eq 0 && ! -f "$MANIFEST" ]]; then
    log "Step 5 FAILED: manifest not found at $MANIFEST"
    exit 3
fi

COVERAGE_LOG="$LOG_DIR/gate0_fch_coverage_${TS}.log"
log "+ python scripts/infra/check_fch_source_coverage.py --manifest $MANIFEST"
if [[ "$DRY_RUN" -eq 0 ]]; then
    # ``if !`` guard for the same set -e / pipefail reason as the Step 0
    # preflight: the failure diagnostic must reach the log.
    if ! python scripts/infra/check_fch_source_coverage.py \
        --manifest "$MANIFEST" 2>&1 | tee "$COVERAGE_LOG" | tee -a "$LOG_FILE"; then
        log "Step 5 FAILED: f_ch source-family coverage check (see $COVERAGE_LOG)"
        exit 3
    fi
    # DoD: the gate log records that BOTH a PHY and an RT smoke shard
    # were validated -- parsed from the checker's per-shard verdicts so
    # the log line is evidence, not assertion.
    if grep -q "shard PASS: .*family=phy" "$COVERAGE_LOG"; then
        log "PHY smoke shard validated (f_ch columns present, finite, fch_source=sionna_truth)"
    else
        log "Step 5 FAILED: no passing PHY shard in the coverage report"
        exit 3
    fi
    if grep -q "shard PASS: .*family=rt.*non-sentinel" "$COVERAGE_LOG"; then
        log "RT smoke shard validated (f_ch columns present, NON-sentinel, fch_source=sionna_truth)"
    else
        log "Step 5 FAILED: no passing non-sentinel RT shard in the coverage report"
        exit 3
    fi
fi

log "Step 5 PASS"
log "GATE 0 PASS -- R0.1-R0.4 green; PHY and RT smoke shards validated; verifier surface frozen."
log "Record Gate 0 as passed in the sprint log (DEFENSE_PEER_REVIEW.md Part IV) before R3.1 regeneration."
exit 0
