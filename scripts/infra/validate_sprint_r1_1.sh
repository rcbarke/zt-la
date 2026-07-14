#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Revision Sprint R1.1: ObservationConfig.include_fch gate
# =============================================================================
# Validates the Sprint R1.1 deliverable (DEFENSE_PEER_REVIEW.md Phase R1):
# the opt-in f_ch observation widening in src/ppo_zt_la/env.py. The gate
# proves four properties before R1.2+ builds on the knob:
#
#   1. Default path bit-identical to Run-4. include_fch defaults to
#      False; _obs_width and the assembled observation vector are
#      unchanged (checkpoint-loadability guarantee), and the legacy env
#      config_hash is preserved when the flag is off (the
#      stratify_channels hashing precedent).
#   2. +6 when enabled. _obs_width grows by exactly len(FCH_FIELDS) and
#      the six scalars append as the TERMINAL block in FCH_FIELDS
#      declaration order; a shard missing the schema-1.5 columns fails
#      loudly at env construction.
#   3. Action head untouched. The 4-dim bounded Box and the delta_ZT=0
#      bit-exact passthrough (DEF-G2) hold with the widened observation.
#   4. R0.4 invariant intact. The verifier feature surface is provably
#      unchanged (no f_ch in the detector).
#
#   Step 0   Sanity: ruff check + ruff format --check on the R1.1
#            surface; ASCII-only source assertion.
#   Step 1   Import discipline: `import ppo_zt_la` stays torch- and
#            gymnasium-free; `import ppo_zt_la.env` stays torch-free.
#   Step 2   R1.1 gates: pytest tests/unit/test_zt_env.py (the extended
#            suite, including TestFchObservation and the config-hash
#            legacy-preservation test).
#   Step 3   R0.4 invariant re-check: pytest
#            test_verifier_surface_frozen.py + the executable
#            check_verifier_surface_frozen.py.
#   Step 4   Neighbor regression sweep (torch-free): test_zt_reward.py,
#            test_pool_stratification.py, test_harness_schema.py.
#
# The whole R1.1 surface is torch-free, so this gate runs identically in
# the coding-agent sandbox and on is-win-14; torch-dependent neighbor
# suites (test_zt_train.py, test_policy_runtime.py, the integration
# smoke) skip cleanly where the stack is absent (PASS/XFAIL/SKIP only).
#
# Usage
# -----
#   bash scripts/infra/validate_sprint_r1_1.sh
#   bash scripts/infra/validate_sprint_r1_1.sh --dry-run   # echo commands
#
# Exit codes
# ----------
#   0  Sprint R1.1 gate green.
#   1  Step 0 sanity (ruff / ASCII) failed.
#   2  Step 1 import-discipline assertion failed.
#   3  A pytest gate (Steps 2-4) or the frozen-surface checker failed.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# ----- CLI flags -------------------------------------------------------------
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            grep '^# ' "$0" | sed 's/^# \?//' | head -55 || true
            exit 0 ;;
        *)
            echo "[validate_sprint_r1_1] unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1 ;;
    esac
done

# ----- Logging helpers -------------------------------------------------------
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validate_sprint_r1_1_${TS}.log"

log() {
    printf '[validate_sprint_r1_1 %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOG_FILE"
}

run() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    return "${PIPESTATUS[0]}"
}

log "Closing the Loop -- Revision Sprint R1.1 include_fch validation"
log "log file: $LOG_FILE"
log "repo:     $REPO_ROOT"
log "dry-run:  $DRY_RUN"

if [[ "${CONDA_DEFAULT_ENV:-}" != "wheatley-csi" ]]; then
    log "WARNING: CONDA_DEFAULT_ENV='${CONDA_DEFAULT_ENV:-<unset>}' (expected 'wheatley-csi'); continuing anyway"
fi

# =============================================================================
# Step 0 -- Sanity (ruff + ASCII)
# =============================================================================
log "Step 0/4 -- sanity (ruff + ASCII)"

declare -a SANITY_TARGETS=(
    src/ppo_zt_la/env.py
    tests/unit/test_zt_env.py
    scripts/infra/validate_sprint_r1_1.sh
)

run python -m ruff check src/ppo_zt_la/env.py tests/unit/test_zt_env.py || {
    log "Step 0 FAILED: ruff check"
    exit 1
}
run python -m ruff format --check src/ppo_zt_la/env.py tests/unit/test_zt_env.py || {
    log "Step 0 FAILED: ruff format"
    exit 1
}

if [[ "$DRY_RUN" -eq 0 ]]; then
    for target in "${SANITY_TARGETS[@]}" configs/ppo/env.yaml; do
        if LC_ALL=C grep -qP '[^\x00-\x7F]' "$target"; then
            log "Step 0 FAILED: non-ASCII bytes in $target"
            exit 1
        fi
    done
    log "Step 0: ASCII-only assertion passed"
fi

# =============================================================================
# Step 1 -- Import discipline (OFFLINE_DEFENSE.md Sec. 0.5)
# =============================================================================
log "Step 1/4 -- import discipline"

if [[ "$DRY_RUN" -eq 0 ]]; then
    if ! python - <<'PYEOF' 2>&1 | tee -a "$LOG_FILE"
import sys

import ppo_zt_la  # noqa: F401

forbidden = [m for m in ("torch", "gymnasium", "sionna") if m in sys.modules]
if forbidden:
    print(f"IMPORT DISCIPLINE FAIL: import ppo_zt_la pulled {forbidden}")
    sys.exit(1)

import ppo_zt_la.env  # noqa: F401

forbidden = [m for m in ("torch", "sionna") if m in sys.modules]
if forbidden:
    print(f"IMPORT DISCIPLINE FAIL: import ppo_zt_la.env pulled {forbidden}")
    sys.exit(1)

print("import discipline OK: ppo_zt_la torch/gym-free; ppo_zt_la.env torch-free")
PYEOF
    then
        log "Step 1 FAILED: import discipline"
        exit 2
    fi
fi

# =============================================================================
# Step 2 -- R1.1 gates (extended env suite)
# =============================================================================
log "Step 2/4 -- Sprint R1.1 env gates (tests/unit/test_zt_env.py)"

run python -m pytest tests/unit/test_zt_env.py -q || {
    log "Step 2 FAILED: extended env suite"
    exit 3
}

# =============================================================================
# Step 3 -- R0.4 invariant re-check (verifier surface frozen)
# =============================================================================
log "Step 3/4 -- R0.4 invariant (verifier surface frozen; no f_ch in the detector)"

run python -m pytest tests/unit/test_verifier_surface_frozen.py -q || {
    log "Step 3 FAILED: frozen-surface pytest gate"
    exit 3
}
run python scripts/infra/check_verifier_surface_frozen.py || {
    log "Step 3 FAILED: check_verifier_surface_frozen.py"
    exit 3
}

# =============================================================================
# Step 4 -- Neighbor regression sweep (torch-free)
# =============================================================================
log "Step 4/4 -- neighbor regression sweep"

run python -m pytest \
    tests/unit/test_zt_reward.py \
    tests/unit/test_pool_stratification.py \
    tests/unit/test_harness_schema.py \
    -q || {
    log "Step 4 FAILED: neighbor regression sweep"
    exit 3
}

log "Sprint R1.1 gate GREEN: default path bit-identical to Run-4; +6 when"
log "enabled (terminal block, FCH_FIELDS order); action head untouched;"
log "verifier surface frozen. Ready for R1.2 (ppo_zt_la_run5.yaml)."
