#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Revision Sprint R1.2: ppo_zt_la_run5.yaml gate
# =============================================================================
# Validates the Sprint R1.2 deliverable (DEFENSE_PEER_REVIEW.md Phase R1):
# the Run-5 experiment config and its env leaf. The gate proves four
# properties before R1.3 (DQN) builds alongside them:
#
#   1. Run-5 loads and reports its deltas. ppo_zt_la_run5.yaml resolves
#      through load_ppo_config's extends: chain and reports
#      include_fch=True (via the full_ppo_zt_la rung's env_fch.yaml),
#      stratify_channels=True, and n_eval_episodes=64, with the Bug-4
#      pair (n_eval_episodes == max_eval_scenarios) statically
#      consistent.
#   2. Run-4 provenance untouched. ppo_zt_la_run4.yaml still loads
#      unchanged; its full rung still pins env.yaml (include_fch=False);
#      checkpoint stems route under ppo_zt_la_run5__* so Run-4 artifacts
#      are never clobbered.
#   3. One-knob env leaf. env_fch.yaml differs from env.yaml by
#      observation.include_fch (and name) only, and the flag is
#      hash-visible when true (the R1.1 legacy-preservation rule).
#   4. R0.4 invariant intact. The verifier feature surface is provably
#      unchanged (no f_ch in the detector).
#
#   Step 0   Sanity: ruff check + ruff format --check on the R1.2
#            surface; ASCII-only assertion (code + YAML + this script).
#   Step 1   Import discipline: `import ppo_zt_la` stays torch- and
#            gymnasium-free; `import ppo_zt_la.env` stays torch-free.
#   Step 2   R1.2 gates: pytest tests/unit/test_ppo_config_load.py.
#   Step 3   R0.4 invariant re-check: pytest
#            test_verifier_surface_frozen.py + the executable
#            check_verifier_surface_frozen.py.
#   Step 4   Neighbor regression sweep (torch-free): test_zt_env.py,
#            test_pool_stratification.py, test_zt_reward.py.
#
# The whole R1.2 surface is torch-free (load_ppo_config / load_env_config
# are pure yaml + numpy), so this gate runs identically in the
# coding-agent sandbox and on is-win-14; torch-dependent neighbor suites
# (test_zt_train.py trainer half, the integration smoke) skip cleanly
# where the stack is absent (PASS/XFAIL/SKIP only).
#
# Usage
# -----
#   bash scripts/infra/validate_sprint_r1_2.sh
#   bash scripts/infra/validate_sprint_r1_2.sh --dry-run   # echo commands
#
# Exit codes
# ----------
#   0  Sprint R1.2 gate green.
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
            echo "[validate_sprint_r1_2] unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1 ;;
    esac
done

# ----- Logging helpers -------------------------------------------------------
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validate_sprint_r1_2_${TS}.log"

log() {
    printf '[validate_sprint_r1_2 %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOG_FILE"
}

run() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    return "${PIPESTATUS[0]}"
}

log "Closing the Loop -- Revision Sprint R1.2 ppo_zt_la_run5.yaml validation"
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

run python -m ruff check tests/unit/test_ppo_config_load.py || {
    log "Step 0 FAILED: ruff check"
    exit 1
}
run python -m ruff format --check tests/unit/test_ppo_config_load.py || {
    log "Step 0 FAILED: ruff format"
    exit 1
}

declare -a ASCII_TARGETS=(
    tests/unit/test_ppo_config_load.py
    configs/ppo/ppo_zt_la_run5.yaml
    configs/ppo/env_fch.yaml
    scripts/infra/validate_sprint_r1_2.sh
)

if [[ "$DRY_RUN" -eq 0 ]]; then
    for target in "${ASCII_TARGETS[@]}"; do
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
import ppo_zt_la.train  # noqa: F401

forbidden = [m for m in ("torch", "sionna") if m in sys.modules]
if forbidden:
    print(f"IMPORT DISCIPLINE FAIL: import ppo_zt_la.env/.train pulled {forbidden}")
    sys.exit(1)

print("import discipline OK: ppo_zt_la torch/gym-free; env + train torch-free")
PYEOF
    then
        log "Step 1 FAILED: import discipline"
        exit 2
    fi
fi

# =============================================================================
# Step 2 -- R1.2 gates (Run-5 config-load suite)
# =============================================================================
log "Step 2/4 -- Sprint R1.2 config gates (tests/unit/test_ppo_config_load.py)"

run python -m pytest tests/unit/test_ppo_config_load.py -q || {
    log "Step 2 FAILED: Run-5 config-load suite"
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
    tests/unit/test_zt_env.py \
    tests/unit/test_pool_stratification.py \
    tests/unit/test_zt_reward.py \
    -q || {
    log "Step 4 FAILED: neighbor regression sweep"
    exit 3
}

log "Sprint R1.2 gate GREEN: Run-5 loads with include_fch=True /"
log "stratify_channels=True / n_eval_episodes=64 (Bug-4 pair consistent);"
log "Run-4 provenance untouched; env_fch.yaml is a one-knob leaf; verifier"
log "surface frozen. Ready for R1.3 (DQN learner + dqn_run5.yaml)."
