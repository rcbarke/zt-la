#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Revision Sprint R3.1: sandbox validation gate
# =============================================================================
# Validates the Sprint R3.1 SANDBOX deliverables (DEFENSE_PEER_REVIEW.md
# Phase R3): the v1.5 regeneration driver, the Gate-1 orchestrator, and
# the --full-release mode of the f_ch source-coverage checker. R3.1
# itself is a [HOST] sprint -- the ~7-9 h regeneration and the real
# Gate-1 adjudication run on is-win-14 -- so this gate proves the
# driver/gate code is green on small-N fixtures before dispatch:
#
#   Step 0   Sanity: ruff check + ruff format --check on the R3.1
#            surface; ASCII-only assertion (code + shell); bash -n on
#            both shell deliverables.
#   Step 1   Coverage-checker gates: pytest
#            tests/unit/test_fch_full_release_coverage.py (the new
#            Gate-1 semantics) + tests/unit/test_fch_source_coverage.py
#            (the R0.4 smoke semantics, proven UNCHANGED).
#   Step 2   Driver static assertions: the Phase-0 clear block is
#            ACTIVE, version strings say v1.5, the expected-shard
#            constant is 28,695, and the count is scoped to the v1
#            output root (never a repo-wide find).
#   Step 3   Gate-1 orchestrator round trip: validate_gate1_v15.sh
#            --dry-run echoes all five steps without touching disk.
#
# Usage
# -----
#   bash scripts/infra/validate_sprint_r3_1.sh
#   bash scripts/infra/validate_sprint_r3_1.sh --dry-run   # echo commands
#
# Exit codes
# ----------
#   0  Sprint R3.1 sandbox gate green.
#   1  Step 0 sanity (ruff / ASCII / bash -n) failed.
#   2  Step 1 pytest gates failed.
#   3  Step 2 driver static assertions failed.
#   4  Step 3 Gate-1 dry-run round trip failed.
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
            grep '^#' "$0" | sed 's/^# \{0,1\}//' | sed -n '1,45p'; exit 0 ;;
        *)
            echo "ERROR: unknown flag: $1" >&2
            exit 64 ;;
    esac
done

ts() { date '+%Y-%m-%d %H:%M:%S'; }

run() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] $*"
        return 0
    fi
    "$@"
}

R31_SURFACE=(
    "regenerate_dataset.sh"
    "scripts/infra/validate_gate1_v15.sh"
    "scripts/infra/validate_sprint_r3_1.sh"
    "scripts/infra/check_fch_source_coverage.py"
    "tests/unit/test_fch_full_release_coverage.py"
)

echo "================================================================"
echo "[$(ts)] Sprint R3.1 sandbox validation gate"
echo "================================================================"

# ----- Step 0: sanity ---------------------------------------------------------
echo ""
echo "[$(ts)] Step 0: ruff + ASCII + bash -n on the R3.1 surface"

if ! run ruff check \
        scripts/infra/check_fch_source_coverage.py \
        tests/unit/test_fch_full_release_coverage.py; then
    echo "[$(ts)] FAILURE (Step 0): ruff check red." >&2
    exit 1
fi
if ! run ruff format --check \
        scripts/infra/check_fch_source_coverage.py \
        tests/unit/test_fch_full_release_coverage.py; then
    echo "[$(ts)] FAILURE (Step 0): ruff format --check red." >&2
    exit 1
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
    for f in "${R31_SURFACE[@]}"; do
        if LC_ALL=C grep -q -P '[^\x00-\x7F]' "$f"; then
            echo "[$(ts)] FAILURE (Step 0): non-ASCII byte(s) in $f." >&2
            exit 1
        fi
    done
    echo "[$(ts)]   ASCII-only: OK (${#R31_SURFACE[@]} files)"
    for f in regenerate_dataset.sh scripts/infra/validate_gate1_v15.sh; do
        if ! bash -n "$f"; then
            echo "[$(ts)] FAILURE (Step 0): bash -n red on $f." >&2
            exit 1
        fi
    done
    echo "[$(ts)]   bash -n: OK"
fi

# ----- Step 1: pytest gates ----------------------------------------------------
echo ""
echo "[$(ts)] Step 1: coverage-checker gates (full-release + R0.4 regression)"
if ! run python3 -m pytest \
        tests/unit/test_fch_full_release_coverage.py \
        tests/unit/test_fch_source_coverage.py \
        -q; then
    echo "[$(ts)] FAILURE (Step 1): a coverage-checker pytest gate is red." >&2
    exit 2
fi

# ----- Step 2: driver static assertions ----------------------------------------
echo ""
echo "[$(ts)] Step 2: v1.5 driver static assertions"
if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] grep assertions on regenerate_dataset.sh"
else
    fail_step2() {
        echo "[$(ts)] FAILURE (Step 2): $1" >&2
        exit 3
    }
    grep -q 'Wheatley-CSI v1.5 full dataset regeneration' regenerate_dataset.sh \
        || fail_step2 "driver header does not say v1.5"
    grep -q 'wheatley_csi_v1_5_regen.log' regenerate_dataset.sh \
        || fail_step2 "master log path is not the v1.5 path"
    grep -q '^EXPECTED_SHARDS=28695$' regenerate_dataset.sh \
        || fail_step2 "EXPECTED_SHARDS constant is not 28695"
    grep -q '^rm -rf dataset/wheatley_csi/v1$' regenerate_dataset.sh \
        || fail_step2 "Phase-0 clear (dataset/wheatley_csi/v1) is not ACTIVE"
    grep -q '^rm -rf dataset/wheatley_csi/manifests/v1$' regenerate_dataset.sh \
        || fail_step2 "Phase-0 clear (manifests/v1) is not ACTIVE"
    grep -q 'find dataset/wheatley_csi/manifests/v1 -name' regenerate_dataset.sh \
        || fail_step2 "shard count is not scoped to the v1 output root"
    grep -q 'validate_gate1_v15.sh' regenerate_dataset.sh \
        || fail_step2 "driver next-steps do not hand off to Gate 1"
    echo "[$(ts)]   driver static assertions: OK"
fi

# ----- Step 3: Gate-1 dry-run round trip ----------------------------------------
echo ""
echo "[$(ts)] Step 3: validate_gate1_v15.sh --dry-run round trip"
if ! run bash scripts/infra/validate_gate1_v15.sh --dry-run; then
    echo "[$(ts)] FAILURE (Step 3): Gate-1 dry-run round trip red." >&2
    exit 4
fi

echo ""
echo "================================================================"
echo "[$(ts)] Sprint R3.1 sandbox gate GREEN"
echo "================================================================"
echo ""
echo "Host handoff (is-win-14, wheatley-csi env):"
echo "  1. Confirm Gate 0 is green:  bash scripts/infra/validate_gate0_fch.sh"
echo "  2. Dispatch the regeneration (overnight):"
echo "       nohup ./regenerate_dataset.sh > /dev/null 2>&1 & disown"
echo "  3. Close Gate 1:             bash scripts/infra/validate_gate1_v15.sh"
