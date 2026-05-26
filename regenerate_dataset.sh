#!/usr/bin/env bash
# =============================================================================
# regenerate_dataset.sh -- Wheatley-CSI v1.2 full dataset regeneration
# =============================================================================
# Clears the v1 dataset and manifests, then regenerates all ~28,695 scenarios
# in two phases:
#   * PHY blocks (AWGN, TDL-C/D, CDL-A) at --n-jobs 12 -- fast PHY shards
#   * RT blocks (urban_canyon_multiue, urban_canyon_multiue_mimo) at --n-jobs 4
#     -- lower parallelism because Dr.Jit JIT-cache pressure crashed at higher
#     parallelism in the prior salvage attempt.
#
# Expected wall-clock on RTX 4090 + i9-14900K reference workstation: ~7-9 hours.
# All four phase logs land in /tmp/regen_<phase>.log plus a master log at
# /tmp/wheatley_csi_v1_2_regen.log; the master log captures the timestamps and
# final summary so the morning review is a single tail/grep away.
#
# Usage (from repo root):
#   ./regenerate_dataset.sh
#
# Disowning for unattended overnight runs (caller's responsibility):
#   nohup ./regenerate_dataset.sh > /dev/null 2>&1 &
#   disown
# =============================================================================

set -uo pipefail
# Deliberately NOT set -e: we want each phase to attempt to run independently
# so a failure in one phase (e.g. an OOM in the heavy RT block) does not
# strand the others. Per-phase exit codes are captured in BLOCK_EXIT and
# surfaced in the final summary.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

# -- Sanity gates ------------------------------------------------------------

if [[ ! -f configs/sweep/v1.yaml ]]; then
    echo "ERROR: configs/sweep/v1.yaml not found. Run from repo root." >&2
    exit 1
fi

if [[ ! -f scripts/01_generate_wheatley_csi.py ]]; then
    echo "ERROR: scripts/01_generate_wheatley_csi.py not found." >&2
    exit 1
fi

if [[ "${CONDA_DEFAULT_ENV:-}" != "wheatley-csi" ]]; then
    echo "WARNING: conda env 'wheatley-csi' is not active." >&2
    echo "         CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-<unset>}" >&2
    echo "         If torch / sionna / SALAD are not on the path, the regen" >&2
    echo "         will fail. Continuing in 10 seconds; Ctrl-C to abort." >&2
    sleep 10
fi

MASTER_LOG="/tmp/wheatley_csi_v1_2_regen.log"
# Tee all subsequent output to the master log while keeping stdout/stderr on
# the terminal. This composes with the per-phase tees so each phase's log
# also exists standalone in /tmp.
exec > >(tee -a "${MASTER_LOG}") 2>&1

ts() { date '+%Y-%m-%d %H:%M:%S'; }

echo "================================================================"
echo "[$(ts)] Wheatley-CSI v1.2 full regeneration starting"
echo "[$(ts)] Repo root:  ${REPO_ROOT}"
echo "[$(ts)] Master log: ${MASTER_LOG}"
echo "================================================================"

# -- Phase 0: clear v1 -------------------------------------------------------
# RB: Uncommenting these lines will wipe the v1 dataset. Be careful.

#echo ""
#echo "[$(ts)] Phase 0: clearing v1 dataset and manifests"
#rm -rf dataset/wheatley_csi/v1
#rm -rf dataset/wheatley_csi/manifests/v1
#echo "[$(ts)]   cleared."

# -- Per-phase exit-code tracking --------------------------------------------

declare -A BLOCK_EXIT
declare -A BLOCK_DURATION

run_phase() {
    local label="$1"        # short label for the summary table
    local description="$2"  # human-readable description
    local logfile="$3"      # per-phase log path
    shift 3
    local cmd=( "$@" )

    echo ""
    echo "----------------------------------------------------------------"
    echo "[$(ts)] Phase: ${description}"
    echo "[$(ts)]   command: ${cmd[*]}"
    echo "[$(ts)]   logfile: ${logfile}"
    echo "----------------------------------------------------------------"

    local t_start
    t_start=$(date +%s)

    # Run the python dispatch and tee to the per-phase log. PIPESTATUS[0]
    # is the python exit code; tee always returns 0 unless the FS is full.
    "${cmd[@]}" 2>&1 | tee "${logfile}"
    local rc=${PIPESTATUS[0]}

    local t_end
    t_end=$(date +%s)
    local elapsed=$(( t_end - t_start ))
    local hms
    hms=$(printf '%dh%02dm%02ds' $((elapsed/3600)) $(((elapsed%3600)/60)) $((elapsed%60)))

    BLOCK_EXIT[${label}]="${rc}"
    BLOCK_DURATION[${label}]="${hms}"

    echo "[$(ts)]   ${label} exit=${rc} elapsed=${hms}"
}

# -- Phase 1: PHY-only blocks (--n-jobs 12) ----------------------------------

# AWGN  (~5,625 scenarios -- single-antenna, fastest of the PHY blocks)
run_phase "awgn" "AWGN PHY block (~5,625 scenarios)" "/tmp/regen_awgn.log" \
    python3 scripts/01_generate_wheatley_csi.py \
        --sweep v1 --n-jobs 12 \
        --scenario-filter "ch_awgn"

# TDL-C + TDL-D  (~11,550 scenarios -- 2x2 stochastic fading)
# --resume folds the AWGN shards back into the manifest with their on-disk
# SHA-256s, so this phase only dispatches the TDL scenarios.
run_phase "tdl" "TDL-C + TDL-D PHY block (~11,550 scenarios)" "/tmp/regen_tdl.log" \
    python3 scripts/01_generate_wheatley_csi.py \
        --sweep v1 --n-jobs 12 --resume \
        --scenario-filter "ch_tdl"

# CDL-A  (~4,620 scenarios -- 2x4 clustered-delay)
# "ch_cdl_a" matches both cdl_a and cdl_a_rt; the latter is registered but
# contributes 0 scenarios to v1 (reserved for SRK-RT integration), so this
# filter is effectively cdl_a only.
run_phase "cdl" "CDL-A PHY block (~4,620 scenarios)" "/tmp/regen_cdl.log" \
    python3 scripts/01_generate_wheatley_csi.py \
        --sweep v1 --n-jobs 12 --resume \
        --scenario-filter "ch_cdl_a"

# -- Phase 2: RT block (--n-jobs 4) ------------------------------------------

# Urban canyon (rank-1 + rank-2 MIMO sibling, ~6,900 scenarios combined).
# Lower --n-jobs because Sionna RT's path solver + Dr.Jit JIT cache crashed
# at --n-jobs 14 in the prior salvage. 4 workers fit comfortably in 24 GiB
# even at the heavy over-report tail.
run_phase "rt" "urban_canyon RT block (~6,900 scenarios)" "/tmp/regen_rt.log" \
    python3 scripts/01_generate_wheatley_csi.py \
        --sweep v1 --n-jobs 4 --resume \
        --scenario-filter "ch_urban_canyon"

# -- Final summary -----------------------------------------------------------

echo ""
echo "================================================================"
echo "[$(ts)] Wheatley-CSI v1.2 regeneration complete"
echo "================================================================"

echo ""
echo "Per-phase status:"
printf "  %-5s  %-8s  %-10s  %s\n" "phase" "exit" "duration" "logfile"
for block in awgn tdl cdl rt; do
    code="${BLOCK_EXIT[${block}]:-?}"
    elapsed="${BLOCK_DURATION[${block}]:-?}"
    status_word="OK"
    if [[ "${code}" != "0" ]]; then
        status_word="FAILED(${code})"
    fi
    printf "  %-5s  %-8s  %-10s  /tmp/regen_%s.log\n" \
        "${block}" "${status_word}" "${elapsed}" "${block}"
done

echo ""
N_SHARDS=$(find dataset/wheatley_csi -name '*.h5' 2>/dev/null | wc -l | tr -d ' ')
echo "Total HDF5 shards on disk: ${N_SHARDS}"
echo "Expected (post-Sprint-9.6): 28,695"
if [[ "${N_SHARDS}" -lt 28695 ]]; then
    DIFF=$(( 28695 - N_SHARDS ))
    echo "  -> short by ${DIFF} shards; investigate phase failures above"
elif [[ "${N_SHARDS}" -gt 28695 ]]; then
    DIFF=$(( N_SHARDS - 28695 ))
    echo "  -> over by ${DIFF} shards; v1.yaml may have drifted post-clear"
fi

# Surface per-scenario FAILED lines that the harness emits inside a block
# (these are individual shards that failed without crashing the whole block).
N_FAILED=$(grep -c '\[wheatley-csi\] FAILED' "${MASTER_LOG}" 2>/dev/null || true)
if [[ "${N_FAILED}" -gt 0 ]]; then
    echo ""
    echo "WARNING: ${N_FAILED} individual scenario(s) failed inside a block."
    echo "Salvage them via scripts/infra/build_failed_scenarios_regen_list.py"
    echo "First few:"
    grep '\[wheatley-csi\] FAILED' "${MASTER_LOG}" 2>/dev/null | head -5
fi

echo ""
echo "Next steps:"
echo "  1. Validate the manifest:"
echo "       python3 scripts/infra/check_dataset.py \\"
echo "           dataset/wheatley_csi/manifests/v1/manifest.json"
echo "  2. Re-anchor gates (b) and (j) against post-fix data"
echo "     (operating points shifted from the v1.1 bugged values)."
echo "  3. Run the RQ1 attack-impact emitters and re-render Figures 6-10."
echo ""
echo "Logs preserved:"
echo "  Master:  ${MASTER_LOG}"
echo "  Phases:  /tmp/regen_{awgn,tdl,cdl,rt}.log"
echo ""

# Exit code reflects whether any phase failed -- useful for nohup-wrapped runs
# whose stdout is discarded.
ANY_FAILED=0
for block in awgn tdl cdl rt; do
    if [[ "${BLOCK_EXIT[${block}]:-1}" != "0" ]]; then
        ANY_FAILED=1
    fi
done
exit ${ANY_FAILED}
