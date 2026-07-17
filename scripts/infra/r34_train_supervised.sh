#!/usr/bin/env bash
# =============================================================================
# r34_train_supervised.sh -- Sprint R3.4 supervised trainer dispatch
# =============================================================================
# The R3.4 training runs on is-win-14 died to kernel-logged segfaults in
# numpy's _multiarray_umath, both on the SAME physical core (core 8), on an
# i9-14900K -- the Raptor Lake Vmin-shift degradation signature. This
# supervisor gets a train-once run COMPLETED on that host without weakening
# any fail-fast:
#
#   1. CORE QUARANTINE -- derives the logical CPUs of the faulting core(s)
#      from sysfs topology and taskset-excludes them from the trainer.
#   2. RESUME-ON-FAULT (PPO) -- dispatches 05 with --resume, so a fault
#      costs at most ppo.checkpoint_every (50) iterations; --resume is the
#      repo's sanctioned crash-recovery path, already excluded from the
#      byte-equality gate. The DQN trainer has no resume by design (short
#      train-once ablation): a DQN fault retries the whole short run.
#   3. HONEST EXIT ACCOUNTING -- ${PIPESTATUS[0]} through the tee, a
#      kernel-journal segfault/MCE capture appended to the attempt log on
#      every fault, and a supervision JSON recording attempts + exit codes
#      + excluded CPUs for the RL_OPTIMIZATION.md pre-registration record
#      (byte-equality is NOT asserted for a run that resumed).
#
# Usage:
#   bash scripts/infra/r34_train_supervised.sh ppo [max_attempts]
#   bash scripts/infra/r34_train_supervised.sh dqn [max_attempts]
#
# Environment overrides:
#   BAD_CORES   space-separated physical core ids to quarantine (default "8")
#   RELEASE     frozen release manifest (default the v1.5 cd0bf4a889c0 path)
#   SHA         dataset short SHA (default cd0bf4a889c0)
#   SEEDS       learner seeds (default 1 -- Run-4 parity, pinned R3.4 step 0)
# =============================================================================
set -uo pipefail

REPO="/home/ryan/closing-the-loop"
WHICH="${1:-}"
MAX_ATTEMPTS="${2:-8}"
BAD_CORES="${BAD_CORES:-8}"
RELEASE="${RELEASE:-dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json}"
SHA="${SHA:-cd0bf4a889c0}"
SEEDS="${SEEDS:-1}"
STAMP="$(date +%Y%m%d_%H%M%S)"

if [ "${WHICH}" != "ppo" ] && [ "${WHICH}" != "dqn" ]; then
    echo "usage: $0 {ppo|dqn} [max_attempts]" >&2
    exit 2
fi

cd "${REPO}"
# shellcheck disable=SC1091
source "${REPO}/wheatley-csi/bin/activate"
export PYTHONPATH="${REPO}/src"
mkdir -p logs

# ---- core quarantine: physical core id -> logical CPU exclusion ------------
declare -a EXCLUDE=()
for core in ${BAD_CORES}; do
    for topo in /sys/devices/system/cpu/cpu*/topology/core_id; do
        if [ "$(cat "${topo}")" = "${core}" ]; then
            cpu="${topo#/sys/devices/system/cpu/cpu}"
            EXCLUDE+=("${cpu%%/*}")
        fi
    done
done
ALLOWED=""
n_cpus="$(nproc --all)"
for ((c = 0; c < n_cpus; c++)); do
    skip=0
    for e in "${EXCLUDE[@]:-}"; do [ "${c}" = "${e}" ] && skip=1; done
    [ "${skip}" -eq 0 ] && ALLOWED="${ALLOWED:+${ALLOWED},}${c}"
done
if [ -z "${ALLOWED}" ]; then
    echo "[supervise] ERROR: quarantine excluded every CPU; check BAD_CORES=${BAD_CORES}" >&2
    exit 1
fi
echo "[supervise] quarantined physical core(s) ${BAD_CORES} -> logical CPUs [${EXCLUDE[*]:-none}]"
echo "[supervise] trainer pinned to CPUs: ${ALLOWED}"
NO_TURBO="$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo '?')"
echo "[supervise] intel_pstate no_turbo=${NO_TURBO} (1 recommended on this host until RMA:"
echo "            echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo)"

# ---- trainer command --------------------------------------------------------
if [ "${WHICH}" = "ppo" ]; then
    CMD=(python3 scripts/05_train_ppo_zt_la.py --manifest "${RELEASE}"
        --config configs/ppo/ppo_zt_la_run5.yaml --variant full_ppo_zt_la
        --seeds "${SEEDS}" --resume --dataset-short-sha "${SHA}")
    NOTE="resume-on-fault via .last.pt (checkpoint_every=50; byte-equality not asserted if attempts > 1)"
else
    CMD=(python3 scripts/05b_train_dqn.py --manifest "${RELEASE}"
        --config configs/ppo/dqn_run5.yaml --variant all
        --seeds "${SEEDS}" --dataset-short-sha "${SHA}")
    NOTE="no resume by design (short train-once ablation); a fault retries the whole run"
fi
echo "[supervise] ${WHICH}: ${NOTE}"

# ---- supervised attempts -----------------------------------------------------
attempts=0
rc=1
declare -a EXIT_CODES=()
while [ "${attempts}" -lt "${MAX_ATTEMPTS}" ]; do
    attempts=$((attempts + 1))
    LOG="logs/r34_${WHICH}_attempt${attempts}_${STAMP}.log"
    echo "[supervise] attempt ${attempts}/${MAX_ATTEMPTS} -> ${LOG}"
    taskset -c "${ALLOWED}" "${CMD[@]}" 2>&1 | tee "${LOG}"
    rc="${PIPESTATUS[0]}"
    EXIT_CODES+=("${rc}")
    if [ "${rc}" -eq 0 ]; then
        echo "[supervise] attempt ${attempts} completed cleanly (exit 0)."
        break
    fi
    echo "[supervise] attempt ${attempts} FAILED (exit ${rc}; 139=SIGSEGV 137=SIGKILL 132=SIGILL)."
    {
        echo "==== kernel journal (last 10 min) at fault, attempt ${attempts} ===="
        journalctl -k --since "-10 min" 2>/dev/null | grep -iE "segfault|trap|mce|machine check" || echo "(no kernel fault lines readable)"
    } >> "${LOG}"
    sleep 3
done

# ---- supervision record (pre-registration provenance) ------------------------
RECORD="logs/r34_${WHICH}_supervision_${STAMP}.json"
{
    printf '{\n'
    printf '  "attempts": %s,\n' "${attempts}"
    printf '  "exit_codes": [%s],\n' "$(IFS=,; echo "${EXIT_CODES[*]}")"
    printf '  "final_exit": %s,\n' "${rc}"
    printf '  "quarantined_cores": "%s",\n' "${BAD_CORES}"
    printf '  "excluded_logical_cpus": "%s",\n' "${EXCLUDE[*]:-}"
    printf '  "allowed_cpus": "%s",\n' "${ALLOWED}"
    printf '  "no_turbo": "%s",\n' "${NO_TURBO}"
    printf '  "resume_used": %s,\n' "$([ "${WHICH}" = "ppo" ] && [ "${attempts}" -gt 1 ] && echo true || echo false)"
    printf '  "byte_equality_asserted": %s,\n' "$([ "${attempts}" -eq 1 ] && echo true || echo false)"
    printf '  "seeds": %s,\n' "${SEEDS}"
    printf '  "dataset_short_sha": "%s",\n' "${SHA}"
    printf '  "trainer": "%s"\n' "${WHICH}"
    printf '}\n'
} > "${RECORD}"
echo "[supervise] supervision record -> ${RECORD} (cite it in RL_OPTIMIZATION.md)"

if [ "${rc}" -ne 0 ]; then
    echo "[supervise] TRAINING FAILED after ${attempts} attempt(s). Do not proceed to eval."
    echo "[supervise] If faults persist with the core quarantined and turbo off, this host"
    echo "            cannot carry the run: move to another machine or adjudicate the CUDA port."
    exit 1
fi
echo "[supervise] ${WHICH} training COMPLETE after ${attempts} attempt(s)."
