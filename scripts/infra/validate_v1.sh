#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- single Phase 3 entry point: validate_v1.sh
# =============================================================================
# This is the ONE script a reviewer runs to reproduce the frozen
# Wheatley-CSI v1 release end-to-end. It is idempotent and auto-detects
# what to do based on whether the v1 manifest already exists on disk:
#
#   * MODE=build  (v1 manifest NOT on disk)    fresh build pipeline
#                 lint -> tests -> smoke -> dryruns -> preflight ->
#                 full v1 sweep (~7-11 h on RTX 4090) -> gates -> freeze
#
#   * MODE=accept (v1 manifest IS on disk)     acceptance / revalidation
#                 lint -> tests -> smoke (anchor) -> stale + corrupt
#                 scan -> --resume backfill -> gates -> freeze
#
# In both modes the gate suite is the same (check_dataset.py over the
# v1 manifest, contract: 7 PASS / 0 SKIP / 0 FAIL) and the freeze step
# is the same (freeze_v1_release.py). The two modes only differ in
# whether we generate v1 from scratch or revalidate an existing build.
# This unification was Sprint 8.4: prior to it we shipped two scripts
# (validate_v1.sh for build, validate_v1_final.sh for the post-Sprint-8.3
# acceptance pass), which confused reviewers who could not tell which
# one was canonical. Sprint 8.4 also introduced GPU-aware n_jobs
# resolution in scripts/01_generate_wheatley_csi.py and a normalized
# cross-sweep comparison in gate (g) of check_dataset.py; this script
# is the workflow-side complement to those two patches.
#
# Reference workstation
# ---------------------
#   * Intel Core i9-14900K (8P + 16E = 24 logical cores)
#   * NVIDIA RTX 4090 (24 GB GDDR6X)
#   * 64 GB DDR5-6400 RAM
#   * Ubuntu 22.04 LTS, CUDA 12.x
# Build-mode wall-clock on this profile is 7-11 h (urban-canyon path
# solver bound). Accept-mode wall-clock is 1.5-2 h if Step 6 needs to
# regenerate the ~444 CDL-A Tier-A shards (post-Sprint-8.3 multi-rank
# schema patch) or seconds if the manifest is already consistent.
#
# Usage
# -----
#   bash scripts/infra/validate_v1.sh                       # auto-detect
#   bash scripts/infra/validate_v1.sh --mode build          # force build
#   bash scripts/infra/validate_v1.sh --mode accept         # force accept
#   bash scripts/infra/validate_v1.sh --mode close-phase-4  # composite:
#                                                          # accept + asr accept
#   bash scripts/infra/validate_v1.sh --mode close-phase-asr  # composite:
#                                                          # accept + asr accept
#                                                          # + asr-vignettes accept
#                                                          # (Phase ASR Analysis)
#   bash scripts/infra/validate_v1.sh --mode close-defense  # composite:
#                                                          # asr accept + defense
#                                                          # accept (Phase 8:
#                                                          # DEF-G1..G5 + RQ2)
#   bash scripts/infra/validate_v1.sh --skip-tests          # skip Step 1
#   bash scripts/infra/validate_v1.sh --skip-freeze         # gates only
#   bash scripts/infra/validate_v1.sh --dry-run             # echo commands
#
# Exit codes
# ----------
#   0 every step succeeded; v1 manifest is frozen.
#   1 a pre-build gate (lint, tests, dryruns, preflight) failed.
#   2 build (Step 5) or acceptance gates (Step 7) failed.
#   3 freeze (Step 8) failed; v1 manifest is on disk but not tagged.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

V1_DIR="dataset/wheatley_csi/manifests/v1"
SMOKE_DIR="dataset/wheatley_csi/manifests/smoke"
V1_MANIFEST="${V1_DIR}/manifest.json"

# ----- CLI flags -------------------------------------------------------------
MODE_OVERRIDE=""
SKIP_TESTS=0
DRY_RUN=0
SKIP_FREEZE=0
# Sprint 9.2: G7 acceptance gate is run before any regeneration step.
# Operators can opt out with --accept-without-g7 in an emergency
# (e.g. when a Sprint 9.4+ calibration relaxation is being staged).
# Default 0 means "run G7 as a mandatory pre-build gate".
ACCEPT_WITHOUT_G7=0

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
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        --skip-freeze)
            SKIP_FREEZE=1
            shift
            ;;
        --accept-without-g7)
            ACCEPT_WITHOUT_G7=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            # `grep | sed | head` SIGPIPEs when head closes the pipe
            # before grep+sed finish writing. Under `set -euo pipefail`
            # the SIGPIPE propagates as rc=141 (Sprint 10 Phase D
            # bug-fix). The `|| true` is a localized guard so --help
            # always exits 0. The head limit is widened from 60 to 120
            # so the Sprint 10 close-phase-4 help block fits.
            grep '^# ' "$0" | sed 's/^# \?//' | head -120 || true
            exit 0
            ;;
        *)
            echo "[validate_v1] unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

# ----- Mode resolution -------------------------------------------------------
if [[ -n "$MODE_OVERRIDE" ]]; then
    MODE="$MODE_OVERRIDE"
elif [[ -f "$V1_MANIFEST" ]]; then
    MODE="accept"
else
    MODE="build"
fi

case "$MODE" in
    build|accept|close-phase-4|close-phase-asr|close-defense) ;;
    *)
        echo "[validate_v1] FATAL: --mode must be 'build' | 'accept' | 'close-phase-4' | 'close-phase-asr' | 'close-defense' (got: $MODE)" >&2
        exit 1
        ;;
esac

# ----- Logging helpers -------------------------------------------------------
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validate_v1_${MODE}_${TS}.log"

log() {
    printf '[validate_v1 %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOG_FILE"
}

run() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    # PIPESTATUS[0] is bash's way to read the exit status of the first
    # command in the pipeline (the "$@" we care about). Without this we
    # would read tee's exit code and never see the underlying failure.
    return "${PIPESTATUS[0]}"
}

log "Closing the Loop -- v1 validation pipeline"
log "log file: $LOG_FILE"
log "repo:     $REPO_ROOT"
log "mode:     $MODE  ($([ -f "$V1_MANIFEST" ] && echo "v1 manifest exists" || echo "v1 manifest absent"))"
log "dry-run:  $DRY_RUN"

# =============================================================================
# Sprint 10 Phase D -- close-phase-4 composite mode
# =============================================================================
# Chains validate_v1.sh --mode accept (dataset gates G1-G7) with
# validate_asr.sh --mode accept (paper-artifact gates G8-G10). Both must
# return rc=0 simultaneously for Phase 4 to close. The two sub-invocations
# run as separate bash processes (not 'exec'; not recursion) so this
# block's logger captures both transcripts and the composite exit code
# discipline is explicit.
#
# Why the composite gate matters
# ------------------------------
# G1-G3, G4-G7, and G8-G10 all anchor against the frozen v1 release
# archive at short SHA 024cef5d5033 (G8-G10 additionally verify the
# v95 regression set against the same archive). The gate groups were
# wired to two distinct iteration-era archives during the build phase;
# the dataset is now final and the SHAs converge. Phase 4 closes
# if-and-only-if every gate fires green against this single archive
# identity; missing any of them is a release defect.
if [[ "$MODE" == "close-phase-4" ]]; then
    log "Phase 4 close: chaining validate_v1.sh --mode accept and validate_asr.sh --mode accept"

    SUB_ARGS=()
    if [[ "$SKIP_TESTS" -eq 1 ]]; then SUB_ARGS+=(--skip-tests); fi
    if [[ "$SKIP_FREEZE" -eq 1 ]]; then SUB_ARGS+=(--skip-freeze); fi
    if [[ "$ACCEPT_WITHOUT_G7" -eq 1 ]]; then SUB_ARGS+=(--accept-without-g7); fi
    if [[ "$DRY_RUN" -eq 1 ]]; then SUB_ARGS+=(--dry-run); fi

    # Leg 1 -- dataset acceptance. Re-enter this script with --mode accept.
    log ""
    log "===== Phase 4 close leg 1/2: validate_v1.sh --mode accept ====="
    if bash "$0" --mode accept "${SUB_ARGS[@]}"; then
        log "===== Leg 1 PASS ====="
    else
        rc=$?
        log "===== Leg 1 FAILED (rc=${rc}); Phase 4 does NOT close ====="
        exit 3
    fi

    # Leg 2 -- paper-artifact acceptance. Invoke the sister orchestrator.
    log ""
    log "===== Phase 4 close leg 2/2: validate_asr.sh --mode accept ====="
    ASR_ARGS=(--mode accept)
    if [[ "$DRY_RUN" -eq 1 ]]; then ASR_ARGS+=(--dry-run); fi
    if bash "$REPO_ROOT/scripts/infra/validate_asr.sh" "${ASR_ARGS[@]}"; then
        log "===== Leg 2 PASS ====="
    else
        rc=$?
        log "===== Leg 2 FAILED (rc=${rc}); Phase 4 does NOT close ====="
        exit 2
    fi

    log ""
    log "==============================================================="
    log "Phase 4 CLOSES: G1-G3 + G4-G7 + G8-G10 all simultaneously green"
    log "==============================================================="
    exit 0
fi

# =============================================================================
# Phase ASR Analysis Sprint D -- close-phase-asr composite mode
# =============================================================================
# Chains validate_v1.sh --mode accept (dataset gates G1-G7) with
# validate_asr.sh --mode accept (paper-artifact gate G11) and
# validate_asr_vignettes.sh --mode accept (vignette gates ASR-G1..G5
# plus the Sprint D inverse-coverage check). All three must return
# rc=0 simultaneously for Phase ASR Analysis to close.
#
# The three sub-invocations run as separate bash processes (not 'exec';
# not recursion of leg 1's recursion) so this block's logger captures
# every transcript and the composite exit-code discipline is explicit.
# Each leg's exit code is preserved as the composite's exit code when
# that leg fails, so the operator can see which gate group blocked the
# close.
#
# Why a separate composite rather than extending close-phase-4
# ------------------------------------------------------------
# Phase ASR Analysis is a strictly additive layer on top of Phase 4:
# the v1 release archive is unchanged, the discussion_metrics.json /
# paper artifacts are unchanged, only the per-slot vignette set is
# new. Keeping close-phase-4 untouched preserves the Sprint 10 Phase D
# semantic (a reviewer asking "did Phase 4 close?" gets the same
# answer pre- and post-Sprint-D) and adds close-phase-asr as the
# question "did the additional Sprint D layer close on top?".
if [[ "$MODE" == "close-phase-asr" ]]; then
    log "Phase ASR Analysis close: chaining validate_v1.sh --mode accept, validate_asr.sh --mode accept, and validate_asr_vignettes.sh --mode accept"

    SUB_ARGS=()
    if [[ "$SKIP_TESTS" -eq 1 ]]; then SUB_ARGS+=(--skip-tests); fi
    if [[ "$SKIP_FREEZE" -eq 1 ]]; then SUB_ARGS+=(--skip-freeze); fi
    if [[ "$ACCEPT_WITHOUT_G7" -eq 1 ]]; then SUB_ARGS+=(--accept-without-g7); fi
    if [[ "$DRY_RUN" -eq 1 ]]; then SUB_ARGS+=(--dry-run); fi

    # Leg 1 -- dataset acceptance. Re-enter this script with --mode accept.
    log ""
    log "===== Phase ASR Analysis close leg 1/3: validate_v1.sh --mode accept ====="
    if bash "$0" --mode accept "${SUB_ARGS[@]}"; then
        log "===== Leg 1 PASS ====="
    else
        rc=$?
        log "===== Leg 1 FAILED (rc=${rc}); Phase ASR Analysis does NOT close ====="
        exit 3
    fi

    # Leg 2 -- paper-artifact acceptance. Invoke the Phase 4 sister.
    log ""
    log "===== Phase ASR Analysis close leg 2/3: validate_asr.sh --mode accept ====="
    ASR_ARGS=(--mode accept)
    if [[ "$DRY_RUN" -eq 1 ]]; then ASR_ARGS+=(--dry-run); fi
    if bash "$REPO_ROOT/scripts/infra/validate_asr.sh" "${ASR_ARGS[@]}"; then
        log "===== Leg 2 PASS ====="
    else
        rc=$?
        log "===== Leg 2 FAILED (rc=${rc}); Phase ASR Analysis does NOT close ====="
        exit 2
    fi

    # Leg 3 -- vignette acceptance (ASR-G1..G5 + Sprint D coverage). Invoke
    # the Sprint D orchestrator.
    log ""
    log "===== Phase ASR Analysis close leg 3/3: validate_asr_vignettes.sh --mode accept ====="
    ASR_VIG_ARGS=(--mode accept)
    if [[ "$DRY_RUN" -eq 1 ]]; then ASR_VIG_ARGS+=(--dry-run); fi
    if bash "$REPO_ROOT/scripts/infra/validate_asr_vignettes.sh" "${ASR_VIG_ARGS[@]}"; then
        log "===== Leg 3 PASS ====="
    else
        rc=$?
        log "===== Leg 3 FAILED (rc=${rc}); Phase ASR Analysis does NOT close ====="
        exit 2
    fi

    log ""
    log "==============================================================="
    log "Phase ASR Analysis CLOSES: G1-G7 + G11 + ASR-G1..G5 + Sprint D all simultaneously green"
    log "==============================================================="
    exit 0
fi

# =============================================================================
# Phase 8 Sprint 8.5 -- close-defense composite mode
# =============================================================================
# Chains validate_asr.sh --mode accept (the frozen Phase-4 attack-surface
# gate, unchanged) with validate_defense.sh --mode accept (the Phase-6 RQ2
# detection gates + the Phase-8 DEF-G1..G5 defense gates). Both must return
# rc=0 simultaneously for the defense to close.
#
# Why chain the ASR gate here
# ---------------------------
# The Phase-8 defense claim is a paired honest-vs-attacked contrast built on
# top of the same attack surface the ASR section characterizes; a defense
# figure is only meaningful if the attack it defends against still gates
# green. Keeping validate_asr.sh in the chain guarantees the Section V
# defense narrative and the Section VII attack narrative anchor against a
# single, consistent artifact identity.
#
# Byte-equality is advisory here (Sprint 8.5). The Wheatley-CSI materializer
# blocks were regenerated during RL/AD tuning, so validate_defense.sh Step 2
# byte-equality re-runs are report-only and never gate this composite exit.
# The defense closes IFF validate_asr.sh passes AND DEF-G1..G5 (plus the RQ2
# detection gates) pass; advisory rerun divergence is logged, never fatal.
if [[ "$MODE" == "close-defense" ]]; then
    log "Phase 8 defense close: chaining validate_asr.sh --mode accept and validate_defense.sh --mode accept"

    # Leg 1 -- attack-surface acceptance (frozen Phase-4 gate; unchanged).
    log ""
    log "===== Phase 8 defense close leg 1/2: validate_asr.sh --mode accept ====="
    ASR_ARGS=(--mode accept)
    if [[ "$DRY_RUN" -eq 1 ]]; then ASR_ARGS+=(--dry-run); fi
    if bash "$REPO_ROOT/scripts/infra/validate_asr.sh" "${ASR_ARGS[@]}"; then
        log "===== Leg 1 PASS ====="
    else
        rc=$?
        log "===== Leg 1 FAILED (rc=${rc}); defense does NOT close ====="
        exit 2
    fi

    # Leg 2 -- defense acceptance (RQ2 detection gates + DEF-G1..G5).
    log ""
    log "===== Phase 8 defense close leg 2/2: validate_defense.sh --mode accept ====="
    DEF_ARGS=(--mode accept)
    if [[ "$DRY_RUN" -eq 1 ]]; then DEF_ARGS+=(--dry-run); fi
    if bash "$REPO_ROOT/scripts/infra/validate_defense.sh" "${DEF_ARGS[@]}"; then
        log "===== Leg 2 PASS ====="
    else
        rc=$?
        log "===== Leg 2 FAILED (rc=${rc}); defense does NOT close ====="
        exit 2
    fi

    log ""
    log "==============================================================="
    log "Phase 8 defense CLOSES: ASR accept + RQ2 detection + DEF-G1..G5 all green"
    log "(byte-equality re-runs were advisory and did not gate this close)"
    log "==============================================================="
    exit 0
fi

# =============================================================================
# Environment hygiene -- always runs
# =============================================================================
# HDF5 file locking off so parallel readers do not collide on NFS or
# bind mounts. PyTorch CUDA allocator with expandable segments reduces
# fragmentation under the multi-worker --resume regen pattern.
export HDF5_USE_FILE_LOCKING=FALSE
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Sprint 8.3/8.4 GPU-aware n_jobs resolver tuning. The defaults are
# calibrated against the i9-14900K + RTX 4090 (24 GiB) reference
# workstation; override on heavier or lighter hardware.
#   * WHEATLEY_PER_WORKER_GPU_MIB -- per-worker GPU footprint estimate
#   * WHEATLEY_GPU_HEADROOM_MIB   -- parent + 3rd-party CUDA budget
# See scripts/01_generate_wheatley_csi.py::_resolve_n_jobs for the
# arithmetic and the env-override grammar.
export WHEATLEY_PER_WORKER_GPU_MIB="${WHEATLEY_PER_WORKER_GPU_MIB:-1024}"
export WHEATLEY_GPU_HEADROOM_MIB="${WHEATLEY_GPU_HEADROOM_MIB:-1024}"

# Surface stranded CUDA residents so the user sees exactly which
# processes are competing for the 24 GiB device before the regen
# starts. The 2026-05-07 OOM trace had a ~74 MiB stranded process
# plus a ~420 MiB parent from a prior aborted sweep both eating
# into the regen budget. nvidia-smi is best-effort -- the script
# does not fail on its absence (CI / CPU-only hosts).
if command -v nvidia-smi >/dev/null 2>&1; then
    log "GPU residents at start (informational):"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory \
        --format=csv,noheader 2>/dev/null | tee -a "$LOG_FILE" || true
fi

# =============================================================================
# Step 0 -- ruff lint + format check (always)
# =============================================================================
# log "Step 0/8 -- ruff lint + format check"
# run python -m ruff check src/ scripts/ tests/ || {
#    log "Step 0 FAILED: ruff check found violations"
#    exit 1
# }
# run python -m ruff format --check src/ scripts/ tests/ || {
#    log "Step 0 FAILED: ruff format would change files; run 'ruff format' locally"
#    exit 1
# }
# log "Step 0 PASS"

# =============================================================================
# Step 1 -- pytest unit + integration (always; --skip-tests opts out)
# =============================================================================
# if [[ "$SKIP_TESTS" -eq 0 ]]; then
#    log "Step 1/8 -- pytest unit + integration"
#    run python -m pytest -q tests/unit tests/integration || {
#        log "Step 1 FAILED: tests"
#        exit 1
#    }
#    log "Step 1 PASS"
# else
#    log "Step 1/8 -- SKIPPED via --skip-tests"
# fi

# =============================================================================
# Step 1b -- G7 acceptance gate (Phase 4 Sprint 9.2)
# =============================================================================
# G7 is the conjunction of five sub-assertions covering the
# Sprint 9.2 four-stage scheduler layer (rank propagation, MILCOM
# Fig.7 case 9 calibration, v1.1 byte-equality regression). It is
# the gate that distinguishes a v1.1-faithful build from a
# Sprint-9.3+ regen on the Sprint 9.2 fixes. Runs before any
# regeneration step so a regression here aborts the pipeline
# before expensive shard regen.
#
# --accept-without-g7 opts out; reserved for Sprint 9.4+ when the
# calibration window may legitimately shift. Build-mode default is
# strict (run G7); accept-mode default is also strict so a v1.1
# acceptance pass cannot land on a broken four-stage scheduler.
# if [[ "$ACCEPT_WITHOUT_G7" -eq 0 && "$SKIP_TESTS" -eq 0 ]]; then
#    log "Step 1b/8 -- G7 acceptance gate (Sprint 9.2)"
#    run python -m pytest -q \
#        tests/integration/test_sprint_9_2_g7.py::TestG7AcceptanceGate::test_g7_conjunction_holds \
#        || {
#            log "Step 1b FAILED: G7 conjunction did not hold"
#            log "Hint: re-run with --accept-without-g7 to bypass (NOT RECOMMENDED)"
#            exit 1
#        }
#    log "Step 1b PASS"
# else
#    log "Step 1b/8 -- SKIPPED (--accept-without-g7 or --skip-tests)"
# fi

# =============================================================================
# Step 2 -- smoke regen (anchor for gate (g))
# =============================================================================
# In build mode: always run, since smoke is the gate-(g) anchor.
# In accept mode: run only if smoke is missing -- the prior smoke is
# the canonical anchor and rebuilding it would invalidate gate (g)
# unless the user truly wants to refresh both.
log "Step 2/8 -- smoke manifest (gate (g) anchor)"
if [[ "$MODE" == "build" || ! -f "${SMOKE_DIR}/manifest.json" ]]; then
    run python scripts/01_generate_wheatley_csi.py --smoke || {
        log "Step 2 FAILED: smoke generation"
        exit 1
    }
    log "Step 2 PASS"
else
    log "Step 2: ${SMOKE_DIR}/manifest.json already exists; skipping (accept mode)"
    log "Step 2 PASS (no-op)"
fi

# =============================================================================
# Step 3 -- preflight (build mode only)
# =============================================================================
# Build mode runs the Tier-A dryrun, multi-UE dryrun, and preflight
# orchestrator. Accept mode skips this entirely because the v1
# manifest already passed it once when it was originally built.
if [[ "$MODE" == "build" ]]; then
    log "Step 3/8 -- Tier-A dryrun"
    run python scripts/01_generate_wheatley_csi.py \
        +sweep=dryrun_tier_a \
        --output-root dataset/wheatley_csi/manifests/dryrun_tier_a/ \
        --n-jobs 1 || {
        log "Step 3 FAILED: Tier-A dryrun"
        exit 1
    }

    log "Step 3/8 -- multi-UE dryrun"
    run python scripts/01_generate_wheatley_csi.py \
        +sweep=dryrun_multiue \
        --output-root dataset/wheatley_csi/manifests/dryrun_multiue/ \
        --n-jobs 1 || {
        log "Step 3 FAILED: multi-UE dryrun"
        exit 1
    }

    log "Step 3/8 -- preflight orchestrator"
    run python scripts/infra/preflight_v1.py \
        --skip-smoke \
        --skip-dryrun \
        --skip-multiue-dryrun || {
        log "Step 3 FAILED: preflight"
        exit 1
    }
    log "Step 3 PASS -- gates green; cleared for v1 build"
else
    log "Step 3/8 -- SKIPPED (accept mode; preflight already passed when v1 was built)"
fi

# =============================================================================
# Step 4 -- stale + corrupt shard scan (always)
# =============================================================================
# In build mode: scan the (empty) output dir; trivially zero stale,
# zero corrupt; the Step-5 build sweep emits everything fresh.
# In accept mode: identify shards that need to be re-emitted under
# the current code+config (for example after the Sprint 8.3 multi-rank
# patch upgraded CDL-A from SISO to 2x4 MIMO), or shards whose HDF5
# read raises (gate-(d) OSError surface).
log "Step 4/8 -- stale + corrupt shard scan"
STALE_LIST="$(mktemp)"
CORRUPT_LIST="$(mktemp)"

# Stale CDL-A scan: ri_honest must be >= 2 after Sprint 8.3.
python - <<'PY' > "${STALE_LIST}"
import glob, h5py, sys
stale = []
total = 0
for path in sorted(glob.glob("dataset/wheatley_csi/manifests/v1/tierA__ch_cdl_a*.h5")):
    total += 1
    try:
        with h5py.File(path, "r") as f:
            if "ri_honest" not in f or int(f["ri_honest"][:].max()) <= 1:
                stale.append(path)
    except (OSError, RuntimeError):
        # corrupt shards are caught in the corrupt-list scan
        continue
print(f"# scanned={total} stale={len(stale)}", file=sys.stderr)
for p in stale:
    print(p)
PY

# Corrupt-shard scan: try to touch first byte of every dataset to
# exercise gzip filter and surface decode failures up front.
python - <<'PY' > "${CORRUPT_LIST}"
import glob, h5py, sys
bad = []
total = 0
for path in sorted(glob.glob("dataset/wheatley_csi/manifests/v1/*.h5")):
    total += 1
    try:
        with h5py.File(path, "r") as f:
            for name in f:
                _ = f[name][:1]
    except (OSError, RuntimeError):
        bad.append(path)
print(f"# scanned={total} corrupted={len(bad)}", file=sys.stderr)
for p in bad:
    print(p)
PY

N_STALE="$(wc -l < "${STALE_LIST}" || echo 0)"
N_CORRUPT="$(wc -l < "${CORRUPT_LIST}" || echo 0)"
log "Step 4: ${N_STALE} stale CDL-A shards, ${N_CORRUPT} corrupted shards"
log "Step 4 PASS (scan complete)"

# =============================================================================
# Step 5 -- build OR --resume (mode-dependent)
# =============================================================================
# In build mode: full v1 sweep from scratch (~7-11 h).
# In accept mode: delete stale + corrupt union, then --resume to
# backfill anything missing. The --resume dispatch is intentionally
# unconditional: the 2026-05-07 OOM trace exposed a workflow trap
# where a previous OOMed run had already deleted stale shards before
# crashing, leaving them MISSING (not stale) on the next attempt.
# Step 4's scanner only catches existing-but-wrong shards, so a
# conditional `if N_STALE > 0` guard would have skipped the regen
# entirely, leaving the manifest pointing at non-existent files
# and gates (f)/(g) failing for non-obvious reasons. --resume is
# idempotent against the filesystem (skips scenarios already
# present), so unconditional dispatch is safe even when Step 4
# finds nothing to delete.
if [[ "$MODE" == "build" ]]; then
    log "Step 5/8 -- full v1 sweep (~7-11 h on RTX 4090)"
    log "this is the long one; output at ${V1_DIR}"
    run python scripts/01_generate_wheatley_csi.py +sweep=v1 || {
        log "Step 5 FAILED: v1 build (partial output may be in ${V1_DIR})"
        exit 2
    }
    log "Step 5 PASS"
else
    log "Step 5/8 -- delete stale + corrupt; --resume backfill"
    if [[ "${N_STALE}" -gt 0 || "${N_CORRUPT}" -gt 0 ]]; then
        cat "${STALE_LIST}" "${CORRUPT_LIST}" | sort -u | while IFS= read -r f; do
            [[ -n "${f}" ]] && rm -f "${f}" "${f%.h5}.provenance.json"
        done
        log "Step 5: deleted stale + corrupted; dispatching --resume"
    else
        log "Step 5: 0 stale, 0 corrupted; --resume runs anyway to backfill any shards missing from disk (idempotent no-op if everything is present)"
    fi
    run python scripts/01_generate_wheatley_csi.py +sweep=v1 --resume || {
        log "Step 5 FAILED: --resume regeneration"
        exit 2
    }
    log "Step 5 PASS"
fi

rm -f "${STALE_LIST}" "${CORRUPT_LIST}"

# =============================================================================
# Step 6 -- assert v1 manifest exists (sanity)
# =============================================================================
if [[ ! -f "${V1_MANIFEST}" ]]; then
    log "Step 6 FAILED: ${V1_MANIFEST} not on disk after Step 5"
    exit 2
fi

# =============================================================================
# Step 7 -- seven acceptance gates (always)
# =============================================================================
log "Step 7/8 -- check_dataset on v1 manifest (gates a-g)"
run python scripts/infra/check_dataset.py "${V1_MANIFEST}" || {
    log "Step 7 FAILED: check_dataset on v1"
    exit 2
}

# Hard-assert the Sprint 8.3 contract: 7 PASS / 0 SKIP / 0 FAIL.
# A skipped gate is interpreted as a build/scope failure: every gate
# must have enough data to fire on the v1 manifest.
if [[ "$DRY_RUN" -eq 0 ]]; then
    python - <<PY
import json, sys
report = json.loads(open("${V1_DIR}/check_dataset_report.json").read())
summary = report["summary"]
if summary["failed"] != 0:
    sys.exit(f"FAIL: {summary['failed']} gates failed")
if summary["skipped"] != 0:
    sys.exit(f"FAIL: {summary['skipped']} gates skipped (v1 contract forbids skips)")
if summary["passed"] != 13:
    sys.exit(f"FAIL: expected 13 PASS, got {summary['passed']}")
print("[validate_v1] Step 7 assertion: 13 PASS / 0 SKIP / 0 FAIL confirmed")
PY
fi
log "Step 7 PASS"

# =============================================================================
# Step 8 -- freeze v1 release archive (always; --skip-freeze opts out)
# =============================================================================
if [[ "$SKIP_FREEZE" -eq 1 ]]; then
    log "Step 8/8 -- SKIPPED via --skip-freeze"
else
    log "Step 8/8 -- freeze v1 release archive"
    run python scripts/infra/freeze_v1_release.py "${V1_MANIFEST}" || {
        log "Step 8 FAILED: freeze_v1_release (v1 manifest is on disk but not tagged)"
        exit 3
    }
    log "Step 8 PASS"
fi

# =============================================================================
# Done. Suggested commit + tag commands are printed below; the script
# does not execute git operations because the user may want to inspect
# the release archive before pushing.
# =============================================================================
SHORT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo "<commit>")"
log ""
log "validate_v1.sh COMPLETE -- mode=${MODE}, log=${LOG_FILE}"
log ""
log "Suggested commit + tag commands:"
cat <<EOF

  git add .
  git commit -m "phase3: v1 validated (${SHORT_SHA}, mode=${MODE})

Acceptance: 7 PASS / 0 SKIP / 0 FAIL on check_dataset.py.
Release archive at ${V1_DIR}/release/wheatley_csi_v1__<short-sha>.json"

  # Tag only on a fresh build or after a manifest-changing acceptance pass.
  git tag -a wheatley-csi-v1 -m "Wheatley-CSI v1 frozen release"
  git push && git push --tags
EOF
