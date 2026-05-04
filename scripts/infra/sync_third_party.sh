#!/usr/bin/env bash
# =============================================================================
# Closing the Loop — third_party/ submodule helper
# =============================================================================
#
# Initializes (or refreshes) the four git submodules under third_party/.
# This is a *thin* wrapper around `git submodule update --init --recursive`
# that exists for two reasons:
#
#   1. So docs and verify_environment.py can point at one canonical command.
#   2. So `--rebuild` and `--dry-run` are available without remembering the
#      multi-step deinit / sync / update sequence.
#
# What `.gitmodules` declares (source of truth for what gets initialized):
#     third_party/salad                       NVlabs/salad
#     third_party/sionna                      NVlabs/sionna
#     third_party/sionna-rk                   NVlabs/sionna-rk
#     third_party/aerial-cuda-accelerated-ran NVIDIA/aerial-cuda-accelerated-ran
#
# Pinned commits live in the parent repo's tree, not in this script. Run
# `git submodule status` to see what each submodule is currently pinned to.
#
# Usage:
#     bash scripts/infra/sync_third_party.sh                  # init/update all
#     bash scripts/infra/sync_third_party.sh salad sionna     # subset only
#     bash scripts/infra/sync_third_party.sh --rebuild        # deinit + reinit
#     bash scripts/infra/sync_third_party.sh --dry-run        # show, do not run
#
# Exit codes:
#     0  success
#     1  unrecognized argument
#     2  not inside a git working tree
#     3  submodule update failed
# -----------------------------------------------------------------------------

set -Eeuo pipefail

readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
REBUILD=0
DRY_RUN=0
SUBSET=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rebuild) REBUILD=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help)
            sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --*)
            echo "Unknown flag: $1" >&2
            exit 1
            ;;
        *)
            # Treat as a submodule name fragment, e.g. "salad" or
            # "third_party/salad". We expand to a full path below.
            SUBSET+=("$1")
            shift
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
log() {
    printf '\033[36m[sync_third_party]\033[0m %s\n' "$*" >&2
}

run() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '  + %s\n' "$*" >&2
    else
        "$@"
    fi
}

# Resolve subset entries to full submodule paths under third_party/.
# Accepts "salad", "third_party/salad", or "./third_party/salad".
resolve_paths() {
    local out=()
    for name in "${SUBSET[@]}"; do
        case "${name}" in
            third_party/*) out+=("${name}") ;;
            ./third_party/*) out+=("${name#./}") ;;
            *)             out+=("third_party/${name}") ;;
        esac
    done
    printf '%s\n' "${out[@]}"
}

# -----------------------------------------------------------------------------
# Pre-flight
# -----------------------------------------------------------------------------
cd "${REPO_ROOT}"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "FAIL: ${REPO_ROOT} is not inside a git working tree." >&2
    echo "      submodules require git metadata. Clone the repo with:" >&2
    echo "        git clone --recurse-submodules <url>" >&2
    exit 2
fi

log "repo root  : ${REPO_ROOT}"
[[ "${DRY_RUN}" -eq 1 ]] && log "DRY RUN — no changes will be made"

# Build the path list — either user-specified subset or all submodules.
if [[ ${#SUBSET[@]} -gt 0 ]]; then
    mapfile -t TARGETS < <(resolve_paths)
    log "targets    : ${TARGETS[*]}"
else
    TARGETS=()
    log "targets    : all submodules under third_party/"
fi

# -----------------------------------------------------------------------------
# Rebuild path: deinit each target so the next update re-fetches.
# -----------------------------------------------------------------------------
if [[ "${REBUILD}" -eq 1 ]]; then
    log "--rebuild requested: deinit before re-init"
    if [[ ${#TARGETS[@]} -gt 0 ]]; then
        run git submodule deinit -f "${TARGETS[@]}"
    else
        # `git submodule deinit -f --all` removes work-tree contents for
        # every submodule; subsequent update repopulates them.
        run git submodule deinit -f --all
    fi
fi

# -----------------------------------------------------------------------------
# Update — the only step that actually populates third_party/.
# -----------------------------------------------------------------------------
log "running git submodule update --init --recursive"
if [[ ${#TARGETS[@]} -gt 0 ]]; then
    if ! run git submodule update --init --recursive -- "${TARGETS[@]}"; then
        echo "FAIL: submodule update failed" >&2
        exit 3
    fi
else
    if ! run git submodule update --init --recursive; then
        echo "FAIL: submodule update failed" >&2
        exit 3
    fi
fi

# -----------------------------------------------------------------------------
# Final status — useful sanity check after a sync.
# -----------------------------------------------------------------------------
if [[ "${DRY_RUN}" -ne 1 ]]; then
    log "current pins (git submodule status):"
    git submodule status | sed 's/^/  /' >&2
fi

log "done. Run \`python scripts/infra/verify_environment.py\` to gate-check."
