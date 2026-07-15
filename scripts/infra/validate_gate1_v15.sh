#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Revision Sprint R3.1: Gate-1 v1.5 release harness
# =============================================================================
# Closes Gate 1 (DEFENSE_PEER_REVIEW.md Part IV) over a completed v1.5
# regeneration (regenerate_dataset.sh). Gate 1 must be green BEFORE
# Sprint R3.2 (ASR re-run) dispatches. The five steps, in order:
#
#   Step 1   Shard count == 28,695 under the v1 output root
#            (dataset/wheatley_csi/manifests/v1/), scoped so Gate-0
#            smoke shards can never skew the count.
#   Step 2   Zero git-lfs pointer stubs across the v1 shards (fast
#            head-bytes scan; a stub means 'git lfs pull' was skipped
#            or a partial checkout is masquerading as a release).
#   Step 3   The thirteen dataset acceptance gates:
#            python3 scripts/infra/check_dataset.py <manifest>.
#   Step 4   Full-release f_ch source-family coverage:
#            check_fch_source_coverage.py --full-release over the WHOLE
#            manifest -- every channel carries the six Block 10 columns,
#            AWGN/analytic are exact sentinels, and EVERY RT channel is
#            non-sentinel on the selectivity AND deep-fade axes. This is
#            the per-cell RT regression net a small-N smoke shard misses.
#   Step 5   Freeze the manifest (freeze_v1_release.py) and RECORD the
#            new v1.5 short SHA. Skipped with --skip-freeze. The script
#            then prints the re-pin checklist (dataset/README.md, the
#            frozen-manifest reference) -- adjudication is Ryan's, per
#            the sprint's 'a short count is a hard failure, not a
#            re-pin' discipline.
#
# Usage
# -----
#   bash scripts/infra/validate_gate1_v15.sh
#   bash scripts/infra/validate_gate1_v15.sh --skip-freeze
#   bash scripts/infra/validate_gate1_v15.sh --expected-shards 28695
#   bash scripts/infra/validate_gate1_v15.sh --dry-run   # echo commands
#
# Exit codes
# ----------
#   0  Gate 1 green (SHA recorded unless --skip-freeze).
#   1  Step 1 (shard count) failed.
#   2  Step 2 (LFS pointer stubs) failed.
#   3  Step 3 (dataset acceptance gates) failed.
#   4  Step 4 (full-release f_ch coverage) failed.
#   5  Step 5 (freeze / SHA record) failed.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

V1_ROOT="dataset/wheatley_csi/manifests/v1"
MANIFEST="${V1_ROOT}/manifest.json"

# ----- CLI flags -------------------------------------------------------------
EXPECTED_SHARDS=28695
SKIP_FREEZE=0
DRY_RUN=0

usage() {
    grep '^#' "$0" | sed 's/^# \{0,1\}//' | sed -n '1,60p'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --expected-shards)
            EXPECTED_SHARDS="$2"; shift 2 ;;
        --expected-shards=*)
            EXPECTED_SHARDS="${1#*=}"; shift ;;
        --skip-freeze)
            SKIP_FREEZE=1; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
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

echo "================================================================"
echo "[$(ts)] Gate 1 (Sprint R3.1) -- Wheatley-CSI v1.5 release checks"
echo "[$(ts)] Repo root: ${REPO_ROOT}"
echo "[$(ts)] Manifest:  ${MANIFEST}"
echo "================================================================"

if [[ "${DRY_RUN}" -eq 0 && ! -f "${MANIFEST}" ]]; then
    echo "ERROR: manifest not found at ${MANIFEST}." >&2
    echo "       Run ./regenerate_dataset.sh first." >&2
    exit 1
fi

# ----- Step 1: shard count ----------------------------------------------------
echo ""
echo "[$(ts)] Step 1: shard count == ${EXPECTED_SHARDS} under ${V1_ROOT}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] find ${V1_ROOT} -name '*.h5' | wc -l"
else
    N_SHARDS=$(find "${V1_ROOT}" -name '*.h5' 2>/dev/null | wc -l | tr -d ' ')
    echo "[$(ts)]   found ${N_SHARDS} shard(s)"
    if [[ "${N_SHARDS}" != "${EXPECTED_SHARDS}" ]]; then
        echo "[$(ts)] GATE 1 FAILURE (Step 1): shard count ${N_SHARDS} != ${EXPECTED_SHARDS}." >&2
        echo "       A short count is a hard failure, not a re-pin: salvage via" >&2
        echo "       scripts/infra/build_failed_scenarios_regen_list.py and re-run" >&2
        echo "       the affected phases with --resume." >&2
        exit 1
    fi
fi

# ----- Step 2: zero LFS pointer stubs -----------------------------------------
echo ""
echo "[$(ts)] Step 2: zero git-lfs pointer stubs across v1 shards"
if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] head-bytes scan of ${V1_ROOT}/*.h5 for the LFS pointer signature"
else
    N_STUBS=0
    FIRST_STUB=""
    while IFS= read -r -d '' shard; do
        if head -c 40 "${shard}" | grep -q "^version https://git-lfs" ; then
            N_STUBS=$(( N_STUBS + 1 ))
            if [[ -z "${FIRST_STUB}" ]]; then
                FIRST_STUB="${shard}"
            fi
        fi
    done < <(find "${V1_ROOT}" -name '*.h5' -print0 2>/dev/null)
    echo "[$(ts)]   ${N_STUBS} pointer stub(s) found"
    if [[ "${N_STUBS}" -gt 0 ]]; then
        echo "[$(ts)] GATE 1 FAILURE (Step 2): ${N_STUBS} LFS pointer stub(s);" >&2
        echo "       first: ${FIRST_STUB}" >&2
        echo "       A freshly generated release must contain real HDF5 payloads;" >&2
        echo "       a stub means the tree was partially restored from the LFS" >&2
        echo "       remote instead of regenerated. Run 'git lfs pull' or re-run" >&2
        echo "       the regeneration." >&2
        exit 2
    fi
fi

# ----- Step 3: dataset acceptance gates ----------------------------------------
echo ""
echo "[$(ts)] Step 3: thirteen dataset acceptance gates (check_dataset.py)"
if ! run python3 scripts/infra/check_dataset.py "${MANIFEST}"; then
    echo "[$(ts)] GATE 1 FAILURE (Step 3): check_dataset.py reported a red gate." >&2
    exit 3
fi

# ----- Step 4: full-release f_ch source-family coverage ------------------------
echo ""
echo "[$(ts)] Step 4: full-release f_ch coverage (every RT channel, two axes)"
if ! run python3 scripts/infra/check_fch_source_coverage.py \
        --manifest "${MANIFEST}" \
        --full-release \
        --progress-every 1000; then
    echo "[$(ts)] GATE 1 FAILURE (Step 4): full-release f_ch coverage is red." >&2
    echo "       Adjudicate per DEFENSE_PEER_REVIEW.md Sprint R3.1; a per-cell" >&2
    echo "       RT regression here is exactly what this step exists to catch." >&2
    exit 4
fi

# ----- Step 5: freeze + record the new short SHA -------------------------------
echo ""
if [[ "${SKIP_FREEZE}" -eq 1 ]]; then
    echo "[$(ts)] Step 5: SKIPPED (--skip-freeze). Gate 1 checks are green but"
    echo "       the v1.5 SHA is NOT yet recorded; run freeze_v1_release.py"
    echo "       before Sprint R3.2."
else
    echo "[$(ts)] Step 5: freeze the manifest and record the v1.5 short SHA"
    if ! run python3 scripts/infra/freeze_v1_release.py "${MANIFEST}"; then
        echo "[$(ts)] GATE 1 FAILURE (Step 5): freeze_v1_release.py refused to" >&2
        echo "       stamp (a gate failed, or the manifest is already frozen --" >&2
        echo "       re-cuts require --force by hand, never silently)." >&2
        exit 5
    fi
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        echo ""
        echo "[$(ts)] Release archive(s) on disk:"
        ls -1 "${V1_ROOT}/release/" 2>/dev/null | sed 's/^/         /' || true
    fi
fi

echo ""
echo "================================================================"
if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[$(ts)] GATE 1 DRY-RUN COMPLETE (no verdict; commands echoed only)"
else
    echo "[$(ts)] GATE 1 GREEN (Sprint R3.1)"
fi
echo "================================================================"
echo ""
echo "Adjudication checklist (manual, per the sprint's DoD):"
echo "  [ ] Record the new short SHA in the run log."
echo "  [ ] Re-pin dataset/README.md to the new SHA (v1.4 57942482e4f4 -> v1.5)."
echo "  [ ] Re-pin the frozen-manifest reference consumed by the test harness"
echo "      (the release-archive glob discovers it; confirm one archive only)."
echo "  [ ] Adjudicate any Step-4 WARNINGs (e.g. absent doc-named cdl_a_rt --"
echo "      expected: it contributes zero scenarios to the v1 sweep)."
echo "  [ ] Note: RT n_deep_fade_subcarriers is expected to be structurally"
echo "      zero across urban-canyon shards (R0.2 physics finding, ~1.2 dB"
echo "      max fade vs the 10 dB threshold); downstream gate logic accounts"
echo "      for this -- do not 'fix' it."
echo "  [ ] Proceed to Sprint R3.2 (ASR re-run)."
