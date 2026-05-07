#!/usr/bin/env bash
# =============================================================================
# Phase 3 Sprint 8.3 -- final v1 validation, freeze, and acceptance workflow
# =============================================================================
# Single command-line workflow that closes Phase 3. The seven Sprint 7
# acceptance gates must produce 7 PASS / 0 SKIP / 0 FAIL on the v1
# manifest before the freeze step runs. Every step exits non-zero on
# failure; ``set -euo pipefail`` ensures a halt at the first failed
# step so the overnight wall-clock is not burned past a real defect.
#
# Pre-conditions
# --------------
# 1. The Sprint 8.3 patch set has been applied:
#      * configs/channels/cdl_a.yaml       (2x4 MIMO + ue_rank: 2)
#      * src/feedback/csi_report.py        (rank kwarg on report())
#      * src/attacks/injector.py           (rank kwarg on __call__())
#      * src/harness/offline_runner.py     (rank threaded through step
#                                           and run_offline)
#      * scripts/01_generate_wheatley_csi.py (reads ue_rank from YAML,
#                                             passes through both paths)
#      * scripts/infra/check_dataset.py    (gates c/d/g logic fixes)
#      * tests/integration/test_check_dataset.py (fixture updates)
# 2. The v1 sweep has been generated previously
#    (dataset/wheatley_csi/manifests/v1/manifest.json exists).
# 3. The pyenv-managed wheatley-csi virtualenv is active.
#
# Order of operations
# -------------------
# Step 0:  Sanity. Confirm the patches landed and the unit tests still pass.
# Step 1:  Materialize the smoke manifest (gate (g) anchor).
# Step 2:  Identify stale CDL-A Tier-A shards (ri_honest=1 instead of 2).
# Step 3:  Identify any HDF5-corrupted shards (gate (d) OSError surface).
# Step 4:  Regenerate the union of stale + corrupted shards via --resume.
# Step 5:  Run the seven acceptance gates. Halt if any FAIL.
# Step 6:  Freeze v1 release archive.
# Step 7:  Commit + tag.
# =============================================================================

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "${REPO_ROOT}"
export HDF5_USE_FILE_LOCKING=FALSE

# -----------------------------------------------------------------------------
# GPU memory hygiene for the Step-4 CDL-A regen.
# -----------------------------------------------------------------------------
# Sprint 8.3 upgraded CDL-A from 1x1 SISO to 2x4 MIMO + ue_rank=2.
# The Step-4 --resume dispatch ships a uniformly-heavy CDL-A set
# (Step 2 routinely flags ~444/444 stale shards), which inflates
# the per-worker GPU footprint past what the historical
# n_jobs=-1==all-logical-CPUs default can host on a 24 GiB device.
# The script now auto-resolves n_jobs against torch.cuda.mem_get_info()
# (see scripts/01_generate_wheatley_csi.py::_resolve_n_jobs); the env
# vars below tune that resolver for the reference workstation
# (i9-14900K + RTX 4090, 24 GiB) and reduce allocator fragmentation.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export WHEATLEY_PER_WORKER_GPU_MIB="${WHEATLEY_PER_WORKER_GPU_MIB:-1024}"
export WHEATLEY_GPU_HEADROOM_MIB="${WHEATLEY_GPU_HEADROOM_MIB:-1024}"

# Surface any stale CUDA residents up front. The 2026-05-07 OOM trace
# captured a ~74 MiB stranded process plus a ~420 MiB parent from a
# prior aborted sweep; both consumed budget that the regen needed.
# nvidia-smi is best-effort -- the script does not fail on its absence
# (CI / CPU-only hosts).
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[validate_v1] GPU residents at start (informational):"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory \
    --format=csv,noheader 2>/dev/null || true
fi

V1_DIR="dataset/wheatley_csi/manifests/v1"
SMOKE_DIR="dataset/wheatley_csi/manifests/smoke"
V1_MANIFEST="${V1_DIR}/manifest.json"

if [[ ! -f "${V1_MANIFEST}" ]]; then
  echo "[validate_v1] FATAL: ${V1_MANIFEST} not found. Run the v1 sweep first."
  exit 2
fi

# -----------------------------------------------------------------------------
# Step 0 -- sanity. Patched files are syntactically valid and unit tests pass.
# -----------------------------------------------------------------------------
echo "[validate_v1] Step 0: lint + unit tests for patched files"
# Ruff is Python-only -- YAML files (cdl_a.yaml, cdl_a_rt.yaml) are NOT
# included here. Validate the YAML separately with PyYAML.
ruff check scripts/infra/check_dataset.py \
           src/feedback/csi_report.py \
           src/attacks/injector.py \
           src/harness/offline_runner.py \
           scripts/01_generate_wheatley_csi.py
ruff format --check scripts/infra/check_dataset.py \
           src/feedback/csi_report.py \
           src/attacks/injector.py \
           src/harness/offline_runner.py \
           scripts/01_generate_wheatley_csi.py
python -c "import yaml; yaml.safe_load(open('configs/channels/cdl_a.yaml'))"
python -c "import yaml; yaml.safe_load(open('configs/channels/cdl_a_rt.yaml'))"
python -m pytest -q tests/integration/test_check_dataset.py
python -m pytest -q tests/unit/test_csi_report.py     # confirm rank kwarg compatibility
python -m pytest -q tests/unit/test_attacks_ri.py     # confirm RI attack still works
echo "[validate_v1] Step 0: OK"

# -----------------------------------------------------------------------------
# Step 1 -- materialize the smoke manifest. gate (g) auto-anchors against it.
# -----------------------------------------------------------------------------
echo "[validate_v1] Step 1: smoke manifest (gate (g) anchor)"
if [[ ! -f "${SMOKE_DIR}/manifest.json" ]]; then
  python scripts/01_generate_wheatley_csi.py --smoke
else
  echo "[validate_v1] Step 1: ${SMOKE_DIR}/manifest.json already exists; skipping"
fi
echo "[validate_v1] Step 1: OK"

# -----------------------------------------------------------------------------
# Step 2 -- identify stale Tier-A CDL-A shards (ri_honest=1 under old
# SISO harness; ri_honest must be 2 after the Sprint 8.3 patch).
# Sprint 8.3 added ue_rank: 2 to cdl_a.yaml; any CDL-A shard whose
# ri_honest column maxes at 1 was generated against the pre-patch
# harness and must be regenerated.
# -----------------------------------------------------------------------------
echo "[validate_v1] Step 2: identify stale CDL-A Tier-A shards"
STALE_LIST="$(mktemp)"
python - <<'PY' > "${STALE_LIST}"
import glob, h5py, sys
from pathlib import Path

stale = []
total = 0
for path in sorted(glob.glob("dataset/wheatley_csi/manifests/v1/tierA__ch_cdl_a*.h5")):
    total += 1
    try:
        with h5py.File(path, "r") as f:
            if "ri_honest" not in f:
                stale.append(path)
                continue
            if int(f["ri_honest"][:].max()) <= 1:
                stale.append(path)
    except (OSError, RuntimeError):
        # corrupt shards are caught in Step 3
        continue
print(f"# scanned={total} stale={len(stale)}", file=sys.stderr)
for p in stale:
    print(p)
PY
N_STALE="$(wc -l < "${STALE_LIST}")"
echo "[validate_v1] Step 2: ${N_STALE} stale CDL-A shards flagged"

# -----------------------------------------------------------------------------
# Step 3 -- identify HDF5-corrupted shards. Run the gate-(d) helper in a
# scan-only pass so we get the bad shards listed up front rather than
# discovering them mid-acceptance.
# -----------------------------------------------------------------------------
echo "[validate_v1] Step 3: scan for HDF5-corrupted shards"
CORRUPT_LIST="$(mktemp)"
python - <<'PY' > "${CORRUPT_LIST}"
import glob, h5py, sys
from pathlib import Path

bad = []
total = 0
for path in sorted(glob.glob("dataset/wheatley_csi/manifests/v1/*.h5")):
    total += 1
    try:
        with h5py.File(path, "r") as f:
            for name in f:
                _ = f[name][:1]   # touch first byte to exercise gzip filter
    except (OSError, RuntimeError) as exc:
        bad.append((path, type(exc).__name__, str(exc)))
print(f"# scanned={total} corrupted={len(bad)}", file=sys.stderr)
for p, _kind, _msg in bad:
    print(p)
PY
N_CORRUPT="$(wc -l < "${CORRUPT_LIST}")"
echo "[validate_v1] Step 3: ${N_CORRUPT} corrupted shards flagged"

# -----------------------------------------------------------------------------
# Step 4 -- regenerate. Delete the union of stale + corrupted shards,
# then re-run the v1 sweep with --resume so missing scenarios materialize.
#
# IMPORTANT: this step runs unconditionally. The 2026-05-07 OOM trace
# exposed a workflow trap: when a previous attempt deletes stale shards
# and then OOMs mid-regen, those shards become MISSING (not stale) on
# the next attempt. Step 2's scanner only catches existing-but-wrong
# shards, so it would silently report 0 stale and a conditional
# "if N_STALE > 0" guard would skip the regen entirely, leaving the
# manifest pointing at files that no longer exist on disk and gates
# (f)/(g) failing for non-obvious reasons. ``--resume`` is idempotent
# against the filesystem (it skips scenarios whose shard + provenance
# files are already present), so an unconditional dispatch is safe even
# when Step 2 finds nothing to delete.
# Estimated wall-clock for the CDL-A regen on RTX 4090: 1.5-2 h based on
# Sprint 5.5 dryrun extrapolation; full no-op resume returns in seconds.
# -----------------------------------------------------------------------------
echo "[validate_v1] Step 4: regenerate stale + corrupted shards"
if [[ "${N_STALE}" -gt 0 || "${N_CORRUPT}" -gt 0 ]]; then
  cat "${STALE_LIST}" "${CORRUPT_LIST}" | sort -u | while IFS= read -r f; do
    [[ -n "${f}" ]] && rm -f "${f}" "${f%.h5}.provenance.json"
  done
  echo "[validate_v1] Step 4: deleted stale + corrupted; dispatching --resume sweep"
else
  echo "[validate_v1] Step 4: 0 stale, 0 corrupted; dispatching --resume sweep anyway to backfill any shards missing from disk (idempotent no-op if everything is present)"
fi
python scripts/01_generate_wheatley_csi.py +sweep=v1 --resume
echo "[validate_v1] Step 4: OK"

rm -f "${STALE_LIST}" "${CORRUPT_LIST}"

# -----------------------------------------------------------------------------
# Step 5 -- run the seven acceptance gates. Sprint 8.3 contract is
# 7 PASS / 0 SKIP / 0 FAIL. The exit code of check_dataset.py is
# non-zero on any FAIL; set -e propagates the failure.
# -----------------------------------------------------------------------------
echo "[validate_v1] Step 5: seven acceptance gates"
python scripts/infra/check_dataset.py "${V1_MANIFEST}"
echo "[validate_v1] Step 5: OK"

# Sanity: assert the report has 0 skipped + 0 failed.
python - <<PY
import json
report = json.loads(open("${V1_DIR}/check_dataset_report.json").read())
summary = report["summary"]
assert summary["failed"] == 0, f"{summary['failed']} gates failed"
assert summary["skipped"] == 0, f"{summary['skipped']} gates skipped (Sprint 8.3 forbids skips)"
assert summary["passed"] == 7, f"expected 7 PASS, got {summary['passed']}"
print(f"[validate_v1] Step 5 assertion: 7 PASS / 0 SKIP / 0 FAIL confirmed")
PY

# -----------------------------------------------------------------------------
# Step 6 -- freeze. Writes the release archive at
# ${V1_DIR}/release/wheatley_csi_v1__<short-sha>.json
# -----------------------------------------------------------------------------
echo "[validate_v1] Step 6: freeze v1 release archive"
python scripts/infra/freeze_v1_release.py "${V1_MANIFEST}"
echo "[validate_v1] Step 6: OK"

# -----------------------------------------------------------------------------
# Step 7 -- commit + tag. The git operations are deferred to the
# user (they may want to inspect the release archive first).
# This step prints the suggested commands rather than executing
# them; remove the heredoc-quoting and the leading 'echo' to make
# the script self-driving.
# -----------------------------------------------------------------------------
SHORT_SHA="$(git rev-parse --short HEAD)"
echo
echo "[validate_v1] Step 7: suggested commit + tag commands:"
cat <<EOF

  git add .

  git commit -m "phase3: v1 frozen (3381 scenarios, 7 PASS / 0 SKIP / 0 FAIL)

Acceptance gates after Sprint 8.3 multi-rank wiring:
  (a) Boccuzzi RUE          PASS  rue_sched ~0.41 in v1 band [0.38,0.50]
  (b) directional signatures PASS  3-channel paired-bootstrap green
  (c) RI tampering          PASS  rank-perturbation coverage >= 0.90 on
                                   Tier-A ri_inflate.strength=3 shards
                                   (CDL-A ue_rank=2 multi-rank +
                                    AWGN/TDL ue_rank=1 SISO)
  (d) HARQ tampering        PASS  p=0.25 vs p=0.05 MCS divergence > 0
  (e) Jain fairness         PASS  Tier-A multi-UE PF allocator
  (f) manifest checksum     PASS  3381 / 3381 SHA-256 match
  (g) bit equality          PASS  smoke anchor at manifests/smoke/

Sprint 8.3 multi-rank wiring (gate c):
  - configs/channels/cdl_a.yaml: 1x1 SISO -> 2x4 MIMO with ue_rank: 2
  - src/feedback/csi_report.py::HonestCSIReport.report() now accepts
    rank=int kwarg; default 1 preserves Tier-B byte-equivalence
  - src/attacks/injector.py::AttackInjector.__call__() forwards rank
  - src/harness/offline_runner.py::step() passes rank to injector;
    run_offline() accepts rank and stamps onto the constructed
    UEContext (was hardcoded 1)
  - scripts/01_generate_wheatley_csi.py reads ue_rank from channel
    YAML in both single-UE and multi-UE execution paths

Sprint 8.2 selector fixes (gates c, d): the original implementations
filtered on strength values that were dB-era placeholders or
proposal-only. Updated to match the production grids in
configs/attacks/{ri_inflate,harq_tamper}.yaml.

Sprint 8.3 gate hardening: gates (c), (d), (g) now FAIL (not SKIP)
on missing-data conditions that the v1 acceptance contract forbids.
The auto-anchor for gate (g) discovers the smoke manifest at the
canonical sibling path."

  git tag -a wheatley-csi-v1 -m "Wheatley-CSI v1 frozen release

3381 scenarios across the v1.yaml ablation cube:
  Tier A:           1872 single-UE   (CDL-A 2x4 MIMO ue_rank=2;
                                       AWGN/TDL SISO ue_rank=1)
  Tier A multi-UE:   136 (urban-canyon 4-vehicle scene)
  Tier B:           1305 SRK-online-eligible (SISO single-UE)
  Tier dryrun_*:    covered by preflight workflow

Acceptance: 7 PASS / 0 SKIP / 0 FAIL on check_dataset.py.

Phase 4 prerequisites met:
  - multi-rank Tier-A traces for CSI-verifier RI-plausibility head
  - structurally-perturbed RI / PMI columns on every ri_inflate /
    pmi_randomize Tier-A shard
  - HARQ-tampered traces across the full p_flip strength grid
  - 5-seed Tier-B mass for CI-form attack-impact figures"

  git push && git push --tags
EOF

echo "[validate_v1] DONE. Phase 3 closure conditional on the git operations above."
