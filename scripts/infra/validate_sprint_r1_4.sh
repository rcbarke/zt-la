#!/usr/bin/env bash
# ============================================================================
# Revision Sprint R1.4 -- validation harness (item 5b)
#
# Verifier HARQ/BLER history-window ablation flag: opt-in replacement of the
# three scalar causal summaries in the HarqBlerExpert with an explicit causal
# last-x-slot history vector (x in {5, 10, 20}) into the same shallow MLP
# expert. Default off; the frozen v1 feature surface is byte-unchanged when
# the flag is off (the R0.4 invariant), and no f_ch enters the detector.
#
# Runs, in order:
#   1. ruff lint + format gates on every file the sprint touches
#   2. ASCII-only source gate on the same set
#   3. the R0.4 verifier-surface-frozen checker (must still exit 0)
#   4. the torch-free unit suites (features, loaders, ablations, labels,
#      frozen-surface) -- fully executable in the sandbox
#   5. the torch-backed unit suites (models, train) -- these SKIP cleanly on
#      a torch-free host and MUST be re-run green on is-win-14 before R3.3
#
# Exit 0 = Sprint R1.4 sandbox gate green. A torch-free host prints a loud
# reminder that the sibling-trains acceptance is host-verified.
#
# Usage:
#   bash scripts/infra/validate_sprint_r1_4.sh
#
# ASCII-only. Bash 4+.
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"

SPRINT_FILES=(
  "src/verifier/features.py"
  "src/verifier/models.py"
  "src/verifier/train.py"
  "src/verifier/__init__.py"
  "dataset/wheatley_csi/loaders.py"
  "scripts/03_train_verifier.py"
  "scripts/04_eval_detection.py"
  "tests/unit/test_verifier_features.py"
  "tests/unit/test_verifier_loaders.py"
  "tests/unit/test_verifier_models.py"
  "tests/unit/test_verifier_train.py"
  "configs/verifier/full_fusion_harq_hist5.yaml"
  "configs/verifier/full_fusion_harq_hist10.yaml"
  "configs/verifier/full_fusion_harq_hist20.yaml"
)

echo "== [1/5] ruff lint + format =="
ruff check "${SPRINT_FILES[@]:0:11}"
ruff format --check "${SPRINT_FILES[@]:0:11}"

echo "== [2/5] ASCII-only source gate =="
ascii_bad=0
for f in "${SPRINT_FILES[@]}"; do
  if LC_ALL=C grep -qP '[^\x00-\x7F]' "$f"; then
    echo "NON-ASCII characters found in: $f"
    ascii_bad=1
  fi
done
if [ "${ascii_bad}" -ne 0 ]; then
  echo "FAIL: ASCII-only gate"
  exit 1
fi
echo "ASCII-only: OK"

echo "== [3/5] R0.4 verifier-surface-frozen checker (must still pass) =="
python3 scripts/infra/check_verifier_surface_frozen.py

echo "== [4/5] torch-free unit suites =="
python3 -m pytest -q \
  tests/unit/test_verifier_features.py \
  tests/unit/test_verifier_loaders.py \
  tests/unit/test_verifier_surface_frozen.py \
  tests/unit/test_verifier_ablations.py \
  tests/unit/test_verifier_labels_harq.py

echo "== [5/5] torch-backed unit suites (skip cleanly without torch) =="
# pytest exits 5 when every collected test was skipped (torch-free host);
# that is the expected sandbox outcome, not a failure. Any other nonzero
# exit (real failures on the torch host) still aborts the gate.
set +e
python3 -m pytest -q \
  tests/unit/test_verifier_models.py \
  tests/unit/test_verifier_train.py
torch_rc=$?
set -e
if [ "${torch_rc}" -ne 0 ] && [ "${torch_rc}" -ne 5 ]; then
  echo "FAIL: torch-backed suites (exit ${torch_rc})"
  exit "${torch_rc}"
fi

if ! python3 -c "import torch" >/dev/null 2>&1; then
  echo ""
  echo "NOTE: torch is not importable on this host, so the model/trainer"
  echo "suites above SKIPPED. The R1.4 acceptance criterion 'the sibling"
  echo "detector trains' is verified by re-running this script green on"
  echo "is-win-14 (wheatley-csi env) before Sprint R3.3."
fi

echo ""
echo "Sprint R1.4 validation: GREEN"
