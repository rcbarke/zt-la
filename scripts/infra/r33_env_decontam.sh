#!/usr/bin/env bash
# =============================================================================
# r33_env_decontam.sh -- Sprint R3.3 interpreter-environment hygiene pass
# =============================================================================
# The R3.3 assembly incidents produced type-identity failures inside stdlib
# and site-packages code (yaml.reader, json.encoder) plus SIGSEGVs. Whatever
# the root cause, one persistence mechanism is cheap to rule out in software:
# cached bytecode (.pyc) or installed wheels damaged during the incident
# window keep failing on a healthy host. This script:
#
#   1. verifies the repo's tracked sources are byte-identical to git HEAD
#      (a corrupted working-tree .py would show here),
#   2. purges EVERY __pycache__ under the repo, the venv, and the pyenv
#      3.11.10 tree (stdlib included),
#   3. force-reinstalls the parse/IO-critical wheels at their pinned
#      versions (PyYAML <6.0.3 per requirements.txt; numpy/h5py at the
#      currently installed versions, fresh from PyPI, no local cache),
#   4. recompiles everything (compileall), which both regenerates fresh
#      caches and syntax-verifies every source file on disk.
#
# Run while the box is otherwise idle. Idempotent; a few minutes.
#
# Usage:  bash scripts/infra/r33_env_decontam.sh
# =============================================================================
set -euo pipefail

REPO="/home/ryan/closing-the-loop"
PYENV_TREE="${HOME}/.pyenv/versions/3.11.10"

cd "${REPO}"
# shellcheck disable=SC1091
source "${REPO}/wheatley-csi/bin/activate"

echo "== [1/4] git integrity of tracked sources =="
if ! git diff --quiet HEAD -- '*.py' '*.yaml' '*.sh'; then
    echo "WARNING: tracked .py/.yaml/.sh files differ from HEAD:"
    git diff --stat HEAD -- '*.py' '*.yaml' '*.sh'
    echo "Review the diff above -- if you did not make these edits, the"
    echo "working tree was damaged; restore with 'git checkout -- <path>'."
else
    echo "clean: tracked sources match HEAD byte-for-byte."
fi
git fsck --no-dangling --no-progress
echo ""

echo "== [2/4] purging bytecode caches (repo + venv + pyenv stdlib) =="
n_repo="$(find "${REPO}" -type d -name '__pycache__' | wc -l | tr -d ' ')"
find "${REPO}" -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
find "${REPO}" -name '*.pyc' -delete 2>/dev/null || true
n_pyenv=0
if [ -d "${PYENV_TREE}" ]; then
    n_pyenv="$(find "${PYENV_TREE}" -type d -name '__pycache__' | wc -l | tr -d ' ')"
    find "${PYENV_TREE}" -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
    find "${PYENV_TREE}" -name '*.pyc' -delete 2>/dev/null || true
else
    echo "NOTE: ${PYENV_TREE} not found; adjust PYENV_TREE if your"
    echo "      interpreter lives elsewhere (python3 -c 'import sys; print(sys.base_prefix)')."
fi
echo "purged ${n_repo} repo/venv cache dirs, ${n_pyenv} pyenv cache dirs."
echo ""

echo "== [3/4] force-reinstalling parse/IO-critical wheels (no local cache) =="
NUMPY_V="$(python3 -c 'import numpy; print(numpy.__version__)')"
H5PY_V="$(python3 -c 'import h5py; print(h5py.__version__)')"
pip install --force-reinstall --no-deps --no-cache-dir \
    "pyyaml>=6.0,<6.0.3" "numpy==${NUMPY_V}" "h5py==${H5PY_V}"
python3 - <<'EOF'
import h5py
import numpy
import yaml

assert yaml.safe_load("a: {b: [1, 2]}") == {"a": {"b": [1, 2]}}
assert not yaml.__version__.startswith("6.0.3"), "PyYAML 6.0.3 regression pin violated"
print(f"reinstalled: pyyaml {yaml.__version__}, numpy {numpy.__version__}, h5py {h5py.__version__}")
EOF
echo ""

echo "== [4/4] recompiling (syntax-verifies every source, regenerates caches) =="
# Repo sources: MUST all compile; any failure here is real damage.
python3 -m compileall -q -j 0 "${REPO}/src" "${REPO}/dataset" "${REPO}/scripts"

# Site-packages: some packages ship version-gated fixtures that legitimately
# use newer-Python syntax and are never imported on 3.11 (e.g. torch's
# testing/_internal/py312_intrinsics.py, PEP 695 generics). Those are
# excluded; every OTHER file must compile or we fail loud with the paths.
SITE_PKGS="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
BENIGN_RX='(py3(1[2-9]|[2-9][0-9])[^/]*\.py$)|(/testing/_internal/)|(/idle_test/)|(/lib2to3/)'
if ! python3 -m compileall -q -j 0 -x "${BENIGN_RX}" "${SITE_PKGS}"; then
    echo "ERROR: a site-packages source failed to compile (paths above)."
    echo "       If the failing file is another version-gated fixture (its"
    echo "       name or docstring references a newer Python), extend"
    echo "       BENIGN_RX in this script; otherwise the wheel is damaged --"
    echo "       force-reinstall that package:"
    echo "         pip install --force-reinstall --no-deps --no-cache-dir '<pkg>==<ver>'"
    exit 1
fi

# Interpreter stdlib: MUST all compile (minus its own known non-3.11 corners).
if [ -d "${PYENV_TREE}/lib/python3.11" ]; then
    python3 -m compileall -q -j 0 "${PYENV_TREE}/lib/python3.11" \
        -x '(/lib2to3/)|(/test/)|(/idlelib/)|(/turtledemo/)' || {
        echo "ERROR: a stdlib source failed to compile -- the interpreter tree"
        echo "       itself is damaged; reinstall it: pyenv install -f 3.11.10"
        exit 1
    }
fi
echo ""
echo "decontamination complete. Rerun assembly:"
echo "  bash scripts/infra/r33_dispatch.sh assemble"
