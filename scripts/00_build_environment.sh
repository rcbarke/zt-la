#!/usr/bin/env bash
# =============================================================================
# Closing the Loop — Phase 1 environment bootstrap
# =============================================================================
#
# Creates a Python 3.11.4+ (final) virtual environment named `wheatley-csi`,
# installs the latest Sionna 2.0.1 stack (Sionna PHY + Sionna SYS + Sionna RT
# 2.0.1, Mitsuba 3.8, Dr.Jit 1.3) plus the rest of the Closing the Loop
# dependency tree from requirements.txt, and installs this repository as an
# editable package so that `import ctl, channel, attacks, ...` works
# everywhere.
#
# Why "3.11.4+ (final)" and not just "3.11+"
# ------------------------------------------
# Ubuntu 22.04 (jammy) shipped python3.11 into universe at 3.11.0~rc1 in
# mid-2022 and never bumped it; ESM continues to backport security patches
# onto that frozen rc1 build, producing version strings like
# 3.11.0~rc1-1~22.04.1~esm9. Code built against this interpreter exhibits
# intermittent crashes ('code' object is not callable in ast.fix_missing_
# locations; SystemError: Negative size passed to PyBytes_FromStringAndSize
# during dataclasses.__init__ generation) that do NOT reproduce on stable
# releases. Step 1 below rejects any non-final interpreter and any 3.11.x
# below the patch floor, regardless of how it ended up on PATH.
#
# Usage:
#     bash scripts/00_build_environment.sh                        # default
#     bash scripts/00_build_environment.sh --install-system-deps  # apt prereqs
#     bash scripts/00_build_environment.sh --rebuild              # wipe & recreate
#     bash scripts/00_build_environment.sh --cpu-only             # skip CUDA wheel
#     bash scripts/00_build_environment.sh --cuda 128             # force cu128
#     bash scripts/00_build_environment.sh --no-pre-commit        # skip hooks
#     bash scripts/00_build_environment.sh --bypass-submodules    # skip third_party/ init
#
# Submodule init under third_party/ runs by default. Pass
# --bypass-submodules to opt out (CI jobs that don't exercise the
# link-adaptation stack); --with-submodules is retained as a no-op for
# backward compatibility.
#
# After successful completion:
#     source wheatley-csi/bin/activate
#     python scripts/infra/verify_environment.py
#
# Exit codes:
#     0  success
#     1  generic failure (printed message)
#     2  insufficient Python version (rc/beta/alpha or below patch floor)
#     3  pip install failure
#     4  sanity check failure
#     5  missing apt prerequisites (Debian/Ubuntu only)
# -----------------------------------------------------------------------------

set -Eeuo pipefail

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
readonly VENV_NAME="wheatley-csi"
readonly MIN_PY_MAJOR=3
readonly MIN_PY_MINOR=11
# Skip the early-3.11 bug window. 3.11.4 is the floor that clears both the
# AST/locations and dataclasses(slots=True, frozen=True) issues observed in
# the rc1/early-patch builds. Bump higher (3.11.7, 3.11.10) if a later 3.11.x
# bug surfaces against this stack.
readonly MIN_PY_PATCH=4
readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly VENV_DIR="${REPO_ROOT}/${VENV_NAME}"
readonly REQ_FILE="${REPO_ROOT}/requirements.txt"

# Candidate interpreters, in priority order. Sionna 2.0.x wheels are pinned
# to cp311; do NOT add 3.12/3.13 here unless you have first confirmed that
# every dep in requirements.txt (sionna, sionna-rt, mitsuba, drjit, torch,
# stable-baselines3, ...) ships matching wheels for the new minor.
readonly PY_CANDIDATES=(python3.11)

# -----------------------------------------------------------------------------
# CLI argument parsing
# -----------------------------------------------------------------------------
REBUILD=0
CPU_ONLY=0
CUDA_TAG=""              # empty = auto-detect via nvidia-smi (default cu126)
INSTALL_PRECOMMIT=1
INIT_SUBMODULES=1        # default ON; toggled off by --bypass-submodules
INSTALL_SYS_DEPS=0
INSTALL_DEV=1

print_help() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --install-system-deps  Run sudo apt install for missing OS prerequisites
  --rebuild              Remove existing ${VENV_NAME}/ before creating
  --cpu-only             Force CPU-only PyTorch wheel (skip CUDA detection)
  --cuda <tag>           Force CUDA wheel tag (126, 128, or 130)
  --no-pre-commit        Skip pre-commit hook installation
  --with-submodules      git submodule update --init --recursive (default; flag retained for back-compat)
  --bypass-submodules    Skip git submodule init (third_party/ stays empty)
  --no-dev               Skip the [dev] extra (CI / production install)
  -h, --help             Show this help and exit

Required Python: ${MIN_PY_MAJOR}.${MIN_PY_MINOR}.${MIN_PY_PATCH}+ (final release; no rc/beta/alpha).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-system-deps) INSTALL_SYS_DEPS=1; shift ;;
        --rebuild)         REBUILD=1; shift ;;
        --cpu-only)        CPU_ONLY=1; shift ;;
        --cuda)            CUDA_TAG="$2"; shift 2 ;;
        --no-pre-commit)   INSTALL_PRECOMMIT=0; shift ;;
        --with-submodules) INIT_SUBMODULES=1; shift ;;
        --bypass-submodules) INIT_SUBMODULES=0; shift ;;
        --no-dev)          INSTALL_DEV=0; shift ;;
        -h|--help)         print_help; exit 0 ;;
        *)                 echo "Unknown option: $1"; print_help; exit 1 ;;
    esac
done

# -----------------------------------------------------------------------------
# Output helpers (color if stderr is a TTY)
# -----------------------------------------------------------------------------
if [[ -t 2 ]]; then
    readonly C_RESET=$'\033[0m'
    readonly C_BOLD=$'\033[1m'
    readonly C_RED=$'\033[31m'
    readonly C_GREEN=$'\033[32m'
    readonly C_YELLOW=$'\033[33m'
    readonly C_BLUE=$'\033[34m'
    readonly C_CYAN=$'\033[36m'
else
    readonly C_RESET="" C_BOLD="" C_RED="" C_GREEN="" C_YELLOW="" C_BLUE="" C_CYAN=""
fi

log_step() { echo "${C_BOLD}${C_BLUE}==>${C_RESET} ${C_BOLD}$*${C_RESET}" >&2; }
log_info() { echo "${C_CYAN}    ${C_RESET}$*" >&2; }
log_warn() { echo "${C_YELLOW}[warn]${C_RESET} $*" >&2; }
log_err()  { echo "${C_RED}${C_BOLD}[error]${C_RESET} $*" >&2; }
log_ok()   { echo "${C_GREEN}${C_BOLD}[ok]${C_RESET} $*" >&2; }

trap 'log_err "Build failed at line ${LINENO}: ${BASH_COMMAND}"; exit 1' ERR

# -----------------------------------------------------------------------------
# Step 0 — verify required system packages (apt-based hosts)
# -----------------------------------------------------------------------------
# Required apt packages for Sionna 2.0.1 on Ubuntu 22.04/24.04. Skipped on
# non-Debian hosts (use the conda path instead — see environment.yml).
#
# Note: on jammy the system python3.11 is the frozen rc1 build (see header).
# We list it here for completeness because some users still want it for
# unrelated tooling, but the venv interpreter selection in Step 1 will
# explicitly REJECT it. Use pyenv or uv to provide a stable 3.11 instead.
readonly SYS_DEPS=(
    #python3.11 # fix(env): reject non-final Python builds in 00_build_environment.sh — Ubuntu 22.04 ships python3.11 as the ESM-frozen 3.11.0rc1, which triggers AST and dataclasses crashes; sourcing 3.11 via pyenv instead.
    #python3.11-venv
    #python3.11-dev
    build-essential
    pkg-config
)

check_system_dependencies() {
    if ! command -v dpkg >/dev/null 2>&1; then
        log_warn "Not a Debian/Ubuntu host — skipping apt prerequisite check."
        log_warn "If on RHEL/Fedora/Arch/macOS, use environment.yml or install"
        log_warn "Python 3.11+ and a C toolchain manually."
        return 0
    fi

    log_step "Verifying system prerequisites"
    local missing=()
    for pkg in "${SYS_DEPS[@]}"; do
        if dpkg -s "${pkg}" >/dev/null 2>&1; then
            log_info "  found: ${pkg}"
        else
            missing+=("${pkg}")
        fi
    done

    if [[ ${#missing[@]} -eq 0 ]]; then
        log_ok "All system prerequisites present"
        return 0
    fi

    log_warn "Missing apt packages: ${missing[*]}"
    if [[ "${INSTALL_SYS_DEPS}" -eq 1 ]]; then
        log_step "Installing missing apt packages (will prompt for sudo)"
        sudo apt-get update -qq
        sudo apt-get install -y "${missing[@]}" \
            || { log_err "apt install failed"; exit 5; }
        log_ok "System prerequisites installed"
    else
        log_err "Re-run this script with --install-system-deps, or run manually:"
        log_err "    sudo apt-get install -y ${missing[*]}"
        exit 5
    fi
}
check_system_dependencies

# -----------------------------------------------------------------------------
# Step 1 — pick a suitable Python interpreter
# -----------------------------------------------------------------------------
# The version gate has three pieces:
#
#   1. releaselevel == 'final'  — rejects rc/beta/alpha builds. This is the
#      load-bearing line; it's what blocks Ubuntu 22.04's ESM-frozen
#      3.11.0rc1 even though sys.version_info[:2] == (3, 11) makes it look
#      eligible.
#
#   2. (major, minor, micro) >= (3, 11, MIN_PY_PATCH)  — patch-level floor.
#      Belt-and-braces against early-3.11 interpreter bugs that have since
#      been fixed.
#
#   3. Heads-up warning if the most prominent python3.11 on PATH lives in
#      /usr/bin/, which is almost certainly the system package and (on
#      jammy) almost certainly rc1. We don't HARD-fail on this — the user
#      may have additional pyenv/uv interpreters that the loop below will
#      pick up — but we tell them what they're looking at.
log_step "Locating a Python ${MIN_PY_MAJOR}.${MIN_PY_MINOR}.${MIN_PY_PATCH}+ (final) interpreter"

# (3) System-Python heads-up.
sys_py311_path="$(command -v python3.11 2>/dev/null || true)"
if [[ -n "${sys_py311_path}" && "${sys_py311_path}" == /usr/bin/* ]]; then
    sys_py311_ver="$("${sys_py311_path}" -c 'import sys; print(sys.version)' 2>/dev/null | head -1 || echo unknown)"
    if [[ "${sys_py311_ver}" == *"rc"* || \
          "${sys_py311_ver}" =~ \ a[0-9] || \
          "${sys_py311_ver}" =~ \ b[0-9] ]]; then
        log_warn "System python3.11 at ${sys_py311_path} is a non-final build:"
        log_warn "    ${sys_py311_ver}"
        log_warn "On Ubuntu 22.04 (jammy) this is the ESM-frozen 3.11.0rc1, which"
        log_warn "has known AST and dataclasses bugs. Use pyenv or uv to provide"
        log_warn "a stable 3.11 in this project's PATH:"
        log_warn "    curl https://pyenv.run | bash"
        log_warn "    pyenv install 3.11.10 && (cd ${REPO_ROOT} && pyenv local 3.11.10)"
    fi
fi

# (1)+(2) Candidate selection.
PY_BIN=""
for candidate in "${PY_CANDIDATES[@]}"; do
    command -v "${candidate}" >/dev/null 2>&1 || continue

    # Query major / minor / micro / releaselevel in one subprocess.
    if ! read -r major minor micro releaselevel < <("${candidate}" -c \
        'import sys; v = sys.version_info; print(v.major, v.minor, v.micro, v.releaselevel)' \
        2>/dev/null); then
        log_warn "  ${candidate}: failed to query version (skipping)"
        continue
    fi

    ver_str="${major}.${minor}.${micro}-${releaselevel}"

    if [[ "${releaselevel}" != "final" ]]; then
        log_warn "  skipping ${candidate} (${ver_str}): non-final release"
        continue
    fi

    if (( major < MIN_PY_MAJOR )) || \
       (( major == MIN_PY_MAJOR && minor < MIN_PY_MINOR )) || \
       (( major == MIN_PY_MAJOR && minor == MIN_PY_MINOR && micro < MIN_PY_PATCH )); then
        log_warn "  skipping ${candidate} (${ver_str}): below ${MIN_PY_MAJOR}.${MIN_PY_MINOR}.${MIN_PY_PATCH}"
        continue
    fi

    PY_BIN="${candidate}"
    log_info "Using ${candidate} (${ver_str}) at $(command -v "${candidate}")"
    break
done

if [[ -z "${PY_BIN}" ]]; then
    log_err "No Python ${MIN_PY_MAJOR}.${MIN_PY_MINOR}.${MIN_PY_PATCH}+ (final) interpreter found."
    log_err "Sionna 2.0.1 requires a stable CPython ${MIN_PY_MAJOR}.${MIN_PY_MINOR}.x. Install via:"
    log_err "    pyenv:               pyenv install 3.11.10 && pyenv local 3.11.10   (recommended)"
    log_err "    uv:                  uv python install 3.11"
    log_err "    Ubuntu (deadsnakes): sudo add-apt-repository ppa:deadsnakes/ppa"
    log_err "                         sudo apt install python3.11 python3.11-venv python3.11-dev"
    log_err ""
    log_err "Avoid the system python3.11 on Ubuntu 22.04 (jammy/ESM) — it's"
    log_err "frozen at 3.11.0rc1 and triggers AST/dataclasses crashes."
    exit 2
fi

# -----------------------------------------------------------------------------
# Step 2 — detect CUDA / pick PyTorch index URL
# -----------------------------------------------------------------------------
# Branch order:
#   1. --cpu-only     → cpu wheel (always wins)
#   2. --cuda <tag>   → cu<tag> wheel (explicit override; non-empty CUDA_TAG)
#   3. nvidia-smi     → cu126 default (broadest libCUDA-12.0+ compatibility)
#   4. fallback       → cpu wheel (no GPU, no override)
# -----------------------------------------------------------------------------
log_step "Detecting CUDA toolkit"

TORCH_INDEX=""
if [[ "${CPU_ONLY}" -eq 1 ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
    log_info "Forcing CPU-only PyTorch (--cpu-only)"
elif [[ -n "${CUDA_TAG}" ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu${CUDA_TAG}"
    log_info "Forcing CUDA wheel: cu${CUDA_TAG}"
elif command -v nvidia-smi >/dev/null 2>&1; then
    cuda_runtime=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo "unknown")
    log_info "nvidia-smi found (driver ${cuda_runtime})"
    # cu126 is the broadest-compatibility PyTorch 2.9+ wheel — it accepts any
    # libCUDA >= 12.0. Hosts with newer drivers and CUDA 12.8/13.0 toolkits
    # may prefer --cuda 128 or --cuda 130 for marginal perf wins.
    TORCH_INDEX="https://download.pytorch.org/whl/cu126"
    log_info "Default CUDA wheel: cu126 (override with --cuda <128|130> if needed)"
else
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
    log_warn "No nvidia-smi found — falling back to CPU PyTorch."
    log_warn "Sionna offline dataset generation will run, but slowly."
fi

# -----------------------------------------------------------------------------
# Step 3 — venv creation (or rebuild)
# -----------------------------------------------------------------------------
if [[ "${REBUILD}" -eq 1 && -d "${VENV_DIR}" ]]; then
    log_step "Removing existing ${VENV_NAME}/ (--rebuild)"
    rm -rf "${VENV_DIR}"
fi

if [[ -d "${VENV_DIR}" ]]; then
    log_step "Reusing existing venv at ${VENV_DIR}"
    # Defensive sanity check: an existing venv may have been built against
    # a now-rejected interpreter (e.g., yesterday's rc1 venv carried over
    # across a host upgrade). Confirm the venv's python still satisfies the
    # gate before reusing it.
    if [[ -x "${VENV_DIR}/bin/python" ]]; then
        if ! read -r v_major v_minor v_micro v_rel < <("${VENV_DIR}/bin/python" -c \
            'import sys; v=sys.version_info; print(v.major, v.minor, v.micro, v.releaselevel)' \
            2>/dev/null); then
            log_warn "Existing venv python failed to report its version; rebuilding."
            rm -rf "${VENV_DIR}"
        elif [[ "${v_rel}" != "final" ]] || \
             (( v_major < MIN_PY_MAJOR )) || \
             (( v_major == MIN_PY_MAJOR && v_minor < MIN_PY_MINOR )) || \
             (( v_major == MIN_PY_MAJOR && v_minor == MIN_PY_MINOR && v_micro < MIN_PY_PATCH )); then
            log_warn "Existing venv interpreter ${v_major}.${v_minor}.${v_micro}-${v_rel}"
            log_warn "is below the gate; rebuilding from ${PY_BIN}."
            rm -rf "${VENV_DIR}"
        fi
    fi
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    log_step "Creating venv at ${VENV_DIR}"
    "${PY_BIN}" -m venv "${VENV_DIR}"
    log_ok "venv created"
fi

# Activate
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
log_info "Activated $(python -c 'import sys; print(sys.executable)')"

# -----------------------------------------------------------------------------
# Step 4 — upgrade pip / wheel / setuptools inside the venv
# -----------------------------------------------------------------------------
log_step "Upgrading pip / setuptools / wheel"
python -m pip install --upgrade pip setuptools wheel >/dev/null

# -----------------------------------------------------------------------------
# Step 5 — install PyTorch from the chosen index BEFORE other deps
# -----------------------------------------------------------------------------
# Sionna 2.0.x requires PyTorch 2.9+. We install it explicitly from the
# right index so that subsequent `pip install -r requirements.txt` resolves
# torchvision/torchaudio against the wheel we just placed.
log_step "Installing PyTorch (>=2.9) from ${TORCH_INDEX}"
python -m pip install --index-url "${TORCH_INDEX}" \
    "torch>=2.9" torchvision torchaudio \
    || { log_err "PyTorch install failed"; exit 3; }
log_ok "PyTorch installed: $(python -c 'import torch; print(torch.__version__)')"

# -----------------------------------------------------------------------------
# Step 6 — install the rest of the Sionna 2.0.1 stack from requirements.txt
# -----------------------------------------------------------------------------
log_step "Installing Sionna 2.0.1 stack and project deps from requirements.txt"
python -m pip install -r "${REQ_FILE}" \
    || { log_err "requirements.txt install failed"; exit 3; }

# -----------------------------------------------------------------------------
# Step 7 — editable install of the closing-the-loop package itself
# -----------------------------------------------------------------------------
log_step "Installing closing-the-loop in editable mode"
if [[ "${INSTALL_DEV}" -eq 1 ]]; then
    python -m pip install -e "${REPO_ROOT}[dev]" \
        || { log_err "Editable install failed"; exit 3; }
else
    python -m pip install -e "${REPO_ROOT}" \
        || { log_err "Editable install failed"; exit 3; }
fi
log_ok "closing-the-loop installed editable"

# -----------------------------------------------------------------------------
# Step 8 — git submodule init for third_party/
# -----------------------------------------------------------------------------
# Default behavior; suppressed via --bypass-submodules. third_party/salad
# is required for Phase 2 Sprint 0+ (BLER tables, SALAD adapter); the other
# submodules (sionna, sionna-rk, aerial-cuda-accelerated-ran) are
# reference-only but populated together for consistency.
if [[ "${INIT_SUBMODULES}" -eq 1 ]]; then
    log_step "Initializing git submodules under third_party/"
    if [[ -d "${REPO_ROOT}/.git" ]]; then
        (cd "${REPO_ROOT}" && git submodule update --init --recursive)
        log_ok "Submodules initialized"
    else
        log_warn "Not a git repository — skipping submodule init"
    fi
else
    log_step "Skipping submodule init (--bypass-submodules)"
    log_warn "third_party/salad/ will be empty; Phase 2+ link-adaptation tests will fail"
fi

# -----------------------------------------------------------------------------
# Step 9 — optional: install pre-commit hooks
# -----------------------------------------------------------------------------
if [[ "${INSTALL_PRECOMMIT}" -eq 1 && "${INSTALL_DEV}" -eq 1 ]]; then
    log_step "Installing pre-commit hooks"
    if [[ -d "${REPO_ROOT}/.git" ]]; then
        (cd "${REPO_ROOT}" && pre-commit install --install-hooks) \
            || log_warn "pre-commit install failed (non-fatal)"
        log_ok "pre-commit hooks installed"
    else
        log_warn "Not a git repository — skipping pre-commit install"
    fi
fi

# -----------------------------------------------------------------------------
# Step 10 — summary + sanity-check pointer
# -----------------------------------------------------------------------------
log_step "Environment summary"
python - <<'PY' >&2
import importlib, sys
v = sys.version_info
print(f"  python      : {v.major}.{v.minor}.{v.micro}-{v.releaselevel}  ({sys.executable})")
mods = ["torch", "sionna", "sionna.rt", "mitsuba", "drjit",
        "numpy", "scipy", "gymnasium", "stable_baselines3", "hydra"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        ver = getattr(mod, "__version__", "n/a")
        print(f"  {m:<12}: {ver}")
    except Exception as e:
        print(f"  {m:<12}: IMPORT FAILED ({e})")
try:
    import torch
    print(f"  cuda?       : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  cuda device : {torch.cuda.get_device_name(0)}")
except Exception:
    pass
PY

cat >&2 <<EOF

${C_GREEN}${C_BOLD}Phase 1 environment ready.${C_RESET}

To activate:
    source ${VENV_NAME}/bin/activate

To run the Sionna sanity check (recommended next step):
    python scripts/infra/verify_environment.py

To deactivate:
    deactivate

EOF
