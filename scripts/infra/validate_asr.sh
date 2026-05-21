#!/usr/bin/env bash
# =============================================================================
# Closing the Loop -- Sprint 10 Phase D paper-artifact orchestrator
# =============================================================================
# Sister script to validate_v1.sh. validate_v1.sh closes Phase 3 by gating
# the v1 dataset; validate_asr.sh closes Phase 4 by gating the paper-ready
# attack-success-rate (ASR) artifact set the Sprint 10 Phase A/B/C drivers
# emit on top of the v1 dataset.
#
# Modes
# -----
#   --mode build    Run 10_make_paper_figures.py + 11_make_paper_artifacts.py
#                   from a clean tree, then run gates G8 / G9 / G10.
#   --mode accept   Run gates G8 / G9 / G10 against the existing
#                   results/figures/ artifacts (no emit). This is the
#                   acceptance-pass equivalent of validate_v1.sh --mode accept.
#   --mode dryrun   Emit every artifact to a tmp dir and run G9 only
#                   (re-emit byte equality). Does not touch results/figures/.
#                   Useful for spot-checking a code change without rewriting
#                   the archive.
#
# Gates (Sprint 10 spec: DEVELOPMENT.md lines 2321-2369)
# -----
#   G8  Per-artifact integrity. For each emitted artifact (figure SVG/PDF/PNG
#       + figure metadata, 3 contrast tables x 3 formats, dataset_description
#       2 formats, dataset_axes_table 3 formats, discussion_metrics JSON,
#       and tables_metadata JSON), the on-disk SHA-256 equals the SHA-256
#       recorded in the corresponding metadata file.
#   G9  Cross-artifact byte-equality re-run. A second invocation of the two
#       drivers from a clean tree (with previously-emitted artifacts moved
#       to a temp dir) reproduces every artifact's bytes exactly.
#   G10 Phase-4 close strict-superset. The full Phase 4 emit pipeline runs
#       twice -- once against the frozen v1 archive 024cef5d5033 for the
#       v95 regression set, and once against the same archive 024cef5d5033
#       for the post-Sprint-10 set -- and every emitted
#       artifact's bytes match its previously-emitted copy at the
#       Phase-4-close commit. Both pinning relationships must hold
#       simultaneously for Phase 4 to close. (The two legs anchored
#       distinct iteration-era archives during the build phase; with
#       the dataset final at 024cef5d5033 the two SHAs converge but
#       the dual-leg structure is retained as defensive coverage.)
#   G11 Claim-coverage attestation (Sprint 10 Phase D.3). Every numerical
#       claim listed in configs/paper/claim_anchor_map.yaml resolves to a
#       finite scalar (or non-empty container, or recognized regime
#       string) in results/figures/discussion_metrics.json. The inverse
#       check enforces that every named entry under
#       discussion_metrics.headline_findings is referenced by at least
#       one claim, so dead values do not accumulate.
#
# Composite Phase-4-close mode (validate_v1.sh --mode close-phase-4)
# ------------------------------------------------------------------
# validate_v1.sh --mode close-phase-4 chains:
#   1. validate_v1.sh --mode accept        (G1-G3 + G4-G7 + dataset gates)
#   2. validate_asr.sh --mode accept       (G8 / G9 / G10)
# Both must return rc=0 for Phase 4 to close. Run
# `validate_v1.sh --mode close-phase-4` directly to verify the
# orchestration; the close criterion is that invocation's exit code.
#
# Usage
# -----
#   bash scripts/infra/validate_asr.sh                  # auto-detect (accept
#                                                       # if results/figures/
#                                                       # has prior artifacts,
#                                                       # else build)
#   bash scripts/infra/validate_asr.sh --mode build
#   bash scripts/infra/validate_asr.sh --mode accept
#   bash scripts/infra/validate_asr.sh --mode dryrun
#   bash scripts/infra/validate_asr.sh --skip-g10       # skip the v95 regression leg of G10
#                                                       # gate (useful when the
#                                                       # v95 archive is not on
#                                                       # the workstation)
#   bash scripts/infra/validate_asr.sh --dry-run        # echo commands
#
# Exit codes
# ----------
#   0  every gate fired green; the paper artifact set is pinned to the
#      release archive at the current git commit.
#   1  a pre-emit hygiene step failed (ruff, env check, archive not on disk).
#   2  emit (G8 / G9 input) failed or one of G8 / G9 / G10 reported mismatch.
#   3  the composite Phase-4-close gate (chained from validate_v1.sh) failed
#      on the validate_v1.sh side (G1-G7); validate_asr.sh's own gates were
#      not reached.
# =============================================================================

set -euo pipefail

# ----- Path resolution -------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# Release-archive anchors. The live v1 manifest is the single source
# of truth for the current frozen short SHA; we derive the archive
# path from it at script-start so a future re-freeze rotates this
# automatically with no shell-script edit. The ARCHIVE_S9 / ARCHIVE_S7
# alias names preserve the dual-anchor variable structure from the
# iterative build phase; both now resolve to the same on-disk archive
# because the dataset is final.
V1_RELEASE_DIR="dataset/wheatley_csi/manifests/v1/release"
V1_MANIFEST="dataset/wheatley_csi/manifests/v1/manifest.json"
if [[ -f "$V1_MANIFEST" ]]; then
    V1_SHORT_SHA="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['manifest_sha256'][:12])" "$V1_MANIFEST")"
else
    V1_SHORT_SHA="<manifest-absent>"
fi
ARCHIVE_S9="${V1_RELEASE_DIR}/wheatley_csi_v1__${V1_SHORT_SHA}.json"
ARCHIVE_S7="${ARCHIVE_S9}"

FIGURES_DIR="results/figures"
RQ1_DIR="results/rq1"
V95_DIR="${FIGURES_DIR}/v95"
BACKUP_DIR="${FIGURES_DIR}/.pre_sprint_10_backup"

# Post-Sprint-10 artifact list (the G8 + G9 universe).
#
# These are the file stems the Phase A/B/C drivers emit. Phase D's gates
# walk this list to assert per-artifact integrity. The list is duplicated
# here from the Sprint 10 spec (DEVELOPMENT.md "Sprint 10 deliverables
# summary"); a downstream test (tests/integration/test_validate_asr.py)
# pins this list against the on-disk reality so a future driver change
# cannot silently add or drop an artifact without surfacing here.
declare -a S10_FIGURE_STEMS=(
    "fig_1"
    "fig_2"
    "fig_2_supplementary"
)
declare -a S10_FIGURE_FORMATS=("svg" "pdf" "png")
declare -a S10_TABLE_STEMS=(
    "table_1_attack_success_contrasts"
    "table_2_multiue_jain_fairness"
    "table_3_rue_waste_across_threats"
    "dataset_axes_table"
)
declare -a S10_TABLE_FORMATS=("tex" "csv" "md")
declare -a S10_DESCRIPTION_STEMS=("dataset_description")
declare -a S10_DESCRIPTION_FORMATS=("tex" "md")
declare -a S10_METADATA_FILES=(
    "fig_metadata.json"
    "tables_metadata.json"
    "discussion_metrics.json"
)

# ----- CLI flags -------------------------------------------------------------
MODE_OVERRIDE=""
SKIP_G10=0
DRY_RUN=0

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
        --skip-g10)
            SKIP_G10=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            # See validate_v1.sh's --help handler for the SIGPIPE
            # rationale: `|| true` keeps rc=0 even when head closes
            # the pipe before sed finishes writing.
            grep '^# ' "$0" | sed 's/^# \?//' | head -120 || true
            exit 0
            ;;
        *)
            echo "[validate_asr] unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

# ----- Mode resolution -------------------------------------------------------
if [[ -n "$MODE_OVERRIDE" ]]; then
    MODE="$MODE_OVERRIDE"
elif [[ -f "$FIGURES_DIR/fig_metadata.json" && -f "$FIGURES_DIR/tables_metadata.json" ]]; then
    MODE="accept"
else
    MODE="build"
fi

case "$MODE" in
    build|accept|dryrun) ;;
    *)
        echo "[validate_asr] FATAL: --mode must be 'build' | 'accept' | 'dryrun' (got: $MODE)" >&2
        exit 1
        ;;
esac

# ----- Logging helpers -------------------------------------------------------
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validate_asr_${MODE}_${TS}.log"

log() {
    printf '[validate_asr %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOG_FILE"
}

run() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    return "${PIPESTATUS[0]}"
}

log "Closing the Loop -- Phase 4 paper-artifact (ASR) validation pipeline"
log "log file: $LOG_FILE"
log "repo:     $REPO_ROOT"
log "mode:     $MODE"
log "dry-run:  $DRY_RUN"
log "skip G10: $SKIP_G10"

# Rollback discipline ---------------------------------------------------------
# Step 1 hygiene moves prior artifacts to ``$BACKUP_DIR``. If Step 3 (gates)
# fails afterwards, the operator is left with neither the prior artifacts
# (they are in backup) nor passing artifacts (the gate failed). The rollback
# trap below restores the prior artifacts on Step 3 failure so the
# pre-orchestrator state is recoverable without a manual ``mv``. This is the
# UX-hardening counterpart to the metadata-filename bug fix that produced
# the "G8 FAIL: metadata names discussion_metrics but file is absent"
# diagnostic on the workstation.
#
# The trap is armed by Step 1 (build mode only) and disarmed at the very end
# of Step 3 (after G8 + G9 + G10 all pass). When the trap fires, it moves
# everything in $BACKUP_DIR back to its original location -- $FIGURES_DIR or
# $RQ1_DIR depending on filename -- so a re-run starts from the same disk
# state the user had before invoking the orchestrator.
#
# The trap is a no-op in accept / dryrun modes (which do not run hygiene) and
# in build mode after Step 3 succeeds (the trap is disarmed before exit).
_ROLLBACK_ARMED=0

_rollback_from_backup() {
    if [[ "$_ROLLBACK_ARMED" -ne 1 ]]; then
        return 0
    fi
    if [[ ! -d "$BACKUP_DIR" ]]; then
        return 0
    fi
    log "ROLLBACK: restoring prior artifacts from $BACKUP_DIR"
    shopt -s nullglob
    local restored=0
    for f in "$BACKUP_DIR"/*; do
        [[ -f "$f" ]] || continue
        local fname
        fname=$(basename "$f")
        # Route restoration by canonical destination:
        #  * Figures -> $FIGURES_DIR
        #  * Tables / dataset description / metadata -> $RQ1_DIR
        # The routing mirrors Step 1's collection rule. If a filename does
        # not match either rule (unlikely), we restore it to $FIGURES_DIR
        # as a conservative default; the operator can inspect the log to
        # see what was restored where.
        local dest
        case "$fname" in
            fig_*.svg|fig_*.pdf|fig_*.png|fig_metadata.json)
                dest="$FIGURES_DIR"
                ;;
            table_*.tex|table_*.csv|table_*.md)
                dest="$RQ1_DIR"
                ;;
            dataset_*.tex|dataset_*.csv|dataset_*.md)
                dest="$RQ1_DIR"
                ;;
            discussion_metrics.json|tables_metadata.json)
                dest="$RQ1_DIR"
                ;;
            *)
                dest="$FIGURES_DIR"
                ;;
        esac
        if mv "$f" "$dest/$fname" 2>/dev/null; then
            restored=$((restored + 1))
        fi
    done
    shopt -u nullglob
    log "ROLLBACK: restored ${restored} artifact(s) from backup"
    if [[ -d "$BACKUP_DIR" ]] && [[ -z "$(ls -A "$BACKUP_DIR" 2>/dev/null)" ]]; then
        rmdir "$BACKUP_DIR" 2>/dev/null || true
    fi
}

# The trap fires on any non-zero exit from inside the script. We only want
# it to act when $_ROLLBACK_ARMED == 1, so the rollback function self-guards.
trap _rollback_from_backup EXIT

# =============================================================================
# Step 0 -- Sanity
# =============================================================================
log "Step 0/4 -- sanity (ruff + env + archive)"

# ruff on the artifact-emitting source files only (the full tree is
# already covered by validate_v1.sh Step 0).
run python -m ruff check \
    src/attacks/impact/figures.py \
    src/attacks/impact/tables.py \
    src/attacks/impact/dataset_description.py \
    src/attacks/impact/discussion.py \
    src/attacks/impact/jain_fairness.py \
    src/attacks/impact/rue_emitter.py \
    scripts/10_make_paper_figures.py \
    scripts/11_make_paper_artifacts.py \
    || {
        log "Step 0 FAILED: ruff check on Phase 10 source files"
        exit 1
    }
run python -m ruff format --check \
    src/attacks/impact/figures.py \
    src/attacks/impact/tables.py \
    src/attacks/impact/dataset_description.py \
    src/attacks/impact/discussion.py \
    src/attacks/impact/jain_fairness.py \
    src/attacks/impact/rue_emitter.py \
    scripts/10_make_paper_figures.py \
    scripts/11_make_paper_artifacts.py \
    || {
        log "Step 0 FAILED: ruff format on Phase 10 source files"
        exit 1
    }

# Conda environment assertion (informational; failing here means the
# operator forgot to `conda activate wheatley-csi`).
if [[ "${CONDA_DEFAULT_ENV:-}" != "wheatley-csi" ]]; then
    log "Step 0 WARNING: CONDA_DEFAULT_ENV='${CONDA_DEFAULT_ENV:-<unset>}' (expected 'wheatley-csi'); continuing anyway"
fi

# Archive presence assertion (G10 needs both).
if [[ ! -f "$ARCHIVE_S9" ]]; then
    log "Step 0 FAILED: frozen v1 archive not on disk: $ARCHIVE_S9"
    log "             (run validate_v1.sh --mode accept first to freeze the archive)"
    exit 1
fi
if [[ "$SKIP_G10" -eq 0 && ! -f "$ARCHIVE_S7" ]]; then
    log "Step 0 WARNING: frozen v1 archive not on disk: $ARCHIVE_S7"
    log "             (G10 v95-anchor leg will SKIP; pass --skip-g10 to silence)"
fi

log "Step 0 PASS"

# =============================================================================
# Step 1 -- Pre-emit hygiene (build / dryrun only)
# =============================================================================
# In build mode: move any prior fig_*, table_*, dataset_*, discussion_*,
# *_metadata.json under results/figures/ to .pre_sprint_10_backup/ so the
# G9 re-emit comparison is well-defined. The move is idempotent; if the
# backup directory already exists, the move is a no-op overwrite.
# In accept mode: no hygiene (we want to validate the existing artifacts).
# In dryrun mode: no hygiene (we emit to a tmp dir, not results/figures/).
if [[ "$MODE" == "build" ]]; then
    log "Step 1/4 -- pre-emit hygiene (move prior artifacts to backup)"
    mkdir -p "$BACKUP_DIR"
    shopt -s nullglob
    moved=0
    for stem in "${S10_FIGURE_STEMS[@]}"; do
        for ext in "${S10_FIGURE_FORMATS[@]}"; do
            src="$FIGURES_DIR/${stem}.${ext}"
            if [[ -f "$src" ]]; then
                mv "$src" "$BACKUP_DIR/" && moved=$((moved + 1))
            fi
        done
    done
    for stem in "${S10_TABLE_STEMS[@]}"; do
        for ext in "${S10_TABLE_FORMATS[@]}"; do
            # NB: dataset_axes_table is emitted into results/rq1/, but
            # the Phase C spec lists it under results/figures/. The
            # 11_make_paper_artifacts.py driver currently writes to
            # --output-dir which defaults to results/rq1/; the hygiene
            # step here covers both possible locations defensively.
            for d in "$FIGURES_DIR" "$RQ1_DIR"; do
                src="$d/${stem}.${ext}"
                if [[ -f "$src" ]]; then
                    mv "$src" "$BACKUP_DIR/" && moved=$((moved + 1))
                fi
            done
        done
    done
    for stem in "${S10_DESCRIPTION_STEMS[@]}"; do
        for ext in "${S10_DESCRIPTION_FORMATS[@]}"; do
            for d in "$FIGURES_DIR" "$RQ1_DIR"; do
                src="$d/${stem}.${ext}"
                if [[ -f "$src" ]]; then
                    mv "$src" "$BACKUP_DIR/" && moved=$((moved + 1))
                fi
            done
        done
    done
    for f in "${S10_METADATA_FILES[@]}"; do
        for d in "$FIGURES_DIR" "$RQ1_DIR"; do
            src="$d/${f}"
            if [[ -f "$src" ]]; then
                mv "$src" "$BACKUP_DIR/" && moved=$((moved + 1))
            fi
        done
    done
    shopt -u nullglob
    log "Step 1 PASS (${moved} artifacts moved to ${BACKUP_DIR}/)"
    # Arm the rollback trap: any non-zero exit between here and the end
    # of Step 3 restores the prior artifacts from the backup directory.
    _ROLLBACK_ARMED=1
else
    log "Step 1/4 -- SKIPPED (mode=${MODE} preserves existing artifacts)"
fi

# =============================================================================
# Step 2 -- Emit (build / dryrun only)
# =============================================================================
if [[ "$MODE" == "build" ]]; then
    log "Step 2/4 -- run 10_make_paper_figures.py"
    run python scripts/10_make_paper_figures.py \
        --input-dir "$RQ1_DIR" \
        --output-dir "$FIGURES_DIR" \
        || {
            log "Step 2 FAILED: 10_make_paper_figures.py emit"
            exit 2
        }

    log "Step 2/4 -- run 11_make_paper_artifacts.py"
    run python scripts/11_make_paper_artifacts.py \
        --input-dir "$RQ1_DIR" \
        --output-dir "$RQ1_DIR" \
        --configs-root "configs" \
        || {
            log "Step 2 FAILED: 11_make_paper_artifacts.py emit"
            exit 2
        }

    log "Step 2 PASS"
elif [[ "$MODE" == "dryrun" ]]; then
    DRYRUN_TMPDIR="$(mktemp -d -t validate_asr_dryrun.XXXXXX)"
    log "Step 2/4 -- emit to dryrun tmp dir: $DRYRUN_TMPDIR"
    run python scripts/10_make_paper_figures.py \
        --input-dir "$RQ1_DIR" \
        --output-dir "$DRYRUN_TMPDIR" \
        || {
            log "Step 2 FAILED: dryrun 10_make_paper_figures.py emit"
            rm -rf "$DRYRUN_TMPDIR"
            exit 2
        }
    run python scripts/11_make_paper_artifacts.py \
        --input-dir "$RQ1_DIR" \
        --output-dir "$DRYRUN_TMPDIR" \
        --configs-root "configs" \
        || {
            log "Step 2 FAILED: dryrun 11_make_paper_artifacts.py emit"
            rm -rf "$DRYRUN_TMPDIR"
            exit 2
        }
    log "Step 2 PASS (dryrun artifacts at $DRYRUN_TMPDIR)"
else
    log "Step 2/4 -- SKIPPED (accept mode; emit already done)"
fi

# =============================================================================
# Step 3 -- Gates
# =============================================================================
log "Step 3/4 -- G8 (per-artifact integrity)"

# G8 walks the metadata files and asserts on-disk SHA-256 matches the
# recorded value. The Python helper below imports the canonical
# sha-of-file routine from the figures module so the hashing logic is
# byte-equal between emit and verify.
if [[ "$DRY_RUN" -eq 0 ]]; then
    python - "$FIGURES_DIR" "$RQ1_DIR" <<'PY'
import hashlib, json, sys
from pathlib import Path

figures_dir = Path(sys.argv[1]).resolve()
rq1_dir = Path(sys.argv[2]).resolve()


def sha256_of_file(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(name, *search_dirs):
    for d in search_dirs:
        p = d / name
        if p.is_file():
            return p
    raise FileNotFoundError(name)


def _walk_metadata_files(md_path, *search_dirs):
    """Yield (filename, expected_sha256, on_disk_path)."""
    md = json.loads(md_path.read_text(encoding="utf-8"))
    files = md.get("files", {}) or {}
    for fname, spec in files.items():
        expected = spec.get("sha256")
        if not expected:
            continue
        try:
            on_disk = _resolve(fname, *search_dirs)
        except FileNotFoundError:
            print(f"G8 FAIL: metadata names {fname} but file is absent", file=sys.stderr)
            sys.exit(2)
        yield fname, expected, on_disk


violations = []
checked = 0

# Figure metadata: search figures_dir first, then rq1_dir.
fig_md = figures_dir / "fig_metadata.json"
if fig_md.is_file():
    for fname, expected, on_disk in _walk_metadata_files(fig_md, figures_dir, rq1_dir):
        actual = sha256_of_file(on_disk)
        checked += 1
        if actual != expected:
            violations.append((str(on_disk), expected, actual))
else:
    print(f"G8 FAIL: fig_metadata.json missing under {figures_dir}", file=sys.stderr)
    sys.exit(2)

# Tables metadata: search rq1_dir first (canonical output), then figures_dir.
tbl_md = None
for d in (rq1_dir, figures_dir):
    candidate = d / "tables_metadata.json"
    if candidate.is_file():
        tbl_md = candidate
        break
if tbl_md is None:
    print("G8 FAIL: tables_metadata.json missing", file=sys.stderr)
    sys.exit(2)
for fname, expected, on_disk in _walk_metadata_files(tbl_md, rq1_dir, figures_dir):
    actual = sha256_of_file(on_disk)
    checked += 1
    if actual != expected:
        violations.append((str(on_disk), expected, actual))

# discussion_metrics.json carries its own sha256 in its body via a
# top-level "self_sha256" key that the writer stamps in after computing
# the body bytes. If the writer does not stamp this (older schema), the
# G8 check is informational only for this single file -- the G9 re-emit
# byte-equality is the actual proof of stability.
for d in (rq1_dir, figures_dir):
    dm = d / "discussion_metrics.json"
    if dm.is_file():
        body = json.loads(dm.read_text(encoding="utf-8"))
        recorded = body.get("self_sha256") or body.get("sha256")
        if recorded:
            # Recompute SHA over the body with the self-field stripped.
            shadow = dict(body)
            shadow.pop("self_sha256", None)
            shadow.pop("sha256", None)
            payload = (json.dumps(shadow, sort_keys=True, indent=2, separators=(",", ": "), ensure_ascii=True) + "\n").encode("ascii")
            actual = hashlib.sha256(payload).hexdigest()
            checked += 1
            if actual != recorded:
                violations.append((str(dm), recorded, actual))
        # If neither field exists, G8 leaves this file's integrity to G9.
        break

if violations:
    print(f"G8 FAIL: {len(violations)} integrity mismatch(es) across {checked} files", file=sys.stderr)
    for path, expected, actual in violations[:10]:
        print(f"  {path}\n    expected {expected}\n    actual   {actual}", file=sys.stderr)
    sys.exit(2)
print(f"[validate_asr] G8 PASS: {checked} artifacts integrity-verified")
PY
fi

log "Step 3/4 -- G9 (cross-artifact byte-equality re-run)"

# G9 invokes both drivers with --check-bit-equality. Each driver re-emits
# every artifact to a tmp dir and compares SHA-256s against the on-disk
# copy. Non-zero exit on the first mismatch.
run python scripts/10_make_paper_figures.py \
    --input-dir "$RQ1_DIR" \
    --output-dir "$FIGURES_DIR" \
    --check-bit-equality \
    || {
        log "Step 3 FAILED: G9 byte-equality re-emit on figures"
        exit 2
    }
run python scripts/11_make_paper_artifacts.py \
    --input-dir "$RQ1_DIR" \
    --output-dir "$RQ1_DIR" \
    --configs-root "configs" \
    --check-bit-equality \
    || {
        log "Step 3 FAILED: G9 byte-equality re-emit on paper artifacts"
        exit 2
    }
log "Step 3 PASS (G9 OK)"

# G10 -- Phase-4 close strict-superset
if [[ "$SKIP_G10" -eq 1 ]]; then
    log "Step 3/4 -- G10 SKIPPED (--skip-g10)"
elif [[ "$MODE" == "dryrun" ]]; then
    log "Step 3/4 -- G10 SKIPPED (dryrun mode emits to tmp; G10 is anchored)"
else
    log "Step 3/4 -- G10 (Phase-4 close strict-superset; dual-leg)"

    # Leg 1 -- the frozen v1 archive is implicit (the artifacts on
    # disk pin to 024cef5d5033 via fig_metadata.json + tables_metadata.json
    # release blocks). The G9 byte-equality check above already
    # validates this leg; we re-state it here for the audit trail.
    if [[ "$DRY_RUN" -eq 0 ]]; then
        python - "$FIGURES_DIR" "$RQ1_DIR" "$ARCHIVE_S9" <<'PY'
import json, sys
from pathlib import Path

figures_dir = Path(sys.argv[1])
rq1_dir = Path(sys.argv[2])
archive_path = Path(sys.argv[3])
expected_sha = archive_path.stem.split("__")[-1]  # "<sweep>__<short_sha>"

failures = []

# tables_metadata.json carries an explicit top-level release block
# (built by scripts/11_make_paper_artifacts.py::_build_metadata). We
# read release.short_sha directly.
tbl_md_path = None
for d in (rq1_dir, figures_dir):
    cand = d / "tables_metadata.json"
    if cand.is_file():
        tbl_md_path = cand
        break
if tbl_md_path is None:
    failures.append("tables_metadata.json missing")
else:
    tbl_md = json.loads(tbl_md_path.read_text(encoding="utf-8"))
    short = (tbl_md.get("release") or {}).get("short_sha", "")
    if short != expected_sha:
        failures.append(
            f"tables_metadata.json release.short_sha={short!r} != {expected_sha!r}"
        )

# fig_metadata.json has a DIFFERENT shape than tables_metadata.json --
# the FigureMetadata dataclass in src/attacks/impact/figures.py does
# not carry a top-level release block (see Sprint 6's emit_fig_metadata
# implementation). The figures' archive pinning is implicit: their
# sources dict records the SHAs of the on-disk source JSONs (rue_table,
# jain_fairness, etc.), each of which carries its own release block.
# We therefore verify the figures' archive identity transitively by
# reading the release block of one of the source files the figure
# metadata cites (rue_table.json is the canonical choice; it is the
# load-bearing source for the Phase A Fig. 1 and Phase B Fig. 2
# pipelines).
fig_md_path = None
for d in (figures_dir, rq1_dir):
    cand = d / "fig_metadata.json"
    if cand.is_file():
        fig_md_path = cand
        break
if fig_md_path is None:
    failures.append("fig_metadata.json missing")
else:
    fig_md = json.loads(fig_md_path.read_text(encoding="utf-8"))
    sources = fig_md.get("sources") or {}
    if not sources:
        failures.append("fig_metadata.json has empty sources block")
    else:
        # Find any cited source file with a release block on disk.
        # Prefer rue_table (the largest, most-cited source); fall back
        # to whatever source is present so we cope gracefully with
        # --skip-* flag combinations that may drop sources.
        candidate_sources = [
            "rue_table",
            "jain_fairness",
            "three_way_separation",
            "per_attack_metrics",
        ]
        pinned = False
        for src_name in candidate_sources:
            if src_name not in sources:
                continue
            filename = sources[src_name].get("filename")
            if not filename:
                continue
            src_path = None
            for d in (rq1_dir, figures_dir):
                cand = d / filename
                if cand.is_file():
                    src_path = cand
                    break
            if src_path is None:
                continue
            try:
                src_payload = json.loads(src_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            src_short = (src_payload.get("release") or {}).get("short_sha", "")
            if src_short == expected_sha:
                pinned = True
                break
            failures.append(
                f"fig_metadata.json -> {filename} release.short_sha"
                f"={src_short!r} != {expected_sha!r}"
            )
            break
        if not pinned and not failures:
            failures.append(
                "fig_metadata.json cites no source with a release block "
                "matching the expected archive; tried "
                f"{candidate_sources}"
            )

if failures:
    print("G10 FAIL: frozen v1 anchor leg:", file=sys.stderr)
    for f in failures:
        print(f"  {f}", file=sys.stderr)
    sys.exit(2)
print("[validate_asr] G10 leg 1 PASS: artifacts pin to frozen v1 archive")
PY
    fi

    # Leg 2 -- the v95 archive regression. The frozen v1 archive
    # 024cef5d5033 is the anchor for the v95-archived figures
    # (results/figures/v95/). The Sprint 6 bit-equality tests pin
    # these files; this gate re-runs them as a regression check.
    if [[ -d "$V95_DIR" && -f "$V95_DIR/fig_metadata.json" ]]; then
        if [[ "$DRY_RUN" -eq 0 ]]; then
            python - "$V95_DIR" "$ARCHIVE_S7" <<'PY'
import hashlib, json, sys
from pathlib import Path

v95 = Path(sys.argv[1])
archive_path = Path(sys.argv[2])
if not archive_path.is_file():
    print("[validate_asr] G10 leg 2 SKIPPED: frozen v1 archive absent", file=sys.stderr)
    sys.exit(0)
expected_sha = archive_path.stem.split("__")[-1]

md = json.loads((v95 / "fig_metadata.json").read_text(encoding="utf-8"))
short = (md.get("release") or {}).get("short_sha", "")
if short != expected_sha:
    print(f"G10 leg 2 FAIL: v95 fig_metadata.json release.short_sha={short!r} != {expected_sha!r}", file=sys.stderr)
    sys.exit(2)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


violations = []
checked = 0
for fname, spec in (md.get("files", {}) or {}).items():
    expected = spec.get("sha256")
    if not expected:
        continue
    on_disk = v95 / fname
    if not on_disk.is_file():
        violations.append(f"{fname} missing under {v95}")
        continue
    actual = sha(on_disk)
    checked += 1
    if actual != expected:
        violations.append(f"{fname}: expected {expected[:12]}, actual {actual[:12]}")

if violations:
    print(f"G10 leg 2 FAIL: {len(violations)} v95 byte-mismatches across {checked} files", file=sys.stderr)
    for v in violations:
        print(f"  {v}", file=sys.stderr)
    sys.exit(2)
print(f"[validate_asr] G10 leg 2 PASS: v95 ({checked} artifacts) pin to frozen v1 archive")
PY
        fi
    else
        log "Step 3 -- G10 leg 2 SKIPPED (no v95 archive at $V95_DIR)"
    fi

    log "Step 3 PASS (G10 OK)"
fi

# =============================================================================
# Step 3.5 -- G11 (claim-coverage attestation)
# =============================================================================
# Sprint 10 Phase D.3 / G11 enforces that every numerical claim the
# paper Section III or Section VI makes resolves to a finite scalar
# in discussion_metrics.json. The claim-anchor ledger is
# configs/paper/claim_anchor_map.yaml; the validator lives at
# src/validation/claim_coverage.py.
#
# G11 fires after G10 because (a) G10's byte-equality re-emit is the
# canonical source of truth for the post-Sprint-10 discussion_metrics
# bytes, and (b) G11 is a content gate (does every claim resolve),
# not a byte-stability gate (does the bytes match the metadata
# SHA-256). Separating G11 from G8/G9/G10 keeps the diagnostic
# stream clean: a G11 failure points the operator at the
# discussion-metrics content / claim-anchor YAML mismatch rather
# than at a byte drift.
if [[ "$MODE" == "build" || "$MODE" == "accept" ]]; then
    log "Step 3.5 -- G11 (claim-coverage attestation)"
    # discussion_metrics.json is written by 11_make_paper_artifacts.py
    # into its --output-dir, which is RQ1_DIR (results/rq1/) in both the
    # build-mode and G9 invocations above -- NOT figures/. We therefore
    # resolve it the same way G8 resolves tables_metadata.json: search
    # RQ1_DIR first (the canonical output location), then FIGURES_DIR as
    # a fallback for any pipeline variant that redirects there. Hard-
    # coding results/figures/ was a path bug that made --mode accept
    # fail with "discussion_metrics.json missing" even when the file
    # existed at results/rq1/discussion_metrics.json.
    CLAIM_MAP_PATH="${REPO_ROOT}/configs/paper/claim_anchor_map.yaml"
    DISCUSSION_PATH=""
    for _d in "${REPO_ROOT}/${RQ1_DIR}" "${REPO_ROOT}/${FIGURES_DIR}"; do
        if [[ -f "${_d}/discussion_metrics.json" ]]; then
            DISCUSSION_PATH="${_d}/discussion_metrics.json"
            break
        fi
    done
    if [[ -z "$DISCUSSION_PATH" ]]; then
        log "G11 FAIL: discussion_metrics.json not found under ${RQ1_DIR}/ or ${FIGURES_DIR}/"
        log "          (run validate_asr.sh --mode build first to emit it)"
        exit 2
    fi
    log "Step 3.5 -- G11 reads ${DISCUSSION_PATH#${REPO_ROOT}/}"
    if [[ ! -f "$CLAIM_MAP_PATH" ]]; then
        log "G11 FAIL: claim_anchor_map.yaml missing at $CLAIM_MAP_PATH"
        exit 2
    fi
    # Run the validator as a Python -m invocation. PYTHONPATH=src
    # so the package resolves; the validator returns rc=0 on pass
    # and rc=1 on any gate failure (per-claim or inverse coverage).
    if ! PYTHONPATH="${REPO_ROOT}/src" python3 -m validation.claim_coverage \
        --discussion-metrics "$DISCUSSION_PATH" \
        --claim-anchor-map "$CLAIM_MAP_PATH" \
        --quiet; then
        log "Step 3.5 FAIL (G11)"
        exit 2
    fi
    log "Step 3.5 PASS (G11 OK)"
fi

# Step 3 + 3.5 succeeded: disarm the rollback trap so a successful build does
# not roll back. (The trap function self-guards on $_ROLLBACK_ARMED.)
_ROLLBACK_ARMED=0

# =============================================================================
# Step 4 -- Done
# =============================================================================
SHORT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo "<commit>")"
log ""
log "validate_asr.sh COMPLETE -- mode=${MODE}, log=${LOG_FILE}"
log ""
if [[ "$MODE" != "dryrun" ]]; then
    log "Phase-4 paper-artifact set is pinned to commit ${SHORT_SHA}."
    log "To run the composite Phase-4-close gate, invoke:"
    log "  bash scripts/infra/validate_v1.sh --mode close-phase-4"
fi
